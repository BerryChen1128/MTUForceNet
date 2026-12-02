"""Multi-output spatial and temporal architectures with independent scalar heads."""
import torch
from torch import nn
from torch.nn import functional as F

SITES = {
    "Model-12": ("ASIS", "Knee.Lat", "Ankle.Lat", "Heel", "Toe.Lat", "Toe.Tip"),
    "Model-10a": ("ASIS", "Knee.Lat", "Ankle.Lat", "Heel", "Toe.Tip"),
    "Model-10b": ("ASIS", "Knee.Lat", "Ankle.Lat", "Toe.Lat", "Toe.Tip"),
    "Model-8": ("ASIS", "Knee.Lat", "Ankle.Lat", "Toe.Tip"),
    "Model-8-ToeLat": ("ASIS", "Knee.Lat", "Ankle.Lat", "Toe.Lat"),
    "Model-8-Heel": ("ASIS", "Knee.Lat", "Ankle.Lat", "Heel"),
    "Model-6": ("ASIS", "Knee.Lat", "Ankle.Lat"),
}
MARKERS = tuple(f"{side}.{site}" for site in SITES["Model-12"] for side in ("L", "R"))
MODEL_NAMES = ("CNN", "FNN", "LSTM", "TCN", "CNN-LSTM")
TEMPORAL = {"LSTM", "TCN", "CNN-LSTM"}


def marker_indices(names, configuration):
    names = list(names)
    return [names.index(f"{side}.{site}") for site in SITES[configuration] for side in ("L", "R")]


class ScalarHeads(nn.Module):
    """Each output has an independent Linear(features, 1), with its own Xavier draw."""
    def __init__(self, features):
        super().__init__()
        self.heads = nn.ModuleList([nn.Linear(features, 1) for _ in range(92)])

    def forward(self, x):
        return torch.cat([head(x) for head in self.heads], dim=-1)


class SpatialEncoder(nn.Module):
    def __init__(self, markers):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(3, 64, 3, padding=1), nn.ReLU(),
            nn.Conv1d(64, 64, 3, padding=1), nn.ReLU(),
            nn.BatchNorm1d(64), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv1d(128, 128, 3, padding=1), nn.ReLU(),
            nn.BatchNorm1d(128), nn.MaxPool1d(2), nn.Dropout(0.3),
            nn.Flatten(), nn.Linear(128 * (markers // 4), 128), nn.ReLU(),
        )

    def forward(self, x):
        return self.layers(x.transpose(-1, -2))


class CNN(nn.Module):
    def __init__(self, markers):
        super().__init__()
        self.encoder = SpatialEncoder(markers)
        self.heads = ScalarHeads(128)

    def forward(self, x):
        return self.heads(self.encoder(x))


class FNN(nn.Module):
    def __init__(self, markers):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * markers, 128), nn.ReLU(),
                                 nn.Dropout(0.3), nn.Linear(128, 64), nn.ReLU(),
                                 nn.Dropout(0.3), ScalarHeads(64))

    def forward(self, x):
        return self.net(x)


class LSTM(nn.Module):
    def __init__(self, markers):
        super().__init__()
        self.rnn = nn.LSTM(markers * 3, 64, 2, batch_first=True, dropout=0.3)
        self.heads = ScalarHeads(64)

    def forward(self, x):
        hidden, _ = self.rnn(x.flatten(2))
        return self.heads(hidden[:, -1])


class CausalConv(nn.Module):
    def __init__(self, inputs, outputs, dilation):
        super().__init__()
        self.left = 2 * dilation
        self.conv = nn.Conv1d(inputs, outputs, 3, dilation=dilation)

    def forward(self, x):
        return self.conv(F.pad(x, (self.left, 0)))


class ResidualBlock(nn.Module):
    def __init__(self, inputs, dilation):
        super().__init__()
        self.net = nn.Sequential(CausalConv(inputs, 64, dilation), nn.ReLU(), nn.Dropout(0.3),
                                 CausalConv(64, 64, dilation), nn.ReLU(), nn.Dropout(0.3))
        self.skip = nn.Conv1d(inputs, 64, 1) if inputs != 64 else nn.Identity()

    def forward(self, x):
        return F.relu(self.net(x) + self.skip(x))


class TCN(nn.Module):
    def __init__(self, markers):
        super().__init__()
        self.net = nn.Sequential(ResidualBlock(markers * 3, 1), ResidualBlock(64, 2),
                                 ResidualBlock(64, 4))
        self.heads = ScalarHeads(64)

    def forward(self, x):
        return self.heads(self.net(x.flatten(2).transpose(1, 2))[:, :, -1])


class CNNLSTM(nn.Module):
    def __init__(self, markers):
        super().__init__()
        self.encoder = SpatialEncoder(markers)
        self.rnn = nn.LSTM(128, 64, 2, batch_first=True, dropout=0.3)
        self.heads = ScalarHeads(64)

    def forward(self, x):
        b, t, m, c = x.shape
        encoded = self.encoder(x.reshape(b * t, m, c)).reshape(b, t, 128)
        hidden, _ = self.rnn(encoded)
        return self.heads(hidden[:, -1])


def initialize(module):
    if isinstance(module, (nn.Linear, nn.Conv1d)):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LSTM):
        for name, value in module.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(value)
            else:
                nn.init.zeros_(value)
    elif isinstance(module, nn.BatchNorm1d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def build_model(name="CNN", markers=8):
    if markers not in (6, 8, 10, 12):
        raise ValueError("markers must be 6, 8, 10 or 12")
    model = {"CNN": CNN, "FNN": FNN, "LSTM": LSTM, "TCN": TCN, "CNN-LSTM": CNNLSTM}[name](markers)
    model.apply(initialize)
    if name == "CNN" and markers == 8:
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 132124
    return model
