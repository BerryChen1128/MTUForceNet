"""Train-only feature extrema and target population statistics."""
import numpy as np


class Preprocessor:
    def fit(self, data, train_subjects):
        self.marker_names = tuple(data["marker_names"])
        self.muscle_names = tuple(data["muscle_names"])
        self.origin = self.marker_names.index("L.ASIS")
        self.fit_subjects = frozenset(train_subjects)
        self.fit_rows = np.flatnonzero(np.isin(data["subject_id"], list(train_subjects)))
        if not len(self.fit_rows):
            raise ValueError("Empty training population")
        x = self.center(data["coords"][self.fit_rows])
        y = np.asarray(data["force"][self.fit_rows], dtype=np.float64)
        self.minimum, self.maximum = x.min(0), x.max(0)
        span = self.maximum - self.minimum
        self.constant = span <= 1e-12
        self.span = np.where(self.constant, 1.0, span)
        shifted = y - y[0]
        self.mean = y[0] + shifted.mean(0)
        self.scale = np.maximum(shifted.std(0, ddof=0), 1e-3)
        return self

    def center(self, x):
        x = np.asarray(x, dtype=np.float64)
        return x - x[:, self.origin:self.origin + 1, :]

    def transform(self, data):
        if tuple(data["marker_names"]) != self.marker_names or tuple(data["muscle_names"]) != self.muscle_names:
            raise ValueError("Channel order differs from training data")
        x = np.clip((self.center(data["coords"]) - self.minimum) / self.span, 0, 1)
        x[:, self.constant] = 0
        y = (data["force"] - self.mean) / self.scale
        return x.astype(np.float32), y.astype(np.float32)

    def inverse_y(self, y):
        return np.asarray(y, dtype=np.float64) * self.scale + self.mean
