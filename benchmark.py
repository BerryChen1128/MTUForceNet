"""Measured CPU latency and hook-counted MACs; batch one, current-frame prediction."""
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
from models import build_model, MODEL_NAMES, TEMPORAL


def complexity(model, name, markers, window=15):
    """One multiply-accumulate = one MAC.

    BatchNorm includes two MACs per output: normalization and affine scaling.
    Bias-only additions and activation/pooling operations are excluded.

    LSTM includes four gates and hidden/input matrix products at all steps/layers.
    Temporal models recompute the full causal window (no cached hidden states).
    """
    counts = []
    hooks = []

    def count(module, inputs, output):
        if isinstance(module, nn.Conv1d):
            counts.append(output.numel() * (module.in_channels // module.groups) * module.kernel_size[0])
        elif isinstance(module, nn.Linear):
            counts.append(output.numel() * module.in_features)
        elif isinstance(module, nn.BatchNorm1d):
            counts.append(2 * output.numel())
        elif isinstance(module, nn.LSTM):
            b, t, _ = inputs[0].shape
            for layer in range(module.num_layers):
                width = module.input_size if layer == 0 else module.hidden_size
                counts.append(b * t * 4 * module.hidden_size * (width + module.hidden_size))
    was_training = model.training
    try:
        for module in model.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear, nn.BatchNorm1d, nn.LSTM)):
                hooks.append(module.register_forward_hook(count))
        model.eval()
        shape = (1, window, markers, 3) if name in TEMPORAL else (1, markers, 3)
        with torch.inference_mode():
            model(torch.zeros(shape, device=next(model.parameters()).device))
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)
    return {"parameters": sum(p.numel() for p in model.parameters() if p.requires_grad), "MACs": sum(counts)}


def cpu_latency(model, name, markers, repeats=1000, warmup=30):
    """Forward-only wall time; input preparation excluded, no device transfer."""
    model = model.cpu().eval()
    shape = (1, 15, markers, 3) if name in TEMPORAL else (1, markers, 3)
    x = torch.zeros(shape)
    elapsed = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        for _ in range(repeats):
            start = time.perf_counter_ns()
            model(x)
            elapsed.append((time.perf_counter_ns() - start) / 1e6)
    return {"latency_mean_ms": float(np.mean(elapsed)), "latency_median_ms": float(np.median(elapsed)), "latency_p95_ms": float(np.percentile(elapsed, 95)),
            "repeats": repeats, "warmup": warmup, "torch_threads": torch.get_num_threads(), "torch": torch.__version__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default="CNN")
    parser.add_argument("--markers", type=int, choices=(6, 8, 10, 12), default=8)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1000)
    args = parser.parse_args()
    if args.threads < 1 or args.repeats < 1:
        parser.error("threads and repeats must be positive")
    torch.set_num_threads(args.threads)
    model = build_model(args.model, args.markers)
    result = complexity(model, args.model, args.markers)
    result.update(cpu_latency(model, args.model, args.markers, args.repeats))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
