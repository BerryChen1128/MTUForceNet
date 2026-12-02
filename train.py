"""Subject-independent training. No private arrays, identifiers or weights are written."""
import argparse
import copy
import json
import random
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from benchmark import complexity
from data import make_dummy, load_external
from dataset_split import make_splits, causal_windows, role_windows
from metrics import regression_metrics, asymmetry_summary
from models import SITES, MODEL_NAMES, TEMPORAL, build_model, marker_indices
from preprocessing import Preprocessor

SEEDS = (42, 1024, 2026)


def seed_all(seed, device="cpu"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device(device).type
    torch.use_deterministic_algorithms(True, warn_only=(device != "cpu"))


def prepare(data, roles, windows, configuration, name, device):
    sets = [set(s) for s in roles.values()]
    if any(sets[i] & sets[j] for i in range(len(sets)) for j in range(i)):
        raise ValueError("Roles overlap at subject level")
    scaler = Preprocessor().fit(data, roles["train"])
    x, y = scaler.transform(data)
    x = x[:, marker_indices(data["marker_names"], configuration)]
    # Build in original order before role filtering. Single-frame models receive
    # the exact same endpoints as temporal models, including during training.
    prepared = {}
    for role, subjects in roles.items():
        w = role_windows(data, windows, subjects)
        positions = w if name in TEMPORAL else w[:, -1]
        prepared[role] = (torch.tensor(x[positions], device=device),
                          torch.tensor(y[w[:, -1]], device=device), w[:, -1])
    return scaler, prepared


def evaluate(model, tensors, batch_size=512):
    x, y, _ = tensors
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(y), batch_size):
            predictions.append(model(x[start:start + batch_size]).cpu().numpy())
    pred = np.concatenate(predictions)
    loss = float(np.mean((pred.astype(float) - y.cpu().numpy()) ** 2))
    return loss, pred


def fit(prepared, name, markers, seed, max_epochs, device, refit_schedule=None):
    seed_all(seed, device)
    model = build_model(name, markers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5, min_lr=1e-6)
    best_loss, best_epoch, best_state = float("inf"), 0, None
    history = []
    x, y, _ = prepared["train"]
    epochs = len(refit_schedule) if refit_schedule is not None else max_epochs
    for epoch in range(1, epochs + 1):
        if refit_schedule is not None:
            for group in optimizer.param_groups:
                group["lr"] = refit_schedule[epoch - 1]
        rate = optimizer.param_groups[0]["lr"]
        model.train()
        order = torch.randperm(len(y), device=device)
        for indices in order.split(512):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x[indices]), y[indices])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
        val = None
        if "validation" in prepared:
            val, _ = evaluate(model, prepared["validation"])
            scheduler.step(val)
            if val < best_loss:
                best_loss, best_epoch = val, epoch
                best_state = copy.deepcopy(model.state_dict())
        else:
            best_epoch = epoch
        history.append({"epoch": epoch, "lr": rate, "validation_norm_MSE": val})
        if val is not None and epoch - best_epoch >= 15:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, history


def score(model, prepared, scaler, data):
    _, pred_z = evaluate(model, prepared)
    rows = prepared[2]
    pred_N = scaler.inverse_y(pred_z)
    result = regression_metrics(data["force"][rows], pred_N, scaler)
    result["reference_asymmetry"] = asymmetry_summary(data, rows, data["force"][rows])
    result["prediction_asymmetry"] = asymmetry_summary(data, rows, pred_N)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dummy", action="store_true")
    source.add_argument("--data", help="External NPZ; never copied into release")
    parser.add_argument("--holdout-subjects", nargs=4, help="Four pre-locked pseudonyms; never printed")
    parser.add_argument("--model", choices=MODEL_NAMES, default="CNN")
    parser.add_argument("--configuration", choices=tuple(SITES), default="Model-8")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--evaluate-holdout", action="store_true",
                        help="Final evaluation after model/configuration freeze; always exercised in dummy mode")
    args = parser.parse_args()
    args.seeds = args.seeds if args.seeds is not None else ([42] if args.dummy else list(SEEDS))
    epochs = args.max_epochs if args.max_epochs is not None else (2 if args.dummy else 100)
    if not 1 <= epochs <= 100 or args.threads < 1:
        parser.error("epochs must be in [1,100] and threads positive")
    if args.data and args.holdout_subjects is None:
        parser.error("External data requires four explicitly pre-locked --holdout-subjects")
    if args.dummy and args.holdout_subjects:
        parser.error("Dummy data uses synthetic holdout subjects")
    torch.set_num_threads(args.threads)
    if args.dummy:
        data, holdout = make_dummy()
    else:
        data, holdout = load_external(args.data), args.holdout_subjects
    splits = make_splits(data, holdout, split_seed=42)
    windows = causal_windows(data, 15)
    markers = 2 * len(SITES[args.configuration])
    stats = complexity(build_model(args.model, markers), args.model, markers)
    print(f"{args.model}: {stats['parameters']:,} trainable parameters ({stats['parameters']/1000:.1f} K); "
          f"{stats['MACs']:,} MACs ({stats['MACs']/1e6:.2f} M)", flush=True)
    print(json.dumps({"dummy": args.dummy, "epoch_budget": epochs, "batch_size": 512,
                      "subjects": 18, "development": 14, "holdout": 4, "window": 15,
                      "eligible_endpoints": len(windows), "model": args.model,
                      "configuration": args.configuration, "seeds": args.seeds,
                      "split_seed": 42, "torch": torch.__version__}), flush=True)
    all_cv, all_holdout = [], []
    for seed in args.seeds:
        fold_results = []
        for index, roles in enumerate(splits["folds"], 1):
            scaler, prepared = prepare(data, roles, windows, args.configuration, args.model, args.device)
            model, best_epoch, history = fit(prepared, args.model, markers, seed, epochs, args.device)
            result = {"seed": seed, "fold": index, "best_epoch": best_epoch,
                      "epochs_completed": len(history), "test": score(model, prepared["test"], scaler, data)}
            fold_results.append(result["test"])
            all_cv.append(result["test"])
            print(json.dumps(result, allow_nan=False), flush=True)
        mean = {k: float(np.mean([r[k] for r in fold_results if r[k] is not None]))
                if any(r[k] is not None for r in fold_results) else None
                for k in ("norm_MSE", "RMSE_N", "R2_channel_mean")}
        print(json.dumps({"seed": seed, "development_equal_fold_mean": mean}), flush=True)
        if args.dummy or args.evaluate_holdout:
            # Choose epoch and LR schedule on development only, then reinitialize
            # and refit on all 14 subjects. Holdout never enters either decision.
            scaler, selection = prepare(data, splits["selection"], windows, args.configuration, args.model, args.device)
            _, chosen_epoch, history = fit(selection, args.model, markers, seed, epochs, args.device)
            schedule = [row["lr"] for row in history[:chosen_epoch]]
            roles = {"train": splits["development"], "test": splits["holdout"]}
            scaler, prepared = prepare(data, roles, windows, args.configuration, args.model, args.device)
            model, _, _ = fit(prepared, args.model, markers, seed, epochs, args.device, schedule)
            holdout_result = score(model, prepared["test"], scaler, data)
            all_holdout.append(holdout_result)
            print(json.dumps({"seed": seed, "final_refit_epochs": chosen_epoch,
                              "holdout": holdout_result}, allow_nan=False), flush=True)
    for label, results in (("CV_across_folds_and_seeds", all_cv), ("holdout_across_seeds", all_holdout)):
        if results:
            summary = {}
            for key in ("norm_MSE", "RMSE_N", "R2_channel_mean"):
                values = [r[key] for r in results if r[key] is not None]
                summary[key] = {"mean": float(np.mean(values)) if values else None,
                                "sample_SD": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                                "defined_runs": len(values)}
            print(json.dumps({"aggregation": label, "metrics": summary}, allow_nan=False), flush=True)
    print("Completed. Synthetic scores do not establish predictive accuracy." if args.dummy else "Completed. No data or weights written.", flush=True)


if __name__ == "__main__":
    main()
