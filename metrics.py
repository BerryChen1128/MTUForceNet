"""Physical regression and peak-based bilateral asymmetry definitions."""
import numpy as np


def regression_metrics(reference_N, prediction_N, scaler):
    y, pred = np.asarray(reference_N, dtype=float), np.asarray(prediction_N, dtype=float)
    if y.shape != pred.shape or y.ndim != 2 or y.shape[1] != 92 or not len(y):
        raise ValueError("Expected matched nonempty (N, 92) arrays")
    if not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("Nonfinite metric input")
    error = pred - y
    mse = np.mean(error ** 2, axis=0)
    sst = np.sum((y - y.mean(0)) ** 2, axis=0)
    defined = sst > 0
    r2 = np.full(92, np.nan)
    r2[defined] = 1 - np.sum(error ** 2, axis=0)[defined] / sst[defined]
    return {"norm_MSE": float(np.mean((error / scaler.scale) ** 2)),
            "RMSE_N": float(np.sqrt(mse).mean()),
            "R2_channel_mean": float(r2[defined].mean()) if defined.any() else None,
            "R2_defined_channels": int(defined.sum())}


def muscle_pairs(names):
    names = list(names)
    left = [i for i, name in enumerate(names) if name.endswith("_l")]
    right = [names.index(names[i][:-2] + "_r") for i in left]
    if len(left) != 46 or len(set(left + right)) != 92:
        raise ValueError("Provide 46 uniquely named _l/_r muscle pairs")
    return np.asarray(left), np.asarray(right)


def fmpd(left_peak, right_peak):
    """100 |P_L-P_R| / max(P_L,P_R); undefined for nonpositive denominator.

    No force clipping: outputs remain linear. Returns NaN for undefined pairs.
    """
    left, right = np.broadcast_arrays(np.asarray(left_peak, float), np.asarray(right_peak, float))
    denominator = np.maximum(left, right)
    return np.divide(100 * np.abs(left - right), denominator,
                     out=np.full(denominator.shape, np.nan), where=denominator > 0)


def bilateral_metrics(left_peak_N, right_peak_N):
    """Single-trial discrepancy across 46 paired peaks; no waveform averaging."""
    left, right = np.asarray(left_peak_N, float), np.asarray(right_peak_N, float)
    if left.shape != (46,) or right.shape != (46,):
        raise ValueError("Expected one trial with 46 paired peaks per side")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Nonfinite peaks")
    mse = float(np.mean((left - right) ** 2))
    return {"Bilateral_MSE_N2": mse, "Bilateral_RMSE_N": float(np.sqrt(mse))}


def _fmpd_statistics(values):
    """Summarize subject/pair values, retaining explicit undefined-pair counts."""
    values = np.asarray(values, dtype=float).reshape(-1, 46)
    valid = np.isfinite(values)
    bins = [int(np.sum(valid & (values < 10))), int(np.sum(valid & (values >= 10) & (values < 20))),
            int(np.sum(valid & (values >= 20) & (values < 30))),
            int(np.sum(valid & (values >= 30) & (values <= 50))), int(np.sum(valid & (values > 50)))]
    return {"FMPD_pct": float(values[valid].mean()) if valid.any() else None,
            "FMPD_undefined_pairs": int((~valid).sum()),
            "FMPD_bin_counts_lt10_10to20_20to30_30to50_gt50": bins}


def asymmetry_summary(data, scored_rows, values_N):
    """Mean trial peaks first, then per-subject/per-muscle FMPD.

    Bilateral peak discrepancy is computed for every retained trial, with peaks calculated
    on the common scored endpoints. Per-trial records use ordinal labels only.
    These are descriptive within-source asymmetries, not prediction errors.
    Partial trial inputs are rejected. Unscorable warm-up frames are excluded.
    """
    scored_rows = np.asarray(scored_rows)
    values_N = np.asarray(values_N, float)
    if values_N.shape != (len(scored_rows), 92) or not np.isfinite(values_N).all():
        raise ValueError("Expected finite scored forces with shape (rows,92)")
    if len(np.unique(scored_rows)) != len(scored_rows):
        raise ValueError("Duplicate scored rows")
    from dataset_split import causal_windows
    all_end = causal_windows(data, 15)[:, -1]
    li, ri = muscle_pairs(data["muscle_names"])
    subject_values, trial_results = [], []
    group_values = {0: [], 1: []}
    for subject in np.unique(data["subject_id"][scored_rows]):
        mask = data["subject_id"][scored_rows] == subject
        peaks = []
        for trial in np.unique(data["trial_id"][scored_rows][mask]):
            selected = mask & (data["trial_id"][scored_rows] == trial)
            expected = all_end[(data["subject_id"][all_end] == subject) & (data["trial_id"][all_end] == trial)]
            if not np.array_equal(np.sort(scored_rows[selected]), np.sort(expected)):
                raise ValueError("Asymmetry requires complete scorable trial intervals")
            peak = values_N[selected].max(0)
            peaks.append(peak)
            trial_results.append({"subject_ordinal": len(subject_values) + 1,
                                  "trial_ordinal": len(peaks), **bilateral_metrics(peak[li], peak[ri])})
        trial_mean = np.mean(peaks, axis=0)
        subject_fmpd = fmpd(trial_mean[li], trial_mean[ri])
        groups = np.unique(data["group"][data["subject_id"] == subject])
        if len(groups) != 1 or groups[0] not in (0, 1):
            raise ValueError("Each subject must belong to exactly one anonymous group (0 or 1)")
        group_values[int(groups[0])].append(subject_fmpd)
        subject_values.append(subject_fmpd)
    by_group = {str(group): {"subjects": len(own), **_fmpd_statistics(own)}
                for group, own in group_values.items()}
    if not subject_values:
        return {"status": "undefined_no_trials", "by_group": by_group}
    values = np.asarray(subject_values)
    return {**_fmpd_statistics(values),
            "FMPD_subject_pair_values_pct": [[float(x) if np.isfinite(x) else None for x in v] for v in values],
            "by_group": by_group,
            "trial_peak_discrepancies": trial_results,
            "peak_domain": "common_complete_history_endpoints"}
