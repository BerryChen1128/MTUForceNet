"""Synthetic-only generator and explicit opt-in external data loader; no data writes.

Synthetic random tensors are used solely to verify tensor shapes, parameter counts, and zero-leakage pipeline execution, not to reproduce manuscript accuracy.
"""
from pathlib import Path
import numpy as np
from models import MARKERS


def validate(data):
    required = ("coords", "force", "marker_names", "muscle_names", "subject_id", "group",
                "trial_id", "segment_id", "frame_idx", "time_s")
    if any(k not in data for k in required):
        raise ValueError("Dataset missing required fields; see README schema")
    n = len(data["force"])
    if data["coords"].shape != (n, len(data["marker_names"]), 3) or data["force"].shape != (n, 92):
        raise ValueError("Expected coords (N, markers, 3) and force (N, 92)")
    if len(set(data["marker_names"])) != len(data["marker_names"]) or "L.ASIS" not in data["marker_names"]:
        raise ValueError("Marker names must be unique and include L.ASIS")
    if len(data["muscle_names"]) != 92 or len(set(data["muscle_names"])) != 92:
        raise ValueError("Expected 92 unique muscle names")
    for key in ("marker_names", "muscle_names", "subject_id"):
        if data[key].dtype.kind != "U":
            raise ValueError("Marker, muscle and subject identifiers must be strings")
    for key in required[4:]:
        if data[key].shape != (n,):
            raise ValueError("Frame metadata must have shape (N,)")
    for key in ("coords", "force", "time_s", "frame_idx"):
        if not np.isfinite(data[key]).all():
            raise ValueError("Nonfinite data")
    if not np.equal(data["frame_idx"], np.floor(data["frame_idx"])).all():
        raise ValueError("Frame indices must be integers")
    return data


def load_external(path):
    release = Path(__file__).resolve().parent
    if Path(path).resolve().is_relative_to(release):
        raise ValueError("Private datasets must remain outside the release directory")
    with np.load(path, allow_pickle=False) as bundle:
        return validate({k: bundle[k] for k in bundle.files})


def make_dummy(seed=123, frames=48):
    """18 fictitious subjects, 2 trials each; 12 markers enable all seven ablations.

    Model-8 selects (N,8,3). Targets are synthetic.
    No identifiers correspond to a participant roster. Nothing is saved to disk.
    """
    rng = np.random.default_rng(seed)
    projection = rng.normal(0, 0.12, (36, 92))
    records = []
    for group in (0, 1):
        for subject in range(9):
            for trial in range(2):
                phase = np.arange(frames) * 2 * np.pi / 20
                anatomy = rng.normal(0, 0.2, (12, 3))
                x = anatomy + 0.05 * np.sin(phase[:, None, None] + rng.normal(size=(12, 3)))
                x += rng.normal(0, 0.002, x.shape)
                x += np.arange(frames)[:, None, None] * np.array([0.01, 0, 0])
                centered = x - x[:, :1]
                y = 200 + 80 * centered.reshape(frames, -1) @ projection
                y += 25 * np.sin(phase[:, None] + np.arange(92)[None] * 0.07)
                y += rng.normal(0, 1, y.shape)
                records.append(dict(coords=x, force=y,
                    subject_id=np.repeat(f"synthetic-g{group}-{subject:02d}", frames),
                    group=np.repeat(group, frames), trial_id=np.repeat(trial, frames),
                    segment_id=np.repeat(0, frames), frame_idx=np.arange(frames),
                    time_s=np.arange(frames) / 90))
    data = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    data["marker_names"] = np.asarray(MARKERS)
    data["muscle_names"] = np.asarray([f"synthetic_mtu_{i:02d}_{side}" for i in range(46) for side in ("l", "r")])
    holdout = [f"synthetic-g{g}-{s:02d}" for g in (0, 1) for s in (7, 8)]
    return validate(data), holdout
