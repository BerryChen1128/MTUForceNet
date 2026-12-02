"""Subject-disjoint splits and causal windows in ORIGINAL row order."""
import numpy as np


def subject_groups(data):
    result = {}
    for subject in np.unique(data["subject_id"]):
        groups = np.unique(data["group"][data["subject_id"] == subject])
        if len(groups) != 1 or groups[0] not in (0, 1):
            raise ValueError("Each subject must have exactly one group (0 or 1)")
        result[str(subject)] = int(groups[0])
    if len(result) != 18 or [list(result.values()).count(g) for g in (0, 1)] != [9, 9]:
        raise ValueError("Protocol requires 18 subjects: 9 per group")
    return result


def inner_split(pool, groups, seed):
    rng = np.random.default_rng(seed)
    validation = [str(rng.choice(sorted(s for s in pool if groups[s] == g))) for g in (0, 1)]
    return {"train": sorted(set(pool) - set(validation)), "validation": sorted(validation)}


def make_splits(data, holdout_subjects, split_seed=42):
    """Holdout IDs are supplied explicitly and never changed by training seeds.

    Balanced fold sizes 3/3/3/3/2; each fold contains both groups. No frames or
    trials are randomized here. This is a subject-level stratified five-fold split.
    """
    groups = subject_groups(data)
    holdout = set(holdout_subjects)
    if len(holdout) != 4 or not holdout <= set(groups):
        raise ValueError("Supply exactly four known, unique holdout subjects")
    if [sum(groups[s] == g for s in holdout) for g in (0, 1)] != [2, 2]:
        raise ValueError("Holdout must contain two subjects from each anonymous group")
    development = sorted(set(groups) - holdout)
    rng = np.random.default_rng(split_seed)
    strata = [np.array_split(rng.permutation([s for s in development if groups[s] == g]), 5)
              for g in (0, 1)]
    # Stagger the two larger chunks, ensuring standard balanced outer-fold sizes.
    strata[1] = [strata[1][i] for i in (2, 3, 0, 1, 4)]
    folds = []
    for k in range(5):
        test = sorted(str(s) for g in (0, 1) for s in strata[g][k])
        fold = inner_split(sorted(set(development) - set(test)), groups, split_seed + 1000 + k)
        fold["test"] = test
        folds.append(fold)
    for fold in folds:
        roles = [set(fold[r]) for r in ("train", "validation", "test")]
        if any(roles[i] & roles[j] for i in range(3) for j in range(i)):
            raise RuntimeError("Subject leakage")
        assert set.union(*roles) == set(development)
        assert not set.union(*roles) & holdout
    assert sorted(s for fold in folds for s in fold["test"]) == development
    return {"folds": folds, "development": development, "holdout": sorted(holdout),
            "selection": inner_split(development, groups, split_seed + 2000)}


def causal_windows(data, length=15):
    """Never join trials, subjects, segments, frame gaps or time discontinuities."""
    if length < 1:
        raise ValueError("Window length must be positive")
    count = len(data["subject_id"])
    if not count:
        raise ValueError("Empty dataset")
    cuts = np.zeros(count - 1, dtype=bool)
    for key in ("subject_id", "trial_id", "segment_id"):
        values = data[key]
        cuts |= values[1:] != values[:-1]
    cuts |= np.diff(data["frame_idx"]) != 1
    dt = np.diff(data["time_s"])
    cuts |= dt <= 0
    boundaries = np.r_[0, np.flatnonzero(cuts) + 1, count]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        intervals = dt[start:stop - 1]
        if len(intervals):
            cuts[start:stop - 1] |= intervals > 1.5 * np.median(intervals)
    boundaries = np.r_[0, np.flatnonzero(cuts) + 1, count]
    ends = [np.arange(start + length - 1, stop) for start, stop in zip(boundaries[:-1], boundaries[1:])
            if stop - start >= length]
    end = np.concatenate(ends) if ends else np.empty(0, dtype=int)
    return end[:, None] - np.arange(length - 1, -1, -1)


def role_windows(data, windows, subjects):
    selected = windows[np.isin(data["subject_id"][windows[:, -1]], subjects)]
    if not len(selected) or not np.isin(data["subject_id"][selected], subjects).all():
        raise ValueError("Empty role or history crosses subject split")
    return selected
