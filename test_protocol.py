"""Independent invariants: leakage, time boundaries, formulas, counts and causality.

Synthetic random tensors are used solely to verify tensor shapes, parameter counts, and zero-leakage pipeline execution, not to reproduce manuscript accuracy.
"""
import copy
import os
import unittest
from unittest.mock import patch
import numpy as np
import torch
from benchmark import complexity
from data import make_dummy
from dataset_split import make_splits, causal_windows, role_windows
from metrics import regression_metrics, fmpd, bilateral_metrics, asymmetry_summary
from models import MODEL_NAMES, SITES, ScalarHeads, build_model, marker_indices
from preprocessing import Preprocessor
from train import prepare, fit, seed_all


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data, cls.holdout = make_dummy()
        cls.design = make_splits(cls.data, cls.holdout)

    def test_subject_partition(self):
        d, design = self.data, self.design
        seen = []
        for fold in design["folds"]:
            for role in fold:
                self.assertFalse(set(fold[role]) & set(self.holdout))
            self.assertFalse(set(fold["train"]) & set(fold["validation"]))
            self.assertFalse(set(fold["train"]) & set(fold["test"]))
            self.assertFalse(set(fold["validation"]) & set(fold["test"]))
            groups = [int(np.unique(d["group"][d["subject_id"] == s])[0]) for s in fold["validation"]]
            self.assertEqual(sorted(groups), [0, 1])
            seen.extend(fold["test"])
        self.assertEqual(sorted(seen), design["development"])
        self.assertEqual([len(f["test"]) for f in design["folds"]], [3, 3, 3, 3, 2])
        self.assertEqual([len(f["train"]) for f in design["folds"]], [9, 9, 9, 9, 10])

    def test_boundaries_and_shared_endpoints(self):
        d = copy.deepcopy(self.data)
        # Add frame and clock gaps inside trials, despite unchanged trial metadata.
        d["frame_idx"][20:48] += 1
        d["time_s"][75:96] += 0.5
        windows = causal_windows(d)
        for key in ("subject_id", "trial_id", "segment_id"):
            self.assertTrue(np.all(d[key][windows] == d[key][windows[:, :1]]))
        self.assertTrue(np.all(np.diff(d["frame_idx"][windows], axis=1) == 1))
        self.assertTrue(np.all(np.diff(d["time_s"][windows], axis=1) > 0))
        self.assertFalse(np.any((windows[:, 0] < 20) & (windows[:, -1] >= 20)))
        self.assertFalse(np.any((windows[:, 0] < 75) & (windows[:, -1] >= 75)))
        for name in MODEL_NAMES:
            _, roles = prepare(d, self.design["folds"][0], windows, "Model-8", name, "cpu")
            np.testing.assert_array_equal(roles["test"][2], role_windows(d, windows, self.design["folds"][0]["test"])[:, -1])

    def test_unseen_perturbation_does_not_change_training(self):
        d = self.data
        train = self.design["folds"][0]["train"]
        first = Preprocessor().fit(d, train)
        altered = copy.deepcopy(d)
        unseen = ~np.isin(d["subject_id"], train)
        altered["coords"][unseen] += np.arange(12)[None, :, None] * 1000
        altered["force"][unseen] += 1e8
        second = Preprocessor().fit(altered, train)
        for key in ("minimum", "maximum", "span", "mean", "scale", "fit_rows"):
            np.testing.assert_array_equal(getattr(first, key), getattr(second, key))
        windows = causal_windows(d)
        roles = self.design["folds"][0]
        _, p1 = prepare(d, roles, windows, "Model-8", "CNN", "cpu")
        _, p2 = prepare(altered, roles, windows, "Model-8", "CNN", "cpu")
        for a, b in zip(p1["train"][:2], p2["train"][:2]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        # Directly verify that changing OUTER TEST subjects cannot alter selected
        # weights/epoch, rather than merely checking preprocessing statistics.
        outer_only = copy.deepcopy(d)
        mask = np.isin(d["subject_id"], roles["test"] + self.holdout)
        outer_only["force"][mask] += 1e8
        _, p3 = prepare(outer_only, roles, windows, "Model-8", "FNN", "cpu")
        _, p4 = prepare(d, roles, windows, "Model-8", "FNN", "cpu")
        a, e1, h1 = fit(p3, "FNN", 8, 42, 2, "cpu")
        b, e2, h2 = fit(p4, "FNN", 8, 42, 2, "cpu")
        self.assertEqual((e1, h1), (e2, h2))
        for key in a.state_dict():
            torch.testing.assert_close(a.state_dict()[key], b.state_dict()[key], rtol=0, atol=0)

    def test_normalization_invariance_floor_roundtrip(self):
        d = copy.deepcopy(self.data)
        d["force"][:, 0] = 20
        p = Preprocessor().fit(d, self.design["folds"][0]["train"])
        x, y = p.transform(d)
        self.assertEqual(p.scale[0], 1e-3)
        self.assertTrue((x[:, p.origin] == 0).all())
        self.assertTrue((x >= 0).all() and (x <= 1).all())
        np.testing.assert_allclose(p.inverse_y(y), d["force"], rtol=1e-6, atol=1e-5)
        shifted = copy.deepcopy(d)
        shifted["coords"] += np.array([130, -77, 55])
        np.testing.assert_allclose(p.transform(shifted)[0], x, atol=1e-6)

    def test_metric_formulas_and_aggregation_order(self):
        p = Preprocessor().fit(self.data, self.design["folds"][0]["train"])
        y = self.data["force"][:100]
        result = regression_metrics(y, y, p)
        self.assertEqual(result["norm_MSE"], 0)
        self.assertEqual(result["RMSE_N"], 0)
        self.assertEqual(result["R2_channel_mean"], 1)
        self.assertAlmostEqual(regression_metrics(y, y + p.scale, p)["norm_MSE"], 1)
        self.assertIsNone(regression_metrics(np.ones((4, 92)), np.ones((4, 92)), p)["R2_channel_mean"])
        np.testing.assert_allclose(fmpd([100, 0], [80, 0]), [20, np.nan], equal_nan=True)
        result = bilateral_metrics(np.arange(46), np.zeros(46))
        self.assertAlmostEqual(result["Bilateral_MSE_N2"], np.mean(np.arange(46) ** 2))
        self.assertAlmostEqual(result["Bilateral_RMSE_N"] ** 2, result["Bilateral_MSE_N2"])
        d = copy.deepcopy(self.data)
        subject = d["subject_id"][0]
        rows = causal_windows(d)[:, -1]
        rows = rows[d["subject_id"][rows] == subject]
        forces = np.ones((len(rows), 92))
        # First trial L=100,R=50, second L=100,R=150. Trial-mean peaks
        # are both 100: FMPD is zero, although mean trial FMPD is nonzero.
        forces[:, 0::2] = 100
        forces[d["trial_id"][rows] == 0, 1::2] = 50
        forces[d["trial_id"][rows] == 1, 1::2] = 150
        self.assertEqual(asymmetry_summary(d, rows, forces)["FMPD_pct"], 0)

    def test_fmpd_anonymous_group_summaries(self):
        data = self.data
        rows = causal_windows(data)[:, -1]
        values = np.full((len(rows), 92), 100.0)
        group1 = data["group"][rows] == 1
        values[group1, 1::2] = 60
        # One group-1 subject has undefined zero/zero peak ratios.
        subject = np.unique(data["subject_id"][rows][group1])[0]
        values[data["subject_id"][rows] == subject] = 0
        result = asymmetry_summary(data, rows, values)
        groups = result["by_group"]
        bins = "FMPD_bin_counts_lt10_10to20_20to30_30to50_gt50"
        self.assertEqual(set(groups), {"0", "1"})
        self.assertEqual(groups["0"]["subjects"], 9)
        self.assertEqual(groups["1"]["subjects"], 9)
        self.assertEqual(groups["0"]["FMPD_pct"], 0)
        self.assertEqual(groups["1"]["FMPD_pct"], 40)
        self.assertEqual(groups["0"][bins], [414, 0, 0, 0, 0])
        self.assertEqual(groups["1"][bins], [0, 0, 0, 368, 0])
        self.assertEqual(groups["1"]["FMPD_undefined_pairs"], 46)
        np.testing.assert_array_equal(np.sum([g[bins] for g in groups.values()], axis=0), result[bins])
        self.assertEqual(sum(g["FMPD_undefined_pairs"] for g in groups.values()), result["FMPD_undefined_pairs"])
        self.assertAlmostEqual(result["FMPD_pct"], 40 * 368 / (414 + 368))
        selected = ~group1
        missing = asymmetry_summary(data, rows[selected], values[selected])["by_group"]["1"]
        self.assertIsNone(missing["FMPD_pct"])
        self.assertEqual(missing["subjects"], 0)
        self.assertEqual(missing[bins], [0] * 5)
        empty = asymmetry_summary(data, rows[:0], values[:0])
        self.assertEqual(empty["status"], "undefined_no_trials")
        self.assertEqual(empty["by_group"]["0"]["subjects"], 0)

    def test_device_determinism_configuration(self):
        self.assertIn("CUBLAS_WORKSPACE_CONFIG", os.environ)
        seed_all(42)
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
        # Exercise CUDA configuration without requiring a CUDA device.
        original_deterministic = torch.backends.cudnn.deterministic
        original_benchmark = torch.backends.cudnn.benchmark
        try:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
            with patch.object(torch.cuda, "is_available", return_value=True), \
                 patch.object(torch.cuda, "manual_seed_all") as manual_seed:
                seed_all(42, torch.device("cuda:0"))
                manual_seed.assert_called_with(42)
                self.assertTrue(torch.backends.cudnn.deterministic)
                self.assertFalse(torch.backends.cudnn.benchmark)
                self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())
            seed_all(42, "mps")
            self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())
        finally:
            torch.backends.cudnn.deterministic = original_deterministic
            torch.backends.cudnn.benchmark = original_benchmark
            seed_all(42)

    def test_architectures_counts_and_gradients(self):
        expected = {"CNN": (132124, 444416), "FNN": (17436, 17152), "LSTM": (62300, 835328),
                    "TCN": (74012, 1019648), "CNN-LSTM": (209180, 7724288)}
        for name in MODEL_NAMES:
            model = build_model(name)
            stats = complexity(model, name, 8)
            self.assertEqual((stats["parameters"], stats["MACs"]), expected[name])
            x = torch.randn((2, 15, 8, 3) if name in ("LSTM", "TCN", "CNN-LSTM") else (2, 8, 3))
            result = model(x)
            self.assertEqual(result.shape, (2, 92))
            result.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            heads = [m for m in model.modules() if isinstance(m, ScalarHeads)]
            self.assertEqual(len(heads), 1)
            self.assertEqual(len(heads[0].heads), 92)
            for module in model.modules():
                if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
                    self.assertTrue(torch.all(module.bias == 0))
        for configuration in SITES:
            indices = marker_indices(self.data["marker_names"], configuration)
            self.assertEqual(len(indices), len(set(indices)))
            model = build_model("CNN", len(indices)).eval()
            self.assertEqual(model(torch.randn(2, len(indices), 3)).shape, (2, 92))

    def test_tcn_no_future_dependency(self):
        model = build_model("TCN").eval()
        a = torch.randn(1, 24, 15)
        b = a.clone()
        b[:, :, 8:] += 1e4
        with torch.no_grad():
            np.testing.assert_array_equal(model.net(a)[:, :, :8], model.net(b)[:, :, :8])


if __name__ == "__main__":
    unittest.main(verbosity=2)
