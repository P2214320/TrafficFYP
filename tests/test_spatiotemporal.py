"""Synthetic regression checks; no private PeMS or GPU required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.spatiotemporal.data import DAY, prepare_frame
from src.spatiotemporal.models import ModelConfig, TrafficST, build_model
from src.spatiotemporal.experiment import train_one, Scores


def synthetic():
    times = pd.date_range("2026-01-01", periods=DAY * 4, freq="5min")
    t = np.arange(len(times), dtype=np.float32)
    ids = ["1", "2", "3", "4"]
    flows = np.stack([60 + 20 * np.sin((t - lag) * 2 * np.pi / DAY)
                      for lag in (0, 1, 3, 5)], axis=1)
    flows[10:14, 2] = np.nan
    flows[800:803, 0] = np.nan
    meta = pd.DataFrame({"freeway": ["5", "5", "5", "6"],
                         "dir": ["N", "N", "N", "S"],
                         "abs_pm": [1, 2, 3, 1],
                         "latitude": [33., 33.1, 33.2, 33.3],
                         "longitude": [-118., -118., -118., -118.]}, index=ids)
    return pd.DataFrame(flows, index=times, columns=ids), meta


class TrafficTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def bundle(self, wide=None):
        original, meta = synthetic()
        return prepare_frame(original if wide is None else wide, meta,
                             input_steps=24, horizon=12, stride=12, k=3)

    def test_split_graph_and_missing(self):
        wide, _ = synthetic()
        data = self.bundle(wide)
        changed = wide.copy()
        changed.iloc[data.split[0]:] += 10000
        other = self.bundle(changed)
        np.testing.assert_allclose(data.mean, other.mean)
        np.testing.assert_allclose(data.std, other.std)
        np.testing.assert_array_equal(data.sem, other.sem)
        np.testing.assert_allclose(data.test.profile, other.test.profile)
        self.assertNotIn(3, data.geo[0])
        self.assertEqual(data.geo[3].tolist(), [3, -1, -1])
        for ds, (lo, hi) in zip((data.train, data.val, data.test),
                                ((0, data.split[0]), (data.split[0], data.split[1]),
                                 (data.split[1], len(data.timestamps)))):
            for t in ds.origins:
                self.assertGreaterEqual(t, lo)
                self.assertLessEqual(t + ds.horizon, hi)
                self.assertLess(t - DAY + ds.horizon - 1, t)
        np.testing.assert_allclose(data.train.values[10:14, 2],
                                   np.repeat(data.train.values[9, 2], 4))
        self.assertFalse(data.train.observed[10:14, 2].any())
        self.assertTrue(np.isfinite(data.train.values).all())

    def test_cadence_and_corridor_selection(self):
        wide, meta = synthetic()
        wide = wide.drop(wide.index[400])
        data = prepare_frame(wide, meta, station_limit=3, input_steps=24,
                             horizon=12, stride=12, k=3)
        self.assertEqual(data.stations, ["1", "2", "3"])
        self.assertFalse(data.train.observed[400].any())
        self.assertEqual(len(data.timestamps), DAY * 4)

    def test_shapes_and_gradients(self):
        data = self.bundle()
        batch = next(iter(DataLoader(data.train, batch_size=2)))
        for arch in ("pdformer_lite", "sparse_gnn", "patch_time_only", "legacy_transformer"):
            cfg = ModelConfig(architecture=arch, history=24, horizon=12, patch=6,
                              hidden=8, heads=2, layers=1, node_chunk=2)
            model = build_model(cfg, data.geo, data.sem)
            y = model(batch["x"], batch["past_codes"], batch["seasonal"])
            self.assertEqual(tuple(y.shape), (2, 12, 4))
            torch.testing.assert_close(y, batch["seasonal"])
            loss = (y - batch["y"]).square().mean()
            loss.backward()
            opt = torch.optim.SGD(model.parameters(), lr=.01)
            opt.step()
            opt.zero_grad()
            model(batch["x"], batch["past_codes"], batch["seasonal"]).square().mean().backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            if arch == "pdformer_lite":
                self.assertGreater(model.blocks[0].geo.query.weight.grad.abs().sum().item(), 0)

    def test_full_network_long_horizon_shape(self):
        # CPU forward smoke test, not a full training or memory benchmark.
        nodes = 1913
        ids = np.arange(nodes)
        graph = np.stack([ids, (ids + 1) % nodes], axis=1)
        cfg = ModelConfig(history=288, horizon=144, patch=12, hidden=8,
                          heads=2, layers=1, node_chunk=128)
        model = TrafficST(cfg, graph, graph).eval()
        with torch.no_grad():
            x = torch.zeros(1, 288, nodes, 2)
            codes = torch.arange(288).unsqueeze(0)
            baseline = torch.ones(1, 144, nodes)
            pred = model(x, codes, baseline)
        self.assertEqual(tuple(pred.shape), (1, 144, nodes))
        torch.testing.assert_close(pred, baseline)

    def test_masked_metrics(self):
        scores = Scores(2)
        pred = torch.tensor([[[3., 100.], [5., 2.]]])
        y = torch.tensor([[[1., 0.], [2., 2.]]])
        mask = torch.tensor([[[True, False], [True, True]]])
        scores.add(pred, y, mask, torch.ones(1, 1, 2))
        m = scores.summary()
        self.assertEqual(m["observations"], 3)
        self.assertAlmostEqual(m["mae"], 5 / 3)
        self.assertAlmostEqual(m["rmse"], (13 / 3) ** .5)

    def test_train_checkpoint_evaluate(self):
        data = self.bundle()
        cfg = ModelConfig(history=24, horizon=12, patch=6, hidden=8, heads=2,
                          layers=1, node_chunk=2)
        model = TrafficST(cfg, data.geo, data.sem)
        with tempfile.TemporaryDirectory() as tmp:
            results = train_one(model, data, device=torch.device("cpu"), batch_size=2,
                                epochs=1, patience=2, lr=.001, seed=42,
                                run_dir=Path(tmp), horizon=12, max_batches=2)
            self.assertTrue((Path(tmp) / "best.pt").exists())
            self.assertTrue((Path(tmp) / "history.json").exists())
            self.assertEqual(set(results) - {"best_epoch", "best_val_mae"},
                             {"model", "seasonal_naive", "persistence", "historical_average"})
            self.assertEqual(results["model"]["observations"],
                             results["seasonal_naive"]["observations"])
            self.assertIn("60min", results["model"]["horizons"])


if __name__ == "__main__":
    unittest.main()
