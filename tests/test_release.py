"""Small, local tests for the archived data and published analysis conventions."""

import hashlib
import json
import unittest

import numpy as np
import pandas as pd

from decc.archive import DATA, MAIN, METHODS, ROOT, agents, demands, runs, selections, targets
from decc.check_encoding import encode_goals
from decc.planning import build_metrics
from decc.matched import load_pairs, summarize


class ReleaseTests(unittest.TestCase):
    def test_hashes(self):
        for entry in (ROOT / "data/SHA256SUMS").read_text().splitlines():
            expected, path = entry.split("  ", 1)
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), expected, path)

    def test_keys(self):
        frame = runs()
        key = ["case_name", "source_run_id", "method", "stage"]
        self.assertEqual(len(frame), 1680)
        self.assertFalse(frame.duplicated(key).any())
        self.assertEqual(set(frame.method), set(METHODS))
        self.assertEqual(set(frame.stage), {"before_pf", "after_pf"})
        self.assertEqual(set(frame.source_run_id), set(range(10)))
        self.assertTrue(frame.num_drones.eq(128).all())
        self.assertEqual(set(frame.case_name), set(demands().index))
        self.assertTrue(frame.groupby("case_name").size().eq(40).all())

    def test_targets(self):
        demand = demands().to_numpy()
        self.assertEqual(demand.shape, (42, 256))
        np.testing.assert_equal(demand.sum(1), 2400)
        np.testing.assert_array_equal(encode_goals(demand), targets())
        self.assertEqual(int((targets().max(axis=(1, 2)) == 2).sum()), 15)

    def test_plan_dimensions_and_ids(self):
        for name, dim in zip(METHODS, [256, 24576]):
            n = 0
            for agent, costs, entries in agents(name):
                self.assertEqual(agent, n)
                self.assertTrue(np.isfinite(costs).all())
                self.assertEqual(entries.shape, (160, dim))
                if dim == 256:
                    np.testing.assert_equal(entries.sum(axis=1), 24)
                n += 1
            self.assertEqual(n, 128)

    def test_trace_coverage(self):
        frame = selections()
        config = pd.read_csv(MAIN / "configs.csv")
        key = ["method", "case_name"]
        self.assertEqual(
            config.groupby("method").size().to_dict(), {"Baseline": 42, "DECC-UAV": 29}
        )
        self.assertEqual(set(frame.groupby(key).groups), set(config.groupby(key).groups))
        self.assertTrue(frame.groupby(key + ["Run"]).size().eq(15).all())
        self.assertEqual(len(frame), 10650)
        self.assertFalse(frame.duplicated(key + ["Run", "Iteration"]).any())
        ids = frame.iloc[:, 4:].to_numpy()
        self.assertEqual(ids.shape[1], 128)
        self.assertTrue(((0 <= ids) & (ids < 160)).all())

    def test_archived_planning_aggregation(self):
        metrics = build_metrics()
        improvement = [m["matrix"][2].mean() for m in metrics.values()]
        np.testing.assert_allclose(improvement, [-2.718, 69.054, 16.916, 146.183], atol=0.001)

    def test_matching(self):
        pairs = load_pairs()
        self.assertEqual(len(pairs), 420)
        chosen, bins = summarize(pairs, 1.0)
        self.assertEqual(len(chosen), 58)
        self.assertEqual([b["pairs"] for b in bins], [1, 6, 16, 10, 8, 13])

    def test_costs(self):
        directory = DATA / "communication"
        storage = json.loads((directory / "compressed_candidate_storage.json").read_text())
        for method in METHODS:
            raw = (MAIN / f"{method}.agent_zlib").read_bytes()
            self.assertEqual(storage[method]["sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(len(pd.read_csv(directory / f"{method}_messages.csv")), 3811)

    def test_diagnostics(self):
        directory = DATA / "diagnostics"
        df = pd.read_csv(directory / "by_map.csv.gz")
        df["Coverage Ratio"] = df.TargetFile.str.split("_").str[2].astype(float)
        df["Algorithm"] = df.method.replace({"DECC-UAV": "Collision-aware"})
        df["Agent Number"] = df.agents
        keys = ["Algorithm", "Agent Number", "Coverage Ratio"]
        grouped = df.groupby(keys).mean(numeric_only=True)
        saved = pd.read_csv(directory / "grouped.csv").set_index(keys)
        np.testing.assert_allclose(grouped.loc[saved.index, saved.columns], saved, atol=1e-10)

    def test_outdoor(self):
        files = DATA / "outdoor"
        df = pd.read_csv(files / "per_uav.csv")
        self.assertEqual(len(df), 8)
        observed = pd.read_csv(files / "overall.csv").set_index("method")
        metrics = ["distance_m", "battery_drop_pp"]
        np.testing.assert_allclose(df.groupby("method")[metrics].sum(), observed[metrics])


if __name__ == "__main__":
    unittest.main()
