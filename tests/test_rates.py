import json
import unittest
from collections import Counter

import numpy as np

from base.data import Sample
from lab.common import SEEDS
from lab.factor_eval import REPORT
from lab.factors import distort
from lab.rate_eval import ALL, OUT, checks, paired_interval
from lab.rates import RATES, TRAINING, subsets


class RateTest(unittest.TestCase):
    def test_subsets_keep_exact_edits_and_class_strata(self):
        rows = [Sample(str(i % 3), "서비스 알림입니다 #", i % 2) for i in range(600)]
        targets = distort(rows)
        labels = [(r.source, r.label) for r in rows]
        total = Counter(labels[i] for i, r in enumerate(rows) if r.text != targets[i])
        prev = set()
        for pct, texts in subsets(rows):
            indices = {i for i, r in enumerate(rows) if r.text != texts[i]}
            self.assertLess(prev, indices)
            self.assertTrue(all(texts[i] == targets[i] for i in indices))
            self.assertEqual(
                Counter(labels[i] for i in indices),
                Counter({k: round(n * pct / 30) for k, n in total.items()}),
            )
            prev = indices
        self.assertEqual(texts, targets)

    def test_resample_messages_as_units(self):
        # Both seeds are paired on every resampled column.
        delta = np.array([[1, -1, 1, 0], [-1, 1, -1, 0]])
        self.assertEqual(paired_interval(delta), {"low": 0, "high": 0, "delta_pp": 0})
        self.assertEqual(paired_interval(np.array([[1, 0], [1, 0]]))["delta_pp"], 50)
        with self.assertRaises(ValueError):
            paired_interval(np.zeros((2, 0)))

    def test_completed_sweep(self):
        training = json.loads(TRAINING.read_text())
        self.assertEqual(training["n"], 44096)
        self.assertCountEqual(
            [(r["rate"], r["seed"]) for r in training["runs"]],
            [(t, s) for t in RATES for s in SEEDS],
        )
        for r in training["runs"]:
            self.assertEqual(r["changed"], sum(r["changed_by_label"]))
            self.assertEqual(len(r["epochs"]), 3)
            self.assertEqual(r["epochs"][r["selected"] - 1]["auth_fp"], 0)
        result = json.loads(OUT.read_text())
        previous = json.loads(REPORT.read_text())
        rows = result["models"]
        self.assertEqual(list(rows), list(map(str, ALL)))
        self.assertEqual(rows["0"], previous["models"]["base"])
        self.assertEqual(rows["30"], previous["models"]["D"])
        self.assertEqual(result["denominators"], previous["denominators"])
        for rate, intervals in result["paired"].items():
            self.assertEqual(result["checks"][rate], checks(rows["0"], rows[rate]))
            for subset, metrics in intervals.items():
                for key, summary in metrics.items():
                    n = result["denominators"][subset][key]
                    diff = sum(
                        arm[subset][key] - rows["0"][seed][subset][key]
                        for seed, arm in rows[rate].items()
                    )
                    self.assertAlmostEqual(
                        summary["delta_pp"],
                        100 * diff / (len(SEEDS) * n),
                        delta=0.00051,
                    )
