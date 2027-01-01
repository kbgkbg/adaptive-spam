import json
import unittest

import numpy as np

from lab.common import SEEDS
from lab.contrast import ARMS
from lab.fpr import OUT, cutoffs, measure, shared_budget


class ValidationBudgetTests(unittest.TestCase):
    def test_boundary_and_ties(self):
        scores = np.arange(4673)
        self.assertEqual(int((scores > cutoffs(scores)[23]).sum()), 23)
        self.assertEqual(cutoffs([4, 4, 2] + [0] * 197), {0: 4})
        self.assertEqual(cutoffs([-2, -3]), {0: -2})

    def test_shared_count_skips_unattainable_values(self):
        left = cutoffs([5, 4, 4, 3] + [0] * 596)
        right = cutoffs([5, 4, 3, 3] + [0] * 596)
        self.assertEqual(max(left), 3)
        self.assertEqual(max(right), 2)
        self.assertEqual(shared_budget([left, right]), 1)
        self.assertEqual(shared_budget([left, cutoffs([0] * 600)]), 0)

    def test_invalid_negatives(self):
        for x in ([], [1, np.nan], [np.inf], [[1]]):
            with self.assertRaises(ValueError):
                cutoffs(x)

    def test_only_validation_negatives_can_set_threshold(self):
        labels = np.array([True, False, False, True])
        slices = {
            "test": np.arange(4),
            "otp": np.array([1, 2]),
            "otp_phishing": np.array([0, 3]),
        }
        for scale in (-100, 1, 100):
            result = measure(
                labels,
                np.array([scale, -1, -2, scale]),
                9,
                labels,
                scale * np.arange(4),
                slices,
                shared=0,
            )
            self.assertEqual(result["budget"]["cut"], -1)
            self.assertEqual(result["budget"]["validation"]["fp"], 0)
            self.assertEqual(result["original"]["cut"], 9)

    def test_report_coverage_and_budget(self):
        report = json.loads(OUT.read_text())
        self.assertEqual(report["validation_fpr_cap"], 0.005)
        den = report["denominators"]
        self.assertEqual(den["validation"]["fp"], 4673)
        self.assertEqual(den["test"], {"tp": 729, "fp": 4674})
        self.assertEqual(den["reference"], {"tp": 807, "fp": 68})
        self.assertEqual(den["otp"]["fp"], 696)
        self.assertEqual(den["otp_phishing"]["tp"], 105)
        self.assertEqual(den["ko_new"]["fp"], 20)
        self.assertEqual(
            set(report["models"]), {"tfidf", "v21", "base", "rate10", *ARMS}
        )
        for name, runs in report["models"].items():
            self.assertEqual(
                list(map(int, runs)),
                [2718] if name in ("tfidf", "v21") else list(SEEDS),
            )
            for run in runs.values():
                self.assertLessEqual(run["budget"]["validation"]["fp"], 23)
                self.assertEqual(
                    run["matched"]["validation"]["fp"], report["matched_validation_fp"]
                )
                self.assertGreaterEqual(run["matched"]["cut"], run["budget"]["cut"])
                for policy in ("original", "budget", "matched"):
                    for key, totals in den.items():
                        for metric, n in totals.items():
                            self.assertTrue(0 <= run[policy][key][metric] <= n)
