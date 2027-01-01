import json
import unittest
from collections import Counter
from math import isclose

import torch

from base.data import Sample
from base.model import compact
from lab.common import ROOT, SEEDS
from lab.factor_eval import check_alerts, effects, paired, star
from lab.factors import ARMS, distort, enrich, templates, weights


class FactorTest(unittest.TestCase):
    def test_source_weighting_preserves_each_total(self):
        rows = [
            Sample("sms.zip", "a", 1),
            *[Sample("korean.csv", "b", 1)] * 4,
            *[Sample("phishing.zip", "c", 0)] * 3,
            Sample("otp.csv", "d", 0),
            Sample("notification", "e", 0),
        ]
        w = weights(rows)
        self.assertAlmostEqual(w[0], 2 * w[1])
        for label in (0, 1):
            self.assertTrue(
                isclose(
                    sum(s for s, r in zip(w, rows, strict=True) if r.label == label),
                    sum(r.label == label for r in rows),
                )
            )
        self.assertEqual(w[-2:], [1, 1])

    def test_alerts_use_only_repeats(self):
        a, b = Sample("notification", "거래", 0), Sample("notification", "인증", 0)
        source = [a, b] * 129 + [Sample("sms.zip", "notice", 1)]
        result = enrich(source)
        self.assertEqual(result, enrich(source))
        self.assertEqual(result[-1], source[-1])
        self.assertEqual([r.label for r in result], [r.label for r in source])
        self.assertEqual(len({compact(t.text) for t in templates()}), 128)
        self.assertEqual(
            Counter(result), Counter([a, b, source[-1], *list(templates()) * 2])
        )
        with self.assertRaises(ValueError):
            check_alerts([next(templates())])

    def test_distortion_and_extra_view(self):
        text = "<url> 신청번호 #"
        rows = [Sample("sms.zip", text, i % 2) for i in range(80)]
        noisy = distort(rows)
        self.assertEqual(noisy, distort(rows))
        self.assertTrue(all(compact(v) == compact(text) for v in noisy))
        self.assertEqual(len(set(noisy)), 4)
        self.assertEqual(star(text), "<url> 신청★번호 #")
        self.assertNotIn(star(text), noisy)

    def test_pairing_tracks_both_directions(self):
        y = torch.tensor([True, True, False, False])
        baseline = torch.tensor([False, True, False, True])
        changes = paired(y, baseline, ~baseline)
        self.assertEqual(set(changes.values()), {1})
        with self.assertRaises(ValueError):
            paired(y, baseline, baseline[:1])

    def test_main_effect_uses_all_pairs(self):
        results = {
            arm: {
                str(seed): {
                    "reference": {"tp": i + int("N" in arm), "fp": 2 * int("D" in arm)}
                }
                for i, seed in enumerate(SEEDS)
            }
            for arm in ARMS
        }
        table = effects(results, {"reference": {"tp": 10, "fp": 5}})
        self.assertEqual(table["B"]["reference"], {"tp": 0, "fp": 0})
        self.assertEqual(table["D"]["reference"], {"tp": 0, "fp": 40})
        self.assertEqual(table["N"]["reference"], {"tp": 10, "fp": 0})

    def test_public_matrix_and_paired_counts(self):
        train = json.loads((ROOT / "reports/factor_training.json").read_text())
        trials = {(r["arm"], r["seed"]) for r in train["runs"]}
        self.assertEqual(len(trials), len(train["runs"]))
        self.assertEqual(trials, {(a, s) for a in ARMS[1:] for s in SEEDS})
        for row in train["runs"]:
            self.assertEqual(len(row["epochs"]), 3)
            epoch = max(row["epochs"], key=lambda e: (e["recall"], e["ap"], -e["fp"]))
            self.assertEqual(row["selected"], epoch["epoch"])
        report = json.loads((ROOT / "reports/factors.json").read_text())
        denom = report["denominators"]
        models = report["models"]
        self.assertEqual(set(models), set(ARMS))
        self.assertEqual(report["effects_pp"], effects(models, denom))
        for arms in models.values():
            self.assertEqual(set(arms), set(map(str, SEEDS)))
            for seed, groups in arms.items():
                self.assertEqual(set(groups), set(denom))
                for k, stats in groups.items():
                    for metric, n in denom[k].items():
                        if not n:
                            continue
                        baseline = models["base"][seed][k][metric]
                        self.assertEqual(
                            stats[metric],
                            baseline
                            + stats[metric + "_added"]
                            - stats[metric + "_lost"],
                        )
                        self.assertLessEqual(stats[metric + "_added"], n - baseline)
                        self.assertLessEqual(stats[metric + "_lost"], baseline)
