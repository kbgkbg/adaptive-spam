import json
import unittest

from base.data import Sample
from lab.common import SEEDS
from lab.otp_eval import OUT, gates
from lab.otp_train import ARMS, TRAINING, diverse, loss_weights
from lab.rate_eval import OUT as PRIOR


class OtpTest(unittest.TestCase):
    def test_weights_do_not_change_class_balance(self):
        rows = [
            Sample("notification", "인증번호 #", 0),
            Sample("notification", "입금 안내 #", 0),
            Sample("sms.zip", "verification code", 1),
            Sample("sms.zip", "other", 1),
        ]
        for paired in (True, False):
            w = loss_weights(rows, paired)
            self.assertAlmostEqual(w[0] + w[1], 2)
            self.assertAlmostEqual(w[2] + w[3], 2)
            self.assertAlmostEqual(w[0] / w[1], 2)
            self.assertAlmostEqual(w[2] / w[3], 2 if paired else 1)

    def test_templates_only_replace_unmodified_repeats(self):
        rows = [Sample("notification", "인증번호 #", 0)] * 66 + [
            Sample("sms.zip", "otp", 1)
        ]
        views = [r.text for r in rows]
        views[1] = "인 증번호 #"
        new, edited = diverse(rows, views)
        self.assertEqual(new[:2], rows[:2])
        self.assertEqual(edited[:2], views[:2])
        self.assertEqual(new[-1], rows[-1])
        self.assertEqual(
            len({r.text for r in new if r.source == "synthetic_alert"}), 64
        )
        self.assertEqual([r.label for r in new], [r.label for r in rows])

    def test_otp_control_and_changes(self):
        train = json.loads(TRAINING.read_text())
        self.assertCountEqual(
            [(r["arm"], r["seed"]) for r in train["runs"]],
            [(a, s) for a in ARMS for s in SEEDS],
        )
        self.assertTrue(all(r["changed"] == 4345 for r in train["runs"]))
        report = json.loads(OUT.read_text())
        results = report["models"]
        prior = json.loads(PRIOR.read_text())
        for name, source in (("base", "0"), ("rate10", "10")):
            for seed, groups in prior["models"][source].items():
                for group, stats in groups.items():
                    for k in ("tp", "fp"):
                        self.assertEqual(
                            results[name][seed][group].get(k), stats.get(k)
                        )
        for arm in ARMS:
            self.assertEqual(report["checks"][arm], gates(results, arm))
            for seed, groups in results[arm].items():
                self.assertEqual(set(groups), set(report["denominators"]))
                for group, stats in groups.items():
                    for k in ("tp", "fp"):
                        if k not in stats:
                            continue
                        prev = results["rate10"][seed][group][k]
                        self.assertEqual(
                            stats[k], prev + stats[k + "_added"] - stats[k + "_lost"]
                        )
                        self.assertLessEqual(stats[k], report["denominators"][group][k])
            for group, interval in report["changes_vs_rate10"][arm].items():
                key = "tp" if group == "otp_phishing" else "fp"
                delta = sum(
                    results[arm][str(s)][group][key]
                    - results["rate10"][str(s)][group][key]
                    for s in SEEDS
                )
                self.assertAlmostEqual(
                    interval["delta_pp"],
                    100 * delta / (3 * report["denominators"][group][key]),
                    delta=0.00051,
                )
