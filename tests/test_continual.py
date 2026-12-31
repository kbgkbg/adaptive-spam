import json
import unittest

from lab.common import ROOT, SEEDS
from lab.continual import batches, schedules


class ContinualTest(unittest.TestCase):
    def test_rotation_preserves_groups(self):
        texts = ["사과농장", "사과농장", "연필깎이", "택배상자", "알림장"]
        groups = batches(texts)
        self.assertTrue(any({0, 1} <= set(g) for g in groups))
        arms = list(schedules(groups))
        self.assertEqual(arms[0], ("joint", [list(range(len(texts)))]))
        self.assertEqual(len(arms), 7)
        for name in ("latest", "replay"):
            orders = [order for arm, order in arms if arm == name]
            self.assertEqual([order[0] for order in orders], groups)
            for order in orders:
                self.assertEqual(
                    sorted(i for g in order for i in g), list(range(len(texts)))
                )
        with self.assertRaises(ValueError):
            batches(["사과농장"] * 4)

    def test_public_results_have_no_personal_evaluation(self):
        report = json.loads((ROOT / "reports/continual.json").read_text())
        self.assertEqual(len(report["rows"]), 8 * len(SEEDS))
        for row in report["rows"]:
            self.assertIsNone(row["held"])
            if row["arm"] in ("latest", "replay"):
                steps = row["stages"]
                self.assertEqual(sum(s["n"] for s in steps), 31)
                self.assertEqual(steps[0]["prior"], steps[0]["base"])
                self.assertTrue(all(s["prior"] >= s["base"] for s in steps))
