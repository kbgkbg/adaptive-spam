import json
import unittest

import numpy as np

from lab.candidate import infer
from lab.common import ROOT


class FakeSession:
    def __init__(self):
        self.calls = 0

    def run(self, outputs, inputs):
        x = inputs["tokens"]
        if x.shape != (1, 514) or x.dtype != np.int32:
            raise ValueError("Wrong input contract")
        self.calls += 1
        return np.array([[self.calls]]), np.zeros((1, 128))


class CandidateTests(unittest.TestCase):
    def test_first_view_only_can_block(self):
        decision, views = infer(FakeSession(), {}, 1, "[국제발신] hello")
        self.assertEqual((decision, len(views)), ("review", 2))
        decision, views = infer(FakeSession(), {}, 1, "X" * 700)
        self.assertEqual((decision, len(views)), ("allow", 1))

    def test_frozen_export(self):
        report = json.loads((ROOT / "reports/candidate.json").read_text())
        self.assertEqual(report["parameters"], 198993)
        self.assertEqual(report["checkpoint"], "v2.1")
        self.assertEqual(sum(g["n"] for g in report["groups"].values()), 6349)
        for g in report["groups"].values():
            self.assertEqual(g["decision_changes"], 0)
            self.assertLessEqual(
                max(g["max_logit_error"], g["max_feature_error"]), 1e-4
            )
            self.assertGreaterEqual(g["views"], g["n"])
