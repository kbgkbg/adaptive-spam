import copy
import json
import unittest
from importlib.util import find_spec

import torch

from lab.branch import Branch, graph, quantize, score, session
from lab.branch_eval import inputs, paired
from lab.common import SEEDS
from lab.mixed import (
    SENSITIVITY,
    layer_index,
    mixed_graph,
    projections_by_depth,
    ranking,
)
from lab.mixed_eval import REPORT
from lab.mixed_select import SELECT, candidates, locked, select
from lab.plm import PATH, Matrix, tokenizer


class MixedTests(unittest.TestCase):
    def test_two_tails(self):
        self.assertEqual(layer_index("/project/MatMul"), 0)
        for branch in ("first", "second"):
            self.assertEqual(
                layer_index(f"/{branch}.3/attention/self/value/MatMul"), 12
            )
        with self.assertRaises(ValueError):
            layer_index("/head/MatMul")

    def test_selection_replay(self):
        sensitivity = json.loads(SENSITIVITY.read_text())
        order = ranking(sensitivity["trials"])
        self.assertEqual(order, sensitivity["ranking"])
        self.assertEqual(sorted(order), list(range(13)))
        with self.assertRaises(ValueError):
            ranking([r for r in sensitivity["trials"] if r["seed"] != SEEDS[0]])
        trials = json.loads(SELECT.read_text())
        winner = select(trials["runs"], order)
        self.assertEqual(candidates(order)[winner], locked())
        corrupted = copy.deepcopy(trials["runs"])
        for trial in corrupted:
            if trial["name"] == winner:
                trial["validation"]["auth_fp"] = 1
        self.assertNotEqual(select(corrupted, order), winner)
        with self.assertRaises(ValueError):
            select(trials["runs"][:-1], order)

    def test_public_regression(self):
        data = json.loads(REPORT.read_text())
        self.assertEqual(data["keep"], locked())
        self.assertEqual([r["seed"] for r in data["runs"]], list(SEEDS))
        prior = json.loads(REPORT.with_name("branch.json").read_text())["runs"]
        for r, p in zip(data["runs"], prior, strict=True):
            self.assertNotIn("tp", r)
            self.assertNotIn("adapter", r)
            self.assertEqual(
                r["external_tp"],
                p["ort_fp32"]["external_tp"] + r["external_new"] - r["external_lost"],
            )
            self.assertEqual(r["validation"]["auth_fp"], 0)
            self.assertLessEqual(r["validation"]["fp"], 23)
            self.assertLessEqual(r["validation"]["alert_fp"], 3)

    @unittest.skipUnless(
        all(find_spec(p) for p in ("onnx", "onnxruntime", "transformers"))
        and (PATH / "q12_2718_r8.pt").exists(),
        "local public adapter and ONNX required",
    )
    @torch.inference_mode()
    def test_precision_map(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        fp = graph(Branch(paired(2718, False)))
        groups = projections_by_depth(fp)
        keep = locked()
        mixed = mixed_graph(fp, keep)
        unchanged = {node.name for node in mixed.graph.node if node.name in groups}
        self.assertEqual(unchanged, {k for k, v in groups.items() if v in keep})
        with self.assertRaises(ValueError):
            quantize(fp, keep_fp32={"typo"})
        with self.assertRaises(ValueError):
            mixed_graph(fp, [13])
        engine = session(mixed)
        x = inputs(Matrix(["가", "word " * 300, "인증번호 000000"], tokenizer(), "cpu"))
        logits = score(engine, x)
        torch.testing.assert_close(logits[2:], score(engine, x[2:]))
