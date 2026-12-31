import json
import unittest

import torch

from base.fetch import ROOT
from lab.common import OUT
from lab.models import CNN, Tiny
from lab.personal import attach, neighbors
from lab.predict import classify, restore


class LabTests(unittest.TestCase):
    def test_padding(self):
        short = torch.tensor([[2, 5, 3]])
        for model in [CNN(6, pool=x) for x in ("both", "mean", "max")] + [Tiny(6)]:
            model.eval()
            with torch.inference_mode():
                torch.testing.assert_close(
                    model(short),
                    model(torch.tensor([[2, 5, 3, 0, 0]])),
                    atol=1e-5,
                    rtol=1e-5,
                )

    def test_feedback(self):
        model = Tiny(7).eval()
        x = torch.tensor([[2, 6, 3]])
        expected = model(x)
        params = attach(model, 4)
        torch.testing.assert_close(model(x), expected)
        self.assertEqual(sum(p.numel() for p in params), 3201)
        model(x).sum().backward()
        self.assertIsNone(model.embed.weight.grad)
        self.assertIsNotNone(model.blocks[0].q.adapter[1].weight.grad)
        self.assertTrue(
            neighbors(
                torch.eye(2),
                torch.tensor([[1.0, 0.0]]),
                torch.tensor([1.0, 0.0]),
                torch.tensor([-0.1]),
                0.0,
            ).item()
        )

    def test_study(self):
        runs = json.loads((ROOT / "reports/study.json").read_text())["runs"]
        self.assertEqual(len(runs), 116)
        for run in runs:
            self.assertLessEqual(run["best"]["alert_fp"], 3)
            self.assertEqual(run["best"]["auth_fp"], 0)
            self.assertLessEqual(run["best"]["fp"], 23)
        self.assertEqual(len({(r["seed"], r["name"]) for r in runs}), len(runs))

    @unittest.skipUnless(
        (OUT / "tiny_2718_lora4_100.pt").exists(), "simulation required"
    )
    def test_reload(self):
        for method in ("head", "lora4", "lora8"):
            model, ck = restore("tiny", 2718, method, 100)
            self.assertEqual(classify(model, ck, "[국제발신]")["action"], "allow")
            self.assertTrue(torch.isfinite(model(torch.tensor([[2, 3]]))).all())

    @unittest.skipUnless(
        (ROOT / "ios/Generated/Metadata.json").exists(), "local model required"
    )
    def test_export(self):
        import numpy as np
        import onnxruntime as ort

        meta = json.loads((ROOT / "ios/Generated/Metadata.json").read_text())
        file = OUT / ("v21.onnx" if meta["checkpoint"] == "v2.1" else "optuna.onnx")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        session = ort.InferenceSession(
            str(file), opts, providers=["CPUExecutionProvider"]
        )
        for fixture in meta["fixtures"]:
            x = np.zeros((1, 514), dtype=np.int32)
            x[0, : len(fixture["ids"])] = fixture["ids"]
            logit, features = session.run(None, {"tokens": x})
            self.assertEqual(features.shape, (1, 128))
            self.assertAlmostEqual(logit.item(), fixture["logit"], places=4)

    def test_swift_syntax(self):
        try:
            import tree_sitter_swift
            from tree_sitter import Language, Parser
        except ImportError:
            self.skipTest("Optional Swift parser missing")
        parser = Parser(Language(tree_sitter_swift.language()))
        for file in (ROOT / "ios").rglob("*.swift"):
            self.assertFalse(
                parser.parse(file.read_bytes()).root_node.has_error, file.name
            )
