import copy
import json
import unittest
from importlib.util import find_spec

import numpy as np
import torch

from lab.branch import Branch, SharedDecision, graph, quantize, score, session
from lab.branch_eval import POLICY, REPORT, inputs, paired
from lab.common import ROOT, SEEDS
from lab.plm import PATH, Matrix, tokenizer
from lab.plm_predict import predict

ONNX = find_spec("onnx") and find_spec("onnxruntime")
LOCAL = find_spec("transformers") and (PATH / "q12_2718_r8.pt").exists()


class BranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_summaries(self):
        data = json.loads(REPORT.read_text())
        self.assertEqual(data["policy"], POLICY)
        self.assertEqual([r["seed"] for r in data["runs"]], list(SEEDS))
        previous = json.loads((ROOT / "reports/retain_packed.json").read_text())["runs"]
        for row in data["runs"]:
            self.assertNotIn("adapter", row)
            self.assertEqual(row["shared_margin_max_error"], 0)
            self.assertEqual(row["integer_ops"], 81)
            baseline = next(
                r
                for r in previous
                if r["seed"] == row["seed"] and r["method"] == "lora_retain"
            )
            for key in ("public_tp", "public_fp", "alert_fp", "auth_fp", "external_tp"):
                self.assertEqual(row["shared"][key], baseline[key])
            for key in ("ort_fp32_fixed", "ort_fp32", "ort_int8_fixed", "ort_int8"):
                result = row[key]
                self.assertNotIn("review", result)
                self.assertEqual(
                    result["external_tp"],
                    baseline["external_tp"]
                    + result["external_new"]
                    - result["external_lost"],
                )
                if not key.endswith("_fixed"):
                    valid = result["validation"]
                    self.assertEqual(valid["auth_fp"], 0)
                    self.assertLessEqual(valid["alert_fp"], 3)
                    self.assertLessEqual(valid["fp"], 23)
        bench = json.loads((ROOT / "reports/branch_bench.json").read_text())
        self.assertEqual(bench["runs"]["shared"]["flips"], 0)
        self.assertTrue(
            any(
                "Integer" in k or "DynamicQuantizeMatMul" in k
                for k in bench["cpu_int8_operators"]
            )
        )

    def test_cli_scope(self):
        with self.assertRaises(ValueError):
            predict("kd4", 2718, "example", "lora_retain", "ort_int8")

    @unittest.skipUnless(LOCAL, "public control weights required")
    @torch.inference_mode()
    def test_shared_mask_and_merge(self):
        pair = paired(2718, False)
        x = Matrix(["짧은 메시지", "word " * 512, "긴 문장 " * 12], tokenizer(), "cpu")
        shared = SharedDecision(pair)
        torch.testing.assert_close(x.score(shared), x.score(pair), rtol=0, atol=0)
        branch = shared.branch
        raw = x.score(branch)
        torch.testing.assert_close(raw, x.score(branch.merged()), rtol=2e-4, atol=2e-4)
        torch.testing.assert_close(raw, x.score(branch), rtol=0, atol=0)
        pair.adapter.encoder.embeddings_project = copy.deepcopy(
            pair.adapter.encoder.embeddings_project
        )
        pair.adapter.encoder.embeddings_project.bias.add_(1.0)
        with self.assertRaises(ValueError):
            Branch(pair)

    @unittest.skipUnless(ONNX and LOCAL, "ONNX and public control weights required")
    @torch.inference_mode()
    def test_independent_dynamic_inputs(self):
        branch = Branch(paired(2718, False))
        x = Matrix(["가", "word " * 500, "인증번호 000000"], tokenizer(), "cpu")
        cases = inputs(x)
        self.assertEqual(cases[1].shape, (1, 256))
        model = graph(branch)
        q = quantize(model)
        torch.testing.assert_close(
            score(session(model), cases), x.score(branch), rtol=2e-4, atol=2e-4
        )
        engine = session(q)
        scores = score(engine, cases)
        torch.testing.assert_close(scores[:1], score(engine, cases[:1]))
        self.assertEqual(
            sum(node.op_type == "MatMulInteger" for node in q.graph.node), 81
        )

    @unittest.skipUnless(ONNX, "ONNX required")
    def test_zero_weight_channel(self):
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        w = np.array([[0, 1], [0, -1]], np.float32)
        node = helper.make_node("MatMul", ["x", "w"], ["y"])
        g = helper.make_graph(
            [node],
            "test",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
            [numpy_helper.from_array(w, "w")],
        )
        m = helper.make_model(
            g, opset_imports=[helper.make_opsetid("", 18)], ir_version=9
        )
        quant = quantize(m)
        y = session(quant).run(None, {"x": np.array([[1.0, 0.0]], np.float32)})[0]
        np.testing.assert_allclose(y, [[0, 1]], atol=1e-5)
        self.assertEqual(m.graph.node[0].op_type, "MatMul")
        self.assertTrue(onnx.checker.check_model(quant) is None)
