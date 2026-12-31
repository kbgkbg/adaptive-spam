import json
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import torch

from lab.common import ROOT, SEEDS
from lab.packed import decode, encode, filename, load_packed
from lab.plm import Matrix, tokenizer
from lab.retain import MODELS, POLICY, combine, inference, protected_cut
from lab.shallow import FAMILIES, checkpoint, load


class CompressionTests(unittest.TestCase):
    def test_quantize_per_row(self):
        matrix = torch.tensor([[0.0, 0.0, 0.0], [0.1, -0.1, 0.07], [-19.0, 21.0, 10.0]])
        q, scales = encode(matrix)
        self.assertEqual(q.dtype, torch.int8)
        restored = decode((q, scales))
        self.assertTrue((abs(restored - matrix) <= (scales / 2 + 1e-6)).all())
        self.assertTrue(torch.equal(restored[0], matrix[0]))
        self.assertTrue(torch.equal(decode(encode(matrix[1])), matrix[1]))

    def test_protection_and_strict_boundary(self):
        initial = torch.tensor([0.0, 2.0, 1.0, 3.0, -1.0])
        adapted = torch.tensor([4.0, 5.0, 2.0, 0.0, 6.0])
        normal = torch.tensor([True, True, True, False, False])
        cut = protected_cut(initial, 1.0, adapted, 1.0, normal)
        self.assertEqual(cut, 4.0)
        pred = combine(initial, 1.0, adapted, cut) > 0
        self.assertEqual(pred.tolist(), [False, True, False, True, True])
        self.assertEqual(protected_cut(initial, 1.0, adapted, 8.0, normal), 8.0)
        with self.assertRaises(ValueError):
            protected_cut(initial, 1.0, adapted, 1.0, ~torch.ones_like(normal))

    def test_public_experiments(self):
        for name, models in (("retain", MODELS), ("retain_packed", ("q12",))):
            data = json.loads((ROOT / f"reports/{name}.json").read_text())
            self.assertEqual(data["policy"], {**POLICY, "models": list(models)})
            self.assertEqual(
                (data["external"], data["alerts"], data["auth"]), (807, 68, 13)
            )
            self.assertEqual(len(data["runs"]), len(models) * len(SEEDS) * 5)
            for model in models:
                for seed in SEEDS:
                    rows = {
                        r["method"]: r
                        for r in data["runs"]
                        if r["name"] == model and r["seed"] == seed
                    }
                    self.assertEqual(
                        set(rows),
                        {"base", "head", "lora", "lora_retain", "head_retain"},
                    )
                    for method, r in rows.items():
                        self.assertNotIn("train_tp", r)
                        self.assertEqual(
                            r["external_tp"],
                            rows["base"]["external_tp"]
                            + r["external_new"]
                            - r["external_lost"],
                        )
                        if method.endswith("_retain"):
                            self.assertEqual(r["external_lost"], 0)
                            for k in ("alert_fp", "auth_fp", "public_fp", "public_tp"):
                                self.assertGreaterEqual(r[k], rows["base"][k])

    @unittest.skipUnless(
        find_spec("transformers")
        and filename(2718).exists()
        and all(checkpoint(n, 2718).exists() for n in FAMILIES),
        "local encoders required",
    )
    def test_checkpoint_and_shared_inference(self):
        x = Matrix(["[국제발신] 가상 인증번호 000000", "예시"], tokenizer(), "cpu")
        for n in FAMILIES:
            model, _ = load(n, 2718)
            self.assertEqual(len(model.encoder.encoder.layer), 4)
            self.assertTrue(x.score(model).isfinite().all())
        base, cut = load_packed(2718)
        for rank in (0, 8):
            from lab.lora import Recipe, configure
            from lab.plm_adapt import projections

            other, _ = load_packed(2718)
            configure(projections(other), Recipe(rank, 0.0005, True, 0.85, True))
            with torch.no_grad():
                for p in other.parameters():
                    if p.requires_grad:
                        p.add_(0.001)
            weights = {k: v for k, v in other.named_parameters() if v.requires_grad}
            state = {
                "weights": weights,
                "rank": rank,
                "sha": "test",
                "cut": 0.5,
                "extra_cut": 1.0,
            }
            real_load = torch.load

            def fake(path, *args, state=state, real_load=real_load, **kwargs):
                return (
                    real_load(path, *args, **kwargs)
                    if path == filename(2718)
                    else state
                )

            with (
                patch("lab.retain.fingerprint", return_value="test"),
                patch("torch.load", side_effect=fake),
            ):
                net, zero = inference(
                    "q12", 2718, "lora_retain" if rank else "head_retain"
                )
            self.assertEqual(zero, 0.0)
            self.assertIs(
                next(net.base.encoder.parameters()),
                next(net.adapter.encoder.parameters()),
            )
            expected = combine(x.score(base), cut, x.score(other), 1.0)
            torch.testing.assert_close(x.score(net), expected)
