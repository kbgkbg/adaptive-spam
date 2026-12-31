import json
import unittest
from importlib.util import find_spec

import torch
from torch.nn import functional as F

from lab.common import ROOT, SEEDS
from lab.distill import objective
from lab.lora import Recipe, configure
from lab.plm import PATH, Matrix, restore, tokenizer, verify
from lab.plm_adapt import direction, margin, pick, projections
from lab.plm_audit import paired
from lab.plm_eval import perturb
from lab.plm_predict import decide


class PLMTests(unittest.TestCase):
    def test_teacher_detached(self):
        s = torch.tensor([0.2, -1.0], requires_grad=True)
        t = torch.tensor([0.6, -0.3], requires_grad=True)
        y = torch.tensor([1.0, 0.0])
        weight = torch.tensor(2.0)
        self.assertTrue(
            torch.equal(
                objective(s, y, weight, t, 0),
                F.binary_cross_entropy_with_logits(s, y, pos_weight=weight),
            )
        )
        self.assertAlmostEqual(objective(s, y, weight, s, 1).item(), 0.0)
        objective(s, y, weight, t, 0.3).backward()
        self.assertIsNone(t.grad)
        self.assertTrue(s.grad.isfinite().all())

    def test_decision_and_noise(self):
        self.assertEqual(perturb("가나다라마바사 # <url>"), "가나.다라.마바.사 # <url>")
        self.assertEqual(decide([2.0, 4.0], 2.0), "review")
        self.assertEqual(decide([2.0], 2.0), "allow")
        self.assertEqual(decide([3.0, 0.0], 2.0), "spam")

    def test_prototypes(self):
        h = torch.tensor([[1.0, 0.0]] * 31 + [[0.0, 1.0]] * 31)
        self.assertTrue((margin(h, *direction(h))[:31] > 0).all())
        with self.assertRaises(ValueError):
            direction(h[:30])
        data = json.loads((ROOT / "reports/plm_adapt.json").read_text())
        self.assertEqual(pick(data["trials"]), data["scale"])
        with self.assertRaises(ValueError):
            pick(data["trials"][1:])

    def test_paired_changes(self):
        before = torch.tensor([False, True, False, True])
        after = torch.tensor([True, True, False, False])
        self.assertEqual(paired(before, after), {"tp": 2, "new": 1, "lost": 1})

    def test_public_adaptation(self):
        from base.data import Sample
        from lab.missed import public_counts

        rows = [Sample("test", "a", 0), Sample("test", "b", 1)]
        normal = [("auth", "c"), ("delivery", "d")]
        hits = public_counts([False, True, True, True, False], normal, rows, ["e"])
        self.assertEqual(
            hits,
            {
                "alert_fp": 1,
                "auth_fp": 0,
                "public_tp": 1,
                "public_fp": 1,
                "external_tp": 0,
            },
        )
        runs = json.loads((ROOT / "reports/plm_adapt.json").read_text())["runs"]
        for row in runs:
            self.assertEqual(set(row), {"name", "seed", "cut", *hits})
            self.assertIn(
                row["name"], ("base", "public_head", "public_lora", "public_proto")
            )

    def test_public_counts(self):
        r = json.loads((ROOT / "reports/plm_eval.json").read_text())
        self.assertEqual((r["external"], r["alerts"], r["auth"]), (1007, 118, 34))
        self.assertEqual(len(r["runs"]), 10)
        for row in r["runs"]:
            self.assertEqual(
                row["smishing_tp"] - row["dotted_lost"] + row["dotted_new"],
                row["dotted_tp"],
            )
            self.assertLessEqual(row["auth_fp"], row["notification_fp"])
        for file, n in [("koelectra", 3), ("distill", 6)]:
            runs = json.loads((ROOT / f"reports/{file}.json").read_text())["runs"]
            self.assertEqual(len(runs), n)
            self.assertEqual({r["seed"] for r in runs}, set(SEEDS))
            for run in runs:
                best = run["best"]
                self.assertLessEqual(best["fp"], 23)
                self.assertLessEqual(best["alert_fp"], 3)
                self.assertEqual(best["auth_fp"], 0)
                self.assertEqual(
                    best,
                    max(
                        run["validation"],
                        key=lambda x: (x["recall"], x["ap"], -x["fp"]),
                    ),
                )

    @unittest.skipUnless(
        find_spec("transformers") and (PATH / "teacher_2718.pt").is_file(),
        "local KoELECTRA required",
    )
    def test_teacher_and_adapter(self):
        verify()
        model, _ = restore(2718)
        m = Matrix(["ko test", "한글 문자", "가나다라 " * 500], tokenizer(), "cpu")
        self.assertEqual(m.ids.shape, (3, 256))
        scores = m.score(model)
        self.assertTrue(torch.allclose(scores[:1], model(m.ids[:1, :10]), atol=1e-4))
        projections(model)
        trainable = configure(model, Recipe(8, 0.0005, True, 0.85, True))
        self.assertEqual(sum(p.numel() for p in trainable), 33025)
        torch.testing.assert_close(m.score(model), scores)
        self.assertFalse(model.encoder.embeddings.word_embeddings.weight.requires_grad)
