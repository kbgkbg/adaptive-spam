import json
import random
import unittest
from unittest.mock import patch

import torch

from lab.common import ROOT, SEEDS
from lab.lora import LAB, Recipe, group_split, pick, updates
from lab.lora_merge import merged_copy
from lab.models import Projection, Tiny
from lab.predict import restore


class LoRATests(unittest.TestCase):
    def test_groups(self):
        rows = [
            ("auth", "코드 123"),
            ("auth", "코드 456"),
            ("bank", "입금"),
            ("delivery", "배송"),
        ]
        for seed in range(10):
            feedback, hold = group_split(rows, 2, random.Random(seed))
            self.assertEqual(len(feedback), 2)
            self.assertEqual(len(hold), 2)
            self.assertEqual(rows[0] in feedback, rows[1] in feedback)

    def test_frozen(self):
        torch.manual_seed(21)
        base = Tiny(10).eval()
        before = {k: v.clone() for k, v in base.state_dict().items()}
        train = torch.tensor([[2, 4, 3], [2, 5, 3], [2, 6, 3], [2, 7, 3]])
        y = torch.tensor([1.0, 0.0, 1.0, 0.0])
        _, adapted = next(
            updates(base, Recipe(4, 0.002, False, 0.5), 42, 2, train, y, 4)
        )
        for name, param in adapted.named_parameters():
            self.assertEqual(param.requires_grad, ".adapter." in name)
            if name in before:
                self.assertTrue(torch.equal(param, before[name]))
        self.assertFalse(torch.equal(base(train), adapted(train)))
        merged = merged_copy(adapted)
        torch.testing.assert_close(merged(train), adapted(train), rtol=0, atol=1e-5)
        self.assertTrue(
            all(
                m.adapter is None for m in merged.modules() if isinstance(m, Projection)
            )
        )
        self.assertTrue(
            all(
                m.adapter is not None
                for m in adapted.modules()
                if isinstance(m, Projection)
            )
        )
        with self.assertRaises(ValueError):
            merged_copy(merged)
        self.assertTrue(
            all(torch.equal(v, before[k]) for k, v in base.state_dict().items())
        )

    def test_selection_rejects_unsafe_seed(self):
        rows = [{"family": "base", "seed": s, "tp": 95, "positive": 100} for s in SEEDS]
        for seed in SEEDS:
            for step in [4, 12, 32, 64]:
                rows.append(
                    {
                        "family": "lora",
                        "seed": seed,
                        "steps": step,
                        "config": {
                            "rank": 4,
                            "lr": 0.001,
                            "head": True,
                            "feedback": 0.5,
                        },
                        "auth_fp": int(step == 12 and seed == 2718),
                        "fp": 0,
                        "alert_fp": 4 if step == 32 else 1,
                        "tp": 90 if step == 64 else 95,
                        "positive": 100,
                        "dev_tp": step,
                        "dev_n": 100,
                    }
                )
        self.assertEqual(pick(rows, "lora")["steps"], 4)

    def test_lock(self):
        initial = json.loads((ROOT / "reports/lora_search.json").read_text())
        extra = json.loads((ROOT / "reports/lora_hard.json").read_text())
        for data, rows in [
            (initial, initial["runs"]),
            (extra, initial["runs"] + extra["runs"]),
        ]:
            for family in ("head", "lora"):
                self.assertEqual(pick(rows, family), data["winners"][family])
        self.assertEqual(len(initial["runs"]) + len(extra["runs"]), 579)

    def test_paired_reports(self):
        data = json.loads((ROOT / "reports/lora_eval.json").read_text())
        self.assertEqual(
            data["winners"],
            json.loads((ROOT / "reports/lora_hard.json").read_text())["winners"],
        )
        rows = data["runs"]
        self.assertEqual(len(rows), len({(r["name"], r["n"], r["seed"]) for r in rows}))
        for r in rows:
            self.assertEqual((r["positive"], r["normal"]), (807, 68))
            self.assertLessEqual(r["auth_fp"], r["fp"])
        merge = json.loads((ROOT / "reports/lora_merge.json").read_text())
        self.assertEqual(
            {(m["seed"], m["n"]) for m in merge},
            {(r["seed"], r["n"]) for r in rows if r["name"] == "lora_cal"},
        )
        self.assertLess(max(m["max_error"] for m in merge), 1e-4)
        self.assertEqual(sum(m["cases"] for m in merge), 225)

    @unittest.skipUnless((LAB / "tiny_2718_100.pt").is_file(), "local adapter required")
    def test_local_version(self):
        with (
            patch("lab.lora.base_hash", return_value="different"),
            self.assertRaises(ValueError),
        ):
            restore("tiny", 2718, "lora41", 100)
        model, ck = restore("tiny", 2718, "lora41", 100)
        report = json.loads((ROOT / "reports/lora_eval.json").read_text())
        row = next(
            r
            for r in report["runs"]
            if r["seed"] == 2718 and r["n"] == 100 and r["name"] == "lora_cal"
        )
        self.assertEqual(ck["threshold"], row["cut"])
        self.assertEqual(
            sum(p.numel() for p in model.parameters() if p.requires_grad),
            row["trainable"],
        )
