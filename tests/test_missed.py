"""Synthetic tests only. No personal inputs or checkpoints required."""

import unittest
from unittest.mock import patch

import torch

from base.model import BaseModel, encode, pack
from lab.lora import Recipe, configure
from lab.missed import Bag, cohort, count, grouped
from lab.missed_cv import choose, folds


class MissedTests(unittest.TestCase):
    def test_template_split(self):
        messages = [
            "긴문자가나다라마바사123",
            "긴문자가나다라마바사456",
            "payment",
            "영어단어",
            "abc",
            "xyz",
            "운동",
        ]
        train, val, _, dist = grouped(messages, 2, 2718)
        self.assertEqual(0 in val, 1 in val)
        self.assertEqual(sorted(train + val), list(range(len(messages))))
        self.assertLess(max(dist), 0.7)
        held = []
        for fit, check in folds(messages):
            self.assertFalse(set(fit) & set(check))
            self.assertEqual(messages[0] in fit, messages[1] in fit)
            held.extend(check)
        self.assertCountEqual(held, messages)

    def test_only_allow(self):
        import json
        from unittest.mock import Mock

        source = Mock()
        source.read_text.return_value = json.dumps(
            {"messages": [{"body": chr(0xAC00 + i) * 6} for i in range(87)]}
        )
        actions = [
            {"action": k} for k in ["spam"] * 36 + ["review"] * 10 + ["allow"] * 41
        ]
        with (
            patch("lab.missed.load_model", return_value=(None, None)),
            patch("lab.missed.classify", side_effect=actions),
        ):
            plan, train, val, _ = cohort(source)
        self.assertEqual((len(train), len(val)), (31, 10))
        self.assertCountEqual(plan["train"] + plan["validation"], range(46, 87))

    def test_v1_zero_update(self):
        raw = BaseModel().eval()
        inputs = pack([encode("abc"), encode("sample")])
        expected = raw(*inputs).detach()
        model = Bag(raw).eval()
        params = configure(model, Recipe(8, 0.0005, True, 0.5, True))
        self.assertEqual(sum(p.numel() for p in params), 1537)
        torch.testing.assert_close(model(inputs), expected)
        model(inputs).sum().backward()
        self.assertIsNone(model.embedding.weight.grad)
        self.assertIsNone(model.encoder[0].weight.grad)
        self.assertIsNotNone(model.encoder[0].adapter[1].weight.grad)

    def test_net_and_review(self):
        scores = [0] * 31 + [1, 0, 0] + [0, 1, 1]
        result = count(
            scores,
            0,
            [False, True, False],
            [0.5, 0.1, 0.1],
            [False, False, True],
            [],
            [],
            [],
        )
        self.assertEqual(
            [result[k] for k in ("new", "lost", "tp", "review", "similar_tp")],
            [1, 1, 1, 1, 1],
        )

    def test_inner_guard(self):
        row = {"recovered": 1, "change_tp": 0, "change_alerts": 0, "change_auth": 0}
        bad = (0.002, 0.85, 32)
        good = (0.0005, 0.5, 64)
        trials = {bad: [dict(row, recovered=4, change_auth=1)] * 9}
        self.assertIsNone(choose(trials))
        trials[good] = [row] * 9
        self.assertEqual(choose(trials), good)
