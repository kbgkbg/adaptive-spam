import unittest

import torch

from lab.adaptation import actions, knn
from lab.dated import chronological
from lab.paired_adapt import feedback, stream
from lab.plm_adapt import N


class Recording:
    def __init__(self, base):
        self.base = base
        self.calls = []

    def start(self, method):
        self.calls.clear()
        return self

    def step(self, labels, steps=12):
        self.calls.append((labels.copy(), steps))
        acts = [
            ("spam" if labels.get(i) else "allow")
            for i in range(len(self.base))
        ]
        return {"combined": acts, "alone": acts}


class AdaptationTests(unittest.TestCase):
    def test_neighbor_vote_and_gate(self):
        x = torch.eye(4)
        base = torch.ones(4)
        y = knn(x, x[:3], torch.tensor([1.0, 0.0, 1.0]), base)
        torch.testing.assert_close(
            y, torch.tensor([1 + 2 / 3, 1 - 2 / 3, 1 + 2 / 3, 1])
        )
        with self.assertRaises(ValueError):
            knn(x, x, torch.ones(3), base)

    def test_no_direct_spam_from_extra_view(self):
        self.assertEqual(
            actions([0, 0, 1, 1], [None, 3, None]), ["allow", "review", "spam"]
        )

    def test_feedback_separation(self):
        a = feedback(range(N))
        b = feedback(range(N), True)
        self.assertEqual(len(a), 2 * N)
        self.assertEqual(a.keys() & b.keys(), set(range(2 * N, 3 * N)))
        self.assertEqual(sum(a.values()), sum(b.values()))

    def test_rotation_predicts_unseen_group(self):
        trial = Recording(["allow"] * (3 * N))
        groups = [list(range(11)), list(range(11, 21)), list(range(21, 31))]
        for public in (False, True):
            rows = stream(trial, "head", groups, public)
            self.assertEqual(sum(r["n"] for r in rows), 62)
            self.assertEqual(sum(r["alone"]["spam"] for r in rows), 0)

    def test_day_boundaries_and_last_day(self):
        prior = N * 3
        trial = Recording(["allow"] * prior + ["allow", "spam", "spam", "allow"])
        rows = [
            {"received_on": day, "label": label}
            for day, label in [
                ("01", "spam"),
                ("01", "normal"),
                ("02", "spam"),
                ("03", "spam"),
            ]
        ]
        frozen, daily, updates = chronological(trial, "head", prior, rows)
        self.assertEqual(updates, [{"normal": 1, "spam": 1}])
        self.assertEqual(trial.calls[1], ({prior: 1, prior + 1: 0}, 4))
        self.assertEqual(len(trial.calls), 2)
        self.assertEqual(daily["alone"], frozen["alone"])
        chronological(trial, "knn", prior, rows)
        self.assertEqual(len(trial.calls[1][0]), 2 * N + 2)
        with self.assertRaises(ValueError):
            chronological(trial, "head", prior, rows[::-1])

    def test_updates_affect_only_later_receipts(self):
        prior = N * 3
        trial = Recording(["allow"] * (prior + 3))

        def step(feedback, steps=12):
            return {"alone": ["spam" if steps == 4 else "allow"] * len(trial.base)}

        trial.step = step
        rows = [{"received_on": day, "label": "spam"} for day in ["01", "01", "02"]]
        frozen, online, _ = chronological(trial, "head", prior, rows)
        self.assertEqual(frozen["alone"], ["allow"] * 3)
        self.assertEqual(online["alone"], ["allow", "allow", "spam"])
