import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from lab import prospective as study
from lab.common import ROOT, SEEDS
from lab.followup import METHODS, group_spam, report

DAY = date(2027, 1, 1)


def message(body, kind="spam", offset=0):
    return {
        "body": body,
        "received_on": (DAY + timedelta(days=offset)).isoformat(),
        "label": "spam" if kind == "spam" else "normal",
        "category": kind,
        "confirmed": True,
    }


def decisions(rows):
    result = {"v21": ["allow"] * len(rows)}
    for seed in SEEDS:
        for name in METHODS:
            result[f"{name}_{seed}"] = ["allow"] * len(rows)
    return result


class FollowupTests(unittest.TestCase):
    def test_history_and_unique_templates(self):
        rows = [
            message("반복 캠페인 333"),
            message("다른 형태의 스팸 12"),
            message("다른 형태의 스팸 22"),
            message("결제 안내", "payment"),
        ]
        groups = group_spam(rows, ["반복 캠페인 123"])
        self.assertEqual(groups["prior_template"], [0])
        self.assertEqual(groups["new_template"], [1, 2])
        self.assertEqual(groups["new_template_first"], [1])

    def test_sample_counts_and_pairing(self):
        rows = [message("경품입니다"), message("[국제발신] 임시 인증번호 0000", "auth")]
        preds = decisions(rows)
        preds["base_2718"] = ["review", "allow"]
        preds["personal_lora_2718"] = ["spam", "review"]
        r = report(rows, preds, ["기존 신고 문자"])
        self.assertEqual(r["counts"]["international_auth"], 1)
        self.assertEqual(r["metrics"]["personal_lora_2718"]["auth"]["review"], 1)
        self.assertEqual(r["metrics"]["personal_lora_2718"]["normal"]["spam"], 0)
        self.assertIsNone(r["metrics"]["base_2718"]["delivery"]["spam_rate"])
        self.assertEqual(
            r["personal_lora_vs"]["base_2718"]["new_template_first"]["from_review"], 1
        )
        preds["base_2718"][1] = "spam"
        with self.assertRaises(ValueError):
            report(rows, preds)

    def test_input_and_redaction(self):
        row = message("[국제발신] 인증번호 123456 https://example.invalid/data", "auth")
        masked = study.clean(row)
        self.assertEqual(masked["body"], "[국제발신] 인증번호 # <url>")
        self.assertEqual(study.clean(masked), masked)
        for change in [
            {"confirmed": False},
            {"confirmed": 1},
            {"label": "spam"},
            {"body": "[국제발신]"},
            {"sender": "test"},
            {"received_on": "unknown"},
        ]:
            with self.assertRaises(ValueError):
                study.clean({**row, **change})

    def test_window_boundaries(self):
        end = DAY + timedelta(days=14)
        rows = [message("later", offset=13), message("first")]
        start, valid = study.window(rows, DAY, end, final=True)
        self.assertEqual(start, DAY.isoformat())
        self.assertEqual(valid[0]["body"], "first")
        with self.assertRaises(ValueError):
            study.window(rows, DAY, end - timedelta(days=1), final=True)
        for offset in (-1, 14, 15):
            with self.assertRaises(ValueError):
                study.window([*rows, message("bad", offset=offset)], DAY, end)
        with self.assertRaises(ValueError):
            study.window(rows, DAY, end, start=end.isoformat())

    def test_dry_run_cannot_overwrite_or_expose_examples(self):
        with (
            tempfile.TemporaryDirectory() as td,
            redirect_stdout(io.StringIO()) as logs,
        ):
            root = Path(td)
            with (
                patch.multiple(
                    study,
                    DIR=root,
                    LOCK=root / "freeze.json",
                    DATA=root / "window.json",
                    RESULT=root / "results.json",
                ),
                patch.object(study, "signature", return_value={"key": 1}) as signature,
                patch.object(study, "history", return_value=["old"]),
                patch.object(study, "predict_all", side_effect=decisions) as predict,
            ):
                study.prepare(None, DAY)
                self.assertIsNone(study.read(study.DATA)["start"])
                study.prepare(None, DAY)
                rows = [message("synthetic secret"), message("인증번호 111222", "auth")]
                study.check(DAY, rows, batch=True)
                with self.assertRaises(ValueError):
                    study.check(DAY, rows, batch=True)
                self.assertNotIn("111222", study.DATA.read_text())
                self.assertEqual(len(study.check(DAY)), 2)
                with self.assertRaises(ValueError):
                    study.finalize(None, DAY)
                end = DAY + timedelta(days=14)
                signature.return_value = {"key": 2}
                with self.assertRaises(ValueError):
                    study.finalize(None, end)
                predict.assert_not_called()
                signature.return_value = {"key": 1}
                study.finalize(None, end)
                markdown = study.RESULT.with_suffix(".md").read_text()
                self.assertIn("personal_lora_2718", markdown)
                self.assertNotIn("synthetic secret", markdown)
                self.assertIn("—", markdown)
                self.assertEqual(
                    study.read(study.RESULT)["missing"], ["payment", "delivery"]
                )
                self.assertNotIn(
                    "synthetic secret", logs.getvalue() + study.RESULT.read_text()
                )
                with self.assertRaises(ValueError):
                    study.finalize(None, end)
                with self.assertRaises(ValueError):
                    study.check(end, rows)

    def test_public_replay(self):
        r = json.loads((ROOT / "reports/followup_public.json").read_text())
        old = json.loads((ROOT / "reports/retain.json").read_text())["runs"]
        self.assertFalse(r["personal_lora_vs"])
        self.assertEqual(r["counts"]["normal"], 68)
        self.assertEqual(r["counts"]["spam"], 807)
        self.assertEqual(len(r["metrics"]), 7)
        for seed in SEEDS:
            for name, method in [("base", "base"), ("public_lora", "lora_retain")]:
                prior = next(
                    x
                    for x in old
                    if x["seed"] == seed
                    and x["name"] == "teacher"
                    and x["method"] == method
                )
                current = r["metrics"][f"{name}_{seed}"]
                for key, metric in [
                    ("spam", "external_tp"),
                    ("auth", "auth_fp"),
                    ("normal", "alert_fp"),
                ]:
                    self.assertEqual(current[key]["spam"], prior[metric])
