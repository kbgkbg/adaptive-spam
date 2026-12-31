import os
import tempfile
import unittest
from datetime import date
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from lab import prospective as study
from lab.collect import KINDS, Form, describe, entry, status


class CollectTests(unittest.TestCase):
    def test_confirmed_masked_entry(self):
        for k, category in KINDS.items():
            row = entry("2027-01-02", k, "[국제발신] 가상 문자 123456", True)
            self.assertEqual(row["category"], category)
            self.assertEqual(row["body"], "[국제발신] 가상 문자 #")
            self.assertEqual(row["label"], "spam" if category == "spam" else "normal")
        for k, flag in [("", True), ("스팸", False)]:
            with self.assertRaises(ValueError):
                entry("2027-01-02", k, "가상 문자", flag)

    @unittest.skipUnless(
        os.getenv("DISPLAY") and find_spec("tkinter"), "Tk display required"
    )
    def test_form_isolated(self):
        import tkinter as tk

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            with (
                patch.multiple(
                    study,
                    DIR=d,
                    LOCK=d / "freeze.json",
                    DATA=d / "window.json",
                    RESULT=d / "results.json",
                ),
                patch.object(study, "history"),
                patch.object(study, "signature", return_value={}),
            ):
                study.prepare(None, date.today())
                try:
                    app = tk.Tk()
                except tk.TclError as exc:
                    if "display" in str(exc):
                        self.skipTest("Display not accessible in this environment")
                    raise
                app.withdraw()
                self.addCleanup(app.destroy)
                form = Form(app)
                app.update_idletasks()
                self.assertIsNone(status(date.today())["start"])
                form.kind.set("정상 인증")
                form.body.insert("1.0", "[국제발신] 인증번호 123456")
                form.button.invoke()
                self.assertEqual(status(date.today())["categories"], {})
                form.confirmed.set(True)
                form.button.invoke()
                now = status(date.today())
                self.assertEqual(now["categories"], {"auth": 1})
                self.assertEqual(form.summary.cget("text"), describe(now))
                self.assertNotIn("123456", study.DATA.read_text())
                self.assertFalse(form.confirmed.get())
                self.assertFalse(form.body.get("1.0", "end-1c"))
                self.assertFalse(form.kind.get())
