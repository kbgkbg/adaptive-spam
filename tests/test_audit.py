import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from base.data import Sample
from lab import audit_data
from lab.audit import compare, variants
from lab.common import ROOT


class SourceTest(unittest.TestCase):
    def test_hash_failure_and_offline_read(self):
        with TemporaryDirectory() as folder:
            d = Path(folder)
            src = d / "source.csv"
            src.write_bytes(b"expected")
            manifest = d / "manifest.json"
            manifest.write_text(
                json.dumps({"sha256": {src.name: sha256(src.read_bytes()).hexdigest()}})
            )
            with (
                patch.object(audit_data, "CACHE", d),
                patch.object(audit_data, "MANIFEST", manifest),
                patch("lab.audit_data.requests.get") as download,
            ):
                self.assertEqual(audit_data.verify_inputs(), [])
                src.write_bytes(b"modified")
                with self.assertRaises(ValueError):
                    audit_data.verify_inputs()
                download.assert_not_called()

    def test_drop_older_templates_and_disagreements(self):
        old = [Sample("train", "택배 안내 #", 0)]
        rows = [
            ("a", 1, "택배안내 11"),
            ("b", 1, "서로 다른 라벨"),
            ("c", 0, "서로다른라벨"),
            ("a", 1, "푸른 바다"),
            ("b", 1, "푸른바다"),
            ("a", 0, "인증 코드"),
            ("a", 0, "반가워요"),
        ]
        clean, report = audit_data.filter_rows(rows, old, cap=1)
        self.assertEqual(report["conflict_keys"], 1)
        self.assertEqual(len(clean), 2)
        self.assertEqual([r.text for r in clean if r.label], ["푸른 바다"])

    def test_paired_counts_and_views(self):
        v = variants("기념일 안내 <url> #")
        for mode in ["nfd", "invisible", "dot_strip", "emoji_strip"]:
            self.assertEqual(v[mode], v["clean"])
        self.assertIn("<url>", v["space"])
        self.assertEqual(variants("가·나 다")["clean_strip"], "가나 다")
        a = torch.tensor([True, False, True, False])
        b = torch.tensor([False, True, True, False])
        counts = compare(torch.tensor([True, True, False, False]), a, b)
        self.assertEqual(counts["positive"], {"n": 2, "flag": 1, "lost": 1, "added": 1})
        self.assertEqual(counts["negative"]["added"], 0)
        with self.assertRaises(ValueError):
            compare(a, a, b[:2])

    def test_report_is_paired(self):
        report = json.loads((ROOT / "reports/audit.json").read_text())
        for model in report["models"].values():
            for source in model.values():
                for view in source.values():
                    for k, r in view.items():
                        original = source["clean"][k]
                        self.assertEqual(original["n"], r["n"])
                        self.assertEqual(
                            original["flag"] - r["lost"] + r["added"], r["flag"]
                        )
