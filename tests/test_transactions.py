import json
import unittest

from base.normal import DIR
from lab.common import ROOT
from lab.transactions import FILES, candidate_pool, masked


class TransactionsTests(unittest.TestCase):
    def test_mask_code(self):
        left = masked("code", "인증코드 : qaw855")
        right = masked("code", "인증코드 : 882haz")
        self.assertEqual(left, right)
        self.assertEqual(left.text, "인증코드 : #")

    @unittest.skipUnless(
        all((DIR / file).exists() for file in FILES) and (DIR / "kor.csv").exists(),
        "additional public sources required",
    )
    def test_public_candidate_counts(self):
        from collections import Counter

        counts = Counter(kind for kind, _ in candidate_pool())
        report = json.loads((ROOT / "reports/transactions.json").read_text())
        self.assertEqual(counts, report["candidates"])

    def test_scored_groups(self):
        report = json.loads((ROOT / "reports/transactions.json").read_text())
        self.assertEqual(sum(report["screened"].values()), 51)
        for result in report["false_positives"].values():
            self.assertEqual(result.keys(), report["screened"].keys())
            for kind, n in result.items():
                self.assertTrue(
                    0 <= n <= report["screened"][kind] <= report["candidates"][kind]
                )
