import json
import unittest

from base.fetch import ROOT


class ReportTests(unittest.TestCase):
    def test_comparable_public_runs(self):
        reports = [json.loads((ROOT / file).read_text()) for file in
                   ('metrics.json', 'metrics_v2.json', 'metrics_tfidf.json')]
        for report in reports:
            for field in ('seed', 'sizes', 'counts', 'cleaning', 'train_augmentation'):
                self.assertEqual(report[field], reports[0][field])
            for field in ('normal', 'positive', 'tp', 'fp'):
                self.assertEqual(report['test'][field],
                                 sum(r[field] for r in report['test_by_source'].values()))
            self.assertLessEqual(report['validation']['fpr'], 0.005)
