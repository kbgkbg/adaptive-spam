import unittest
from base.notifications import replay, subdivide
from base.v21 import calibrate


class NotificationTests(unittest.TestCase):
    def test_no_group_crossing(self):
        groups = [[('delivery', str(i)), ('delivery', f'copy{i}')] for i in range(12)]
        train, val = subdivide(groups)
        self.assertEqual((len(train), len(val)), (16, 8))
        for group in groups:
            self.assertEqual(group[0] in train, group[1] in train)
        self.assertEqual((train, val), subdivide(groups))

    def test_exposure(self):
        rows = replay([('delivery', '문자 9999'), ('auth', '코드 000000')])
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(row.label == 0 and '#' in row.text for row in rows))

    def test_calibration(self):
        cases = [('auth', 'a')] + [('delivery', 'b')] * 19
        self.assertEqual(calibrate(0, cases, [2, 4] + [-1]*18), 2)
        self.assertEqual(calibrate(0, cases, [-1, 4, 3] + [-1]*17), 3)
        self.assertEqual(calibrate(1, cases, [-1]*20), 1)
        with self.assertRaises(ValueError):
            calibrate(0, cases[1:], [1]*19)

    def test_auth_is_subset_and_ties_pass(self):
        from base.eval_v21 import evaluate
        cases = [('auth', '[국제발신] 코드 0000'), ('payment', '승인')]
        result = evaluate(cases, [1., 2.], 1.)
        self.assertEqual(result['all'], {'n': 2, 'spam': 1})
        self.assertEqual(result['international_auth']['spam'], 0)
        self.assertEqual(result['payment']['spam'], 1)

    def test_frozen_report(self):
        import json
        from base.fetch import ROOT
        report = json.loads((ROOT / 'metrics_v21.json').read_text())
        self.assertEqual(sum(report['train_counts'].values()), 170)
        self.assertEqual(sum(report['calibration_counts'].values()), 70)
        self.assertEqual(report['test']['v2']['original']['public'],
                         json.loads((ROOT / 'metrics_v2.json').read_text())['test'])
        for version, policies in report['validation'].items():
            new = policies['calibrated']
            self.assertGreaterEqual(new['cut'], policies['original']['cut'])
            self.assertEqual(new['auth_fp'], 0)
            self.assertLessEqual(new['notification_fp'], 3)
            for result in report['test'][version].values():
                counts = result['heldout']
                self.assertEqual(counts['all']['n'], 118)
                for key in ['n', 'spam']:
                    self.assertEqual(counts['all'][key], sum(counts[k][key] for k in
                                     ('auth', 'booking', 'delivery', 'payment', 'bank')))
