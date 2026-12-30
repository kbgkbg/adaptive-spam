import unittest

from base.audit import components
from base.data import Sample


class ThresholdTests(unittest.TestCase):
    def test_selected_bound_is_not_identifiable_from_count_alone(self):
        rows = [Sample('otp.csv', 'a', 0)] + [Sample('sms.zip', 'b', 0)] * 399
        otp = components(rows, [1., 2.] + [-1.] * 398)
        floor = components(rows, [-2., 2.] + [-1.] * 398)
        self.assertEqual(otp['false_positives'], floor['false_positives'])
        self.assertEqual(otp['chosen'], 1.)
        self.assertEqual(floor['chosen'], 0.)

    def test_strict_boundary(self):
        rows = [Sample('otp.csv', 'a', 0)] + [Sample('sms.zip', 'b', 0)] * 199
        report = components(rows, [-1., 3., 2., 2.] + [-2.] * 196)
        self.assertEqual(report['chosen'], 2.)
        self.assertEqual(report['false_positives'], 1)
