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
