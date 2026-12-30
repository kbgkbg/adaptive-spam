import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from base.data import Sample
from base.normal import category, confirmed, evaluate, partition, select, template, web_diagnostic


class ExternalTests(unittest.TestCase):
    def test_types_and_exclusions(self):
        cases = [('인증번호 123456', 'auth'), ('일시불 1,000원 승인', 'payment'),
                 ('출금 100원', 'bank'), ('택배 배송 완료', 'delivery'),
                 ('예약 확정', 'booking'), ('(광고) 예약 확정 할인', None)]
        for text, expected in cases:
            self.assertEqual(category(text), expected)

    def test_conflict_and_duplicate(self):
        rows = [('인증번호 123456', '정상'), ('인증번호 000000', '정상'),
                ('택배 배송 완료', '정상'), ('택배 배송 완료', '스미싱')]
        samples, stats = select(rows)
        self.assertEqual(len(samples), 1)
        self.assertEqual(stats['conflict'], 1)
        self.assertEqual(stats['repeated'], 1)

    def test_separation(self):
        rows = [('delivery', s) for s in ['오늘 배송 완료', '택배 발송 완료', '배달 출발', '배송 예정입니다']]
        dev, reserved = partition(rows, [Sample('old', '오늘 배송 완료', 0)])
        self.assertNotIn(template(rows[0][1]), [template(t) for _, t in dev])
        self.assertEqual((len(dev), reserved['delivery']), (2, 1))
        self.assertEqual(partition(rows, [Sample('old', '오늘 배송 완료', 0)]), (dev, reserved))

    def test_confirmed_requires_explicit_label(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'input.json'
            row = dict(body='본인 확인 문자', label='normal', category='auth')
            path.write_text(json.dumps(dict(messages=[row])))
            with self.assertRaises(ValueError):
                confirmed(path)
            row['confirmed'] = True
            path.write_text(json.dumps(dict(messages=[row])))
            self.assertEqual(confirmed(path), [('auth', row['body'])])

    @patch('base.normal.classify')
    def test_aggregates_only(self, classify):
        classify.side_effect = lambda m, cut, s: {'action': 'spam' if '[Web발신]' in s else 'review'}
        data = [('auth', '[국제발신] 인증번호 000000'), ('bank', '[Web발신] 입금 100원')]
        models = {'example': (None, 0.)}
        output = evaluate(data, models)
        self.assertEqual(output['all']['example']['spam_rate'], 0.5)
        self.assertEqual(output['international_auth']['example']['review'], 1)
        self.assertNotIn('인증번호', str(output))
        self.assertEqual(web_diagnostic(data, [], models)['example']['spam_to_review'], 1)
