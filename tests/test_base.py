import json
import unittest

import torch

from base.augment import augment
from base.data import Sample, clusters, split
from base.fetch import ROOT, RAW, SOURCES, verify
from base.model import compact, normalize
from base.predict import classify, load_model
from base.train import threshold


class ModelTests(unittest.TestCase):
    def test_origin(self):
        for tag in ['[국제발신]', '［국제발신］', '【국 제 발 신】', '[국\u200b제발신]']:
            self.assertEqual(normalize(tag + ' Hello ００００００'), ('hello #', True))
            self.assertEqual(classify(None, 0, tag)['action'], 'allow')

    def test_international_second_pass_does_not_block(self):
        def model(tokens, offsets):
            return torch.tensor([-2., 4.][:len(offsets)])
        self.assertEqual(classify(model, 1, '테스트')['action'], 'allow')
        self.assertEqual(classify(model, 1, '[국제발신] 테스트')['action'], 'review')

    def test_threshold(self):
        val = [Sample('a', 'a', 0), Sample('otp.csv', 'b', 0), Sample('a', 'c', 1)]
        self.assertEqual(threshold(val, [1., 2., 3.]), 2.)

    def test_duplicate_grouping(self):
        rows = [Sample('x', t, 1) for t in ('로그인 계정 확인 문자', '로그인계정확인문자')]
        self.assertEqual(len(set(clusters(rows))), 1)

    def test_invalid_source(self):
        with self.assertRaises(ValueError):
            verify('otp.csv', b'wrong data')


@unittest.skipUnless(all((RAW / name).exists() for name in SOURCES), 'run base.fetch first')
class PublicDataTests(unittest.TestCase):
    def test_splits(self):
        parts, cleaning = split()
        self.assertEqual(cleaning['undocumented_label'], 2700)
        seen = set()
        for rows in parts.values():
            keys = {compact(r.text) for r in rows}
            self.assertEqual(len(keys), len(rows))
            self.assertTrue(keys.isdisjoint(seen))
            self.assertTrue(all(r.source in SOURCES for r in rows))
            seen.update(keys)
        extra = augment(parts['train'])
        heldout = {compact(r.text) for p in ['validation', 'test'] for r in parts[p]}
        self.assertTrue(heldout.isdisjoint(compact(r.text) for r in extra))


@unittest.skipUnless((ROOT / 'artifacts/base.pt').exists(), 'run base.train first')
class CheckpointTests(unittest.TestCase):
    def test_inference(self):
        model, cut = load_model()
        report = json.loads((ROOT / 'artifacts/metrics.json').read_text())
        self.assertEqual(cut, report['threshold_logit'])
        self.assertEqual(sum(p.numel() for p in model.parameters()), report['parameters'])
        a = classify(model, cut, 'Hello world')
        b = classify(model, cut, '[국제발신] Hello world')
        self.assertEqual(a['logit'], b['logit'])
        self.assertIsNotNone(b['extra_logit'])


if __name__ == '__main__':
    unittest.main()
