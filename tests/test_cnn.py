import json
import unittest
from unittest.mock import patch

import torch

from base.cnn import CharacterCNN, UNK, vocabulary
from base.compare import compare
from base.data import Sample
from base.fetch import ROOT
from base.predict import classify, load_model


class CNNTests(unittest.TestCase):
    def test_training_alphabet_and_unseen(self):
        alphabet = vocabulary([Sample('train', '가가나', 0)])
        self.assertEqual(alphabet, '가')
        self.assertEqual(CharacterCNN(alphabet).encode('나')[1].item(), UNK)

    def test_padding_does_not_affect_features(self):
        model = CharacterCNN('가나다').eval()
        short = model.encode('가')
        long = model.encode('다나' * 256)
        with torch.inference_mode():
            solo = model.features(*model.pack([short]))
            batch = model.features(*model.pack([short, long]))
        self.assertEqual(batch.shape, (2, 128))
        torch.testing.assert_close(solo[0], batch[0], rtol=1e-4, atol=1e-5)

    def test_comparison_counts_review_separately(self):
        with patch('base.compare.load_model', return_value=(None, 0)), \
                patch('base.compare.classify') as mocked:
            mocked.side_effect = [dict(international=True, action=a)
                                  for a in ('review', 'spam', 'spam', 'spam')]
            report = compare([{'body': 'a'}, {'body': 'b'}])
        self.assertEqual(report['recall'], {'v1': 0.5, 'v2': 1.0})
        self.assertEqual(report['transitions']['review -> spam'], 1)
        self.assertEqual(report['international']['v2']['spam'], 2)

    @unittest.skipUnless((ROOT / 'artifacts/cnn.pt').exists(), 'train V2 first')
    def test_saved_model(self):
        model, cut = load_model('v2')
        report = json.loads((ROOT / 'artifacts/metrics_v2.json').read_text())
        self.assertFalse(model.training)
        self.assertEqual(report['threshold_logit'], cut)
        self.assertEqual(report['parameters'], sum(p.numel() for p in model.parameters()))
        self.assertEqual(len(model.alphabet), report['alphabet_size'])
        self.assertEqual(classify(model, cut, '[국제발신]')['action'], 'allow')
        a, b = [classify(model, cut, prefix+'example 0000') for prefix in ('', '[국제발신] ')]
        self.assertEqual(a['action'] == 'spam', b['action'] == 'spam')
        self.assertIsNotNone(b['extra_logit'])


if __name__ == '__main__':
    unittest.main()
