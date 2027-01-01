import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from base.data import Sample
from lab.common import SEEDS
from lab.contrast import ARMS, TRAINING, pools, supervised_contrast
from lab.contrast_eval import OUT
from lab.ko_auth import OUT as KO
from lab.ko_auth import read, screen
from lab.otp_eval import OUT as OTP
from lab.otp_eval import gates


class ContrastTests(unittest.TestCase):
    def test_loss_excludes_self_and_differentiates_labels(self):
        y = torch.tensor([0, 0, 1, 1])
        same = torch.ones(4, 3)
        self.assertAlmostEqual(
            float(supervised_contrast(same, y)), math.log(3), places=5
        )
        x = torch.tensor(
            [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]], requires_grad=True
        )
        loss = supervised_contrast(x, y, 0.5)
        self.assertLess(loss, supervised_contrast(x, y[[0, 2, 1, 3]], 0.5))
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum(), 0)
        with self.assertRaises(ValueError):
            supervised_contrast(x, y, 0.0)

    def test_pools_drop_duplicates_and_conflicts(self):
        samples = [
            Sample("notification", "인증 번호 #", 0),
            Sample("sms.zip", "인증번호 #", 1),
            Sample("otp.csv", "로그인 코드", 0),
            Sample("otp.csv", "로그인코드", 0),
            Sample("sms.zip", "다른 문구", 1),
        ]
        self.assertEqual(pools(samples), [["로그인 코드"], []])

    def test_masking_and_deduplication(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "input.csv"
            p.write_text(
                "group,source,url,masked_body\nguide,example,https://example.org,인증번호 1234\n"
            )
            with self.assertRaises(ValueError):
                read(p)
        known = Sample("old", "인증번호 #", 0)
        item = Sample("posted", "가입 확인 코드 #", 0)
        self.assertEqual(
            screen([Sample("guide", "인증 번호 #", 0), item, item], [known]), [item]
        )

    def test_controls_and_results(self):
        train = json.loads(TRAINING.read_text())
        self.assertCountEqual(
            [(r["arm"], r["seed"]) for r in train["runs"]],
            [(a, s) for a in ARMS for s in SEEDS],
        )
        self.assertTrue(
            all(r["aux_steps"] == 132 and r["changed"] == 4345 for r in train["runs"])
        )
        old = json.loads(OTP.read_text())
        res = json.loads(OUT.read_text())
        self.assertEqual(res["denominators"], old["denominators"])
        for arm in ("base", "rate10"):
            self.assertEqual(res["models"][arm], old["models"][arm])
        for arm in ARMS:
            self.assertEqual(gates(res["models"], arm), res["checks"][arm])
        ko = json.loads(KO.read_text())
        self.assertEqual(set(ko["models"]), set(res["models"]))
        self.assertEqual(sum(ko["evaluated"].values()), 33)
        for ss in ko["models"].values():
            self.assertEqual(set(ss), set(map(str, SEEDS)))
            for r in ss.values():
                for k, n in ko["evaluated"].items():
                    self.assertTrue(0 <= r[k] <= n)
