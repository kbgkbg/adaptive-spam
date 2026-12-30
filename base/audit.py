"""Inspect already selected cutoffs using validation data only."""
import json

import torch

from .data import split
from .fetch import ROOT
from .model import encode
from .predict import load_model
from .train import predict, threshold


def components(rows, scores):
    negatives = sorted((v for r, v in zip(rows, scores) if not r.label), reverse=True)
    otps = [v for r, v in zip(rows, scores) if r.source == 'otp.csv' and not r.label]
    bound = negatives[len(negatives)//200]
    cut = threshold(rows, scores)
    return dict(normals=len(negatives), otp_count=len(otps), fpr_bound=bound,
                otp_bound=max(otps), floor=0.0, chosen=cut,
                false_positives=sum(v > cut for v in negatives),
                errors_without_otp_constraint=sum(v > max(bound, 0.0) for v in negatives))


if __name__ == '__main__':
    rows = split()[0]['validation']
    for version, name in [('v1', 'metrics.json'), ('v2', 'metrics_v2.json')]:
        model, cut = load_model(version)
        tokenize = encode if version == 'v1' else model.encode
        scores = predict(model.cuda(), [tokenize(row.text) for row in rows])
        result = components(rows, scores)
        print(version, result)
        saved = json.loads((ROOT / 'artifacts' / name).read_text())
        assert abs(result['chosen'] - cut) < 1e-4
        assert result['false_positives'] == saved['validation']['fp']
