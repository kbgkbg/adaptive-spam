"""Recheck public test predictions and time warm single-message inference on CPU."""
import json
from random import Random
from statistics import median
from time import perf_counter_ns

import torch

from .data import SEED, split
from .fetch import ROOT
from .predict import load_model, classify
from .train import metrics


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    parts, _ = split()
    rows = parts['test']
    models = {k: load_model(k) for k in ('v1', 'v2')}
    for model, cut in models.values():
        for row in parts['validation'][:100]:
            classify(model, cut, row.text)
    times = {k: [] for k in models}
    scores = {k: [] for k in models}
    rng = Random(SEED)
    order = list(models)
    for row in rows:
        rng.shuffle(order)
        for k in order:
            model, cut = models[k]
            start = perf_counter_ns()
            result = classify(model, cut, row.text)
            times[k].append((perf_counter_ns() - start) / 1e6)
            scores[k].append(result['logit'])
    for k, (_, cut) in models.items():
        filename = 'metrics.json' if k == 'v1' else 'metrics_v2.json'
        expected = json.loads((ROOT / 'artifacts' / filename).read_text())['test']
        observed = metrics(rows, scores[k], cut)
        if any(observed[m] != expected[m] for m in ('tp', 'fp', 'normal', 'positive')):
            raise RuntimeError(f'{k}: CPU/GPU test counts disagree')
        ms = sorted(times[k])
        print(k, observed, 'median_ms', round(median(ms), 4),
              'p95_ms', round(ms[int(len(ms)*0.95)], 4))


if __name__ == '__main__':
    main()
