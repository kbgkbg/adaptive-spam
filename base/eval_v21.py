"""Frozen four-way comparison. Never fit, tune or save model weights here."""
import csv
import io
import json

import torch

from .augment import augment
from .data import Sample, clusters
from .model import normalize, compact
from .normal import read, template
from .notifications import prepare
from .predict import load_model
from .train import OUTPUT, metrics
from .v21 import score


def challenge(previous):
    """One smishing example per detected external cluster, excluding prior corpora."""
    reader = csv.reader(io.StringIO(read('kor.csv', False), newline=''))
    next(reader)
    unique = {}
    excluded = {compact(row.text) for row in previous}
    for body, label, *_ in reader:
        key = template(body)
        if label == '정상':
            excluded.add(key)
        elif label == '스미싱' and key:
            unique.setdefault(key, body)
    texts = [t for k, t in unique.items() if k not in excluded]
    samples = [Sample('external_positive', normalize(t)[0], 1) for t in texts]
    ids = clusters(previous + samples)
    seen = set(ids[:len(previous)])
    result = []
    for g, text in zip(ids[len(previous):], texts):
        if g not in seen:
            result.append(('smishing', text))
            seen.add(g)
    return result


def evaluate(examples, logits, cut):
    groups = {}
    for (kind, body), value in zip(examples, logits, strict=True):
        keys = ['all', kind]
        if kind == 'auth' and normalize(body)[1]:
            keys.append('international_auth')
        for k in keys:
            group = groups.setdefault(k, {'n': 0, 'spam': 0})
            group['n'] += 1
            group['spam'] += int(value > cut)
    return groups


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    report = json.loads((OUTPUT / 'validation_v21.json').read_text())
    parts, train, calibration, holdout, cards = prepare()
    previous = sum(parts.values(), []) + augment(parts['train'])
    previous.extend(Sample('external', normalize(t)[0], 0)
                    for _, t in train + calibration + holdout + cards)
    external = challenge(previous)
    tests = dict(heldout=holdout, fixtures=cards, external_smishing=external)
    report['test'] = {}
    for name in ('v2', 'v2.1'):
        model, saved_cut = load_model(name)
        settings = report['validation'][name]
        expected = 'original' if name == 'v2' else 'calibrated'
        if saved_cut != settings[expected]['cut']:
            raise ValueError('Checkpoint and calibration record disagree')
        public = [score(model, r.text) for r in parts['test']]
        logits = {key: [score(model, body) for _, body in examples]
                  for key, examples in tests.items()}
        report['test'][name] = {}
        for policy, data in settings.items():
            cut = data['cut']
            entry = dict(public=metrics(parts['test'], public, cut))
            for key, examples in tests.items():
                entry[key] = evaluate(examples, logits[key], cut)
            report['test'][name][policy] = entry
            print(name, policy, entry, flush=True)
    (OUTPUT / 'metrics_v21.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
