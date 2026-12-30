"""Paired evaluation on a user-confirmed spam-only JSON. No training or text output."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from .predict import classify, load_model


@torch.inference_mode()
def compare(rows):
    if not rows or not all(isinstance(row, dict) and isinstance(row.get('body'), str)
                           and row['body'].strip() for row in rows):
        raise ValueError('Expected a nonempty array of messages with body strings')
    v1, v2 = load_model('v1'), load_model('v2')
    pairs = Counter()
    totals = {'v1': Counter(), 'v2': Counter()}
    international = {'v1': Counter(), 'v2': Counter()}
    for row in rows:
        a = classify(*v1, row['body'])
        b = classify(*v2, row['body'])
        pairs[f"{a['action']} -> {b['action']}"] += 1
        for key, decision in [('v1', a), ('v2', b)]:
            totals[key][decision['action']] += 1
            if decision['international']:
                international[key][decision['action']] += 1
    return dict(count=len(rows), actions=totals, international=international,
                recall={k: v['spam']/len(rows) for k, v in totals.items()},
                transitions=pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('missed_spam', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    messages = json.loads(args.missed_spam.read_text(encoding='utf-8-sig'))['messages']
    print(json.dumps(compare(messages), indent=2))
