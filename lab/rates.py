"""Nested subsets of the exact augmentation rows from the D experiment."""

from collections import defaultdict
from random import Random

import torch

from base.model import compact

from .common import ROOT, SEEDS, data, dump
from .factors import RUNS, distort, fit_arm
from .plm import Matrix, tokenizer, verify

RATES = (5, 10, 15, 20)
TRAINING = ROOT / "reports/rate_training.json"


def subsets(rows):
    noisy = distort(rows)
    strata = defaultdict(list)
    for i, (r, text) in enumerate(zip(rows, noisy, strict=True)):
        if text != r.text:
            strata[r.label, r.source].append(i)
    rng = Random(726)
    for ids in strata.values():
        rng.shuffle(ids)
    for pct in (*RATES, 30):
        selected = {
            i for ids in strata.values() for i in ids[: round(len(ids) * pct / 30)]
        }
        yield pct, [noisy[i] if i in selected else r.text for i, r in enumerate(rows)]


def train():
    verify()
    torch.set_num_threads(3)
    RUNS.mkdir(exist_ok=True)
    rows, val, cal = data()
    tok = tokenizer()
    guard = Matrix([r.text for r in val] + [t for _, t in cal], tok)
    y = torch.tensor([r.label for r in rows], dtype=torch.float32, device="cuda")
    fold = Matrix([compact(r.text) for r in rows], tok)
    info = {"n": len(rows), "runs": []}
    print(torch.cuda.get_device_name(), len(rows), flush=True)
    for pct, texts in subsets(rows):
        counts = [
            sum(
                r.label == label and r.text != t
                for r, t in zip(rows, texts, strict=True)
            )
            for label in (0, 1)
        ]
        if pct == 30:
            if sum(counts) != 13038:
                raise ValueError("D cohort changed")
            break
        full = Matrix(texts, tok)
        for seed in SEEDS:
            arm = f"rate{pct}"
            print(arm, seed, counts, flush=True)
            row = fit_arm(arm, seed, sum(counts), full, fold, y, val, cal, guard)
            info["runs"].append(row | {"rate": pct, "changed_by_label": counts})
            dump(RUNS / "rates_progress.json", info)
    dump(TRAINING, info)


if __name__ == "__main__":
    train()
