"""Offline CPU checks of saved personal adapters. Output aggregates locally only."""

import argparse
import json
import os
from pathlib import Path

import torch

from .common import SEEDS, dump
from .missed import LOCAL, cohort
from .plm import Matrix, restore, tokenizer, verify
from .plm_adapt import ADAPTED, load_local


def paired(before, after):
    return {
        "tp": int(after.sum()),
        "new": int((after & ~before).sum()),
        "lost": int((before & ~after).sum()),
    }


def audit(path):
    verify()
    plan, train, held, _ = cohort(path)
    if plan != json.loads((LOCAL / "split.json").read_text()):
        raise ValueError("Partition changed")
    rows = json.loads((ADAPTED / "aggregate.json").read_text())
    matrix = Matrix(train + [s for s, _ in held], tokenizer(), "cpu")
    results = []
    for seed in SEEDS:
        base, old = restore(seed)
        adapter, new = load_local(seed)
        z, y = matrix.score(base), matrix.score(adapter)
        initial = z[len(train) :] > old
        for name, scores, cut in (("base", z, old), ("personal_lora", y, new)):
            saved = next(r for r in rows if r["seed"] == seed and r["name"] == name)
            metrics = paired(initial, scores[len(train) :] > cut)
            metrics["train_tp"] = int((scores[: len(train)] > cut).sum())
            if saved["cut"] != cut or any(saved[k] != v for k, v in metrics.items()):
                raise ValueError("CPU and saved metrics differ")
        results.append(
            {
                "seed": seed,
                "baseline": int(initial.sum()),
                "base_at_adapter_cut": paired(initial, z[len(train) :] > new),
                "adapter_at_base_cut": paired(initial, y[len(train) :] > old),
                "adapter": paired(initial, y[len(train) :] > new),
            }
        )
    dump(ADAPTED / "audit.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmed-spam", type=Path, required=True)
    os.umask(0o077)
    torch.set_num_threads(2)
    audit(parser.parse_args().confirmed_spam)
