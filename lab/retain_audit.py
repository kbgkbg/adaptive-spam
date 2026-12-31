"""Replay local Q12 decisions on CPU and measure public examples with private adapters."""

import argparse
import json
import os
from pathlib import Path

import torch

from base.data import split
from base.model import compact

from .common import SEEDS, dump
from .missed import LOCAL, cohort
from .plm import Matrix, tokenizer, verify
from .plm_eval import time_cpu
from .retain import PRIVATE, inference


def audit(path):
    verify()
    torch.set_num_threads(1)
    plan, train, held, _ = cohort(path)
    if plan != json.loads((LOCAL / "split.json").read_text()):
        raise ValueError("Split changed")
    tok = tokenizer()
    saved = json.loads((PRIVATE / "packed.json").read_text())["runs"]
    cases = [r.text for r in split()[0]["test"]]
    matrix = Matrix(
        train + [t for t, _ in held] + [compact(t) for t, _ in held], tok, "cpu"
    )
    flags = torch.tensor([f for _, f in held])
    times = {}
    for row in saved:
        model, cut = inference(row["name"], row["seed"], row["method"])
        pred = matrix.score(model) > cut
        seen, val, second = pred.split([len(train), len(held), len(held)])
        if (int(seen.sum()), int(val.sum()), int((flags & ~val & second).sum())) != (
            row["train_tp"],
            row["tp"],
            row["review"],
        ):
            raise ValueError("Private CPU decisions differ")
        if row["seed"] == SEEDS[0]:
            times[row["method"]] = time_cpu(model, cases, tok)
    dump(PRIVATE / "audit.json", {"replayed": len(saved), "p50_p95_ms": times})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmed-spam", required=True, type=Path)
    os.umask(0o077)
    audit(parser.parse_args().confirmed_spam)
