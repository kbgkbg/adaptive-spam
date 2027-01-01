"""Evaluate the local, source-attributed Korean sample sheet, without fitting."""

import csv
import re
from collections import Counter

import torch

from base.augment import augment
from base.data import Sample, clusters
from base.model import compact, normalize
from base.notifications import replay

from .common import ROOT, SEEDS, dump
from .contrast import ARMS
from .factors import load
from .lora import split_public
from .otp_eval import KOREAN
from .plm import Matrix, restore, tokenizer, verify

FILE = ROOT / "data/kotp/samples.csv"
OUT = ROOT / "reports/ko_auth.json"
NEW = ("guide", "posted", "template")
OLD = ("feedback", "reference")


def read(path):
    samples = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            text = row["masked_body"]
            if (
                re.search(r"\d", text)
                or "#" not in text
                or not re.search("[가-힣]", text)
                or row["group"] not in NEW + OLD
                or not row["url"].startswith("https://")
            ):
                raise ValueError("Expected masked, attributed Korean OTP examples")
            samples.append(Sample(row["group"], normalize(text)[0], 0))
    return samples


def screen(samples, history):
    groups = clusters(history + samples)
    seen = set(groups[: len(history)])
    keys = {compact(r.text) for r in history}
    kept = []
    for g, row in zip(groups[len(history) :], samples, strict=True):
        key = compact(row.text)
        if key and g not in seen and key not in keys:
            kept.append(row)
        seen.add(g)
        keys.add(key)
    return kept


def select(samples):
    fb, _, val, cal, dev, ext, test, train, alerts = split_public()
    history = train + augment(train) + replay(alerts) + val + test
    history.extend(
        Sample("previous", normalize(t)[0], 0) for _, t in cal + dev + fb + ext
    )
    history.extend(Sample("fixture", normalize(t)[0], 0) for t in KOREAN)
    new = screen([s for s in samples if s.source in NEW], history)
    old = [s for s in samples if s.source in OLD]
    for key, source in zip(OLD, (fb, ext), strict=True):
        previous = {normalize(t)[0] for k, t in source if k == "auth"}
        if not all(s.text in previous for s in old if s.source == key):
            raise ValueError("Invalid prior cohort")
    return new + old


def run():
    torch.set_num_threads(3)
    verify()
    samples = read(FILE)
    rows = select(samples)
    matrix = Matrix([r.text for r in rows], tokenizer())
    print(
        "Korean samples",
        Counter(s.source for s in samples),
        Counter(s.source for s in rows),
        flush=True,
    )
    report = {
        "input": Counter(r.source for r in samples),
        "evaluated": Counter(r.source for r in rows),
        "models": {},
    }
    for arm in ("base", "rate10", *ARMS):
        report["models"][arm] = {}
        for seed in SEEDS:
            model, cut = restore(seed, "cuda") if arm == "base" else load(arm, seed)
            flags = (matrix.score(model) > cut).tolist()
            report["models"][arm][str(seed)] = {
                group: sum(
                    hit and s.source == group
                    for hit, s in zip(flags, rows, strict=True)
                )
                for group in NEW + OLD
            }
    dump(OUT, report)


if __name__ == "__main__":
    run()
