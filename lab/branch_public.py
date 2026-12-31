"""Reproduce the public-only FP32 or Q12 LoRA controls and keep them for runtime tests."""

import argparse
import json

import torch

from base.model import normalize

from .common import SEEDS, measure
from .lora import split_public
from .missed import public_counts
from .plm import PATH, Matrix, tokenizer, verify
from .plm_adapt import N, fit, projections, support
from .retain import REPORT, Retained, base_model, protected_cut, save_adapter


def run(name="q12"):
    torch.set_num_threads(2)
    print(torch.cuda.get_device_name(), flush=True)
    verify()
    tok = tokenizer()
    feedback, replay, val, cal, _, ext, test, training, alerts = split_public()
    positives = [normalize(t)[0] for k, t in feedback if k == "smishing"][:N]
    negatives = [normalize(t)[0] for k, t in feedback if k != "smishing"][:N]
    normal = [(k, t) for k, t in ext if k != "smishing"]
    external = [normalize(t)[0] for k, t in ext if k == "smishing"]
    targets = [normalize(t)[0] for _, t in normal] + [r.text for r in test] + external
    guard = Matrix([r.text for r in val] + [normalize(t)[0] for _, t in cal], tok)
    mask = torch.tensor([r.label == 0 for r in val] + [True] * len(cal), device="cuda")
    query = Matrix(targets, tok)
    report = REPORT.with_name("retain_packed.json") if name == "q12" else REPORT
    prior = json.loads(report.read_text())["runs"]
    for seed in SEEDS:
        base, old = base_model(name, seed, "cuda")
        base = projections(base)
        before = guard.score(base)
        extra = support(base, tok, training, alerts, replay, old)
        model = fit(base, tok, seed, 8, positives, negatives, extra)
        after = guard.score(model)
        cut = measure(val, cal, after.tolist())["cut"]
        limit = protected_cut(before, old, after, cut, mask)
        pair = Retained(base, old, model, limit, 8).eval()
        result = public_counts((query.score(pair) > 0).tolist(), normal, test, external)
        control = next(
            r
            for r in prior
            if r["name"] == name and r["seed"] == seed and r["method"] == "lora_retain"
        )
        if any(control[k] != v for k, v in result.items()):
            raise ValueError("Public regression counts do not match")
        save_adapter(model, name, seed, 8, cut, limit, folder=PATH)
        print("Replayed public control", seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("teacher", "q12"), default="q12")
    run(parser.parse_args().model)
