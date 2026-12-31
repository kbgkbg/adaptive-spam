"""Train-only grouped selection for the second pass. Outer labels never select a recipe."""

import argparse
import json
import os
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

import torch

from base.model import compact, normalize
from base.train import threshold
from base.v21 import calibrate

from .common import SEEDS, dump
from .lora import Recipe, split_public, updates
from .missed import (
    LOCAL,
    Scores,
    cohort,
    components,
    count,
    prepare_base,
    reload_private,
    support_rows,
)


def folds(texts):
    buckets = [[], [], []]
    for g in sorted(components(texts), key=len, reverse=True):
        min(buckets, key=len).extend(g)
    for held in buckets:
        assert held
        yield (
            [t for i, t in enumerate(texts) if i not in held],
            [texts[i] for i in held],
        )


def calibration(kind, control, val, cal):
    scores = control[: len(val)]
    alerts = control[len(val) : len(val) + len(cal)]
    cut = threshold(val, scores)
    if kind == "tiny":
        cut = calibrate(cut, cal, alerts)
    return cut, {
        "tp": sum(r.label and v > cut for r, v in zip(val, scores, strict=True)),
        "alerts": sum(s > cut for s in alerts),
        "auth": sum(
            s > cut and k == "auth" for (k, _), s in zip(cal, alerts, strict=True)
        ),
    }


def train_path(base, inputs, seed, positives, negatives, support, cfg, until):
    n = len(positives)
    rx, ry = support
    x = inputs(positives + negatives[:n] + rx)
    y = torch.tensor([1.0] * n + [0.0] * n + ry, device="cuda")
    return updates(base, cfg, seed, 2 * n, x, y, until)


def choose(rows):
    candidates = []
    for key, entries in rows.items():
        assert len(entries) == 9
        # Mean public recall may drop <=2 percentage points. No extra auth or alert errors.
        ok = mean(r["change_tp"] for r in entries) >= -15.4 and all(
            sum(r[k] for r in entries) <= 0 for k in ("change_auth", "change_alerts")
        )
        if ok:
            candidates.append(
                (
                    sum(r["recovered"] for r in entries),
                    sum(r["change_tp"] for r in entries),
                    -key[2],
                    key,
                )
            )
    if not candidates:
        return None
    return max(candidates)[-1]


def run(path):
    os.umask(0o077)
    torch.set_num_threads(2)
    print(torch.cuda.get_device_name(), flush=True)
    plan, train, held, near = cohort(path)
    assert json.loads((LOCAL / "split.json").read_text()) == plan
    feedback, replay, val, cal, _, ext, public, training, alerts = split_public()
    neg = [normalize(t)[0] for k, t in feedback if k != "smishing"][:31]
    pos = [normalize(t)[0] for k, t in feedback if k == "smishing"][:31]
    guard = [r.text for r in val] + [normalize(t)[0] for _, t in cal]
    outcome = {}
    supports = {}
    for kind in ("v1", "tiny"):
        rows = defaultdict(list)
        for seed in SEEDS:
            base, inputs, cut, _ = prepare_base(kind, seed, "cuda")
            support = support_rows(
                kind, seed, base, inputs, cut, training, alerts, replay
            )
            supports[kind, seed] = support
            for tr, cv in folds(train):
                score = Scores(guard + cv, inputs)
                z = score(base)
                _, baseline = calibration(kind, z, val, cal)
                initial = sum(v > cut for v in z[-len(cv) :])
                for lr, weight in product((0.0005, 0.002, 0.006), (0.5, 0.85)):
                    cfg = Recipe(8, lr, True, weight, True)
                    for step, model in train_path(
                        base, inputs, seed, tr, neg, support, cfg, 64
                    ):
                        if step not in (12, 32, 64):
                            continue
                        scores = score(model)
                        threshold_now, metrics = calibration(kind, scores, val, cal)
                        got = sum(v > threshold_now for v in scores[-len(cv) :])
                        rows[lr, weight, step].append(
                            {
                                "recovered": got - initial,
                                "start": initial,
                                **{
                                    "change_" + k: v - baseline[k]
                                    for k, v in metrics.items()
                                },
                            }
                        )
            print("Completed inner folds", kind, seed, flush=True)
        best = choose(rows)
        outcome[kind] = {
            "choice": best,
            "trials": [{"key": k, "folds": v} for k, v in rows.items()],
        }
        print("Locked", kind, best, flush=True)
    dump(LOCAL / "cv_selection.json", outcome)

    # Only after both selections have been frozen, assess the common ten held-out messages.
    normal = [(k, t) for k, t in ext if k != "smishing"]
    external = [normalize(t)[0] for k, t in ext if k == "smishing"]
    flags = [flag for _, flag in held]
    private = [t for t, _ in held]
    check = (
        train
        + private
        + [compact(t) for t in private]
        + [normalize(t)[0] for _, t in normal]
        + [r.text for r in public]
        + external
    )
    results = []
    for kind, result in outcome.items():
        if result["choice"] is None:
            continue
        lr, weight, steps = result["choice"]
        for seed in SEEDS:
            base, inputs, cut, version = prepare_base(kind, seed, "cuda")
            evaluation = Scores(check, inputs)
            prior = [s > cut for s in evaluation(base)[31:41]]
            control = Scores(guard, inputs)
            for method, rank, examples in [
                ("personal", 8, train),
                ("head", 0, train),
                ("public", 8, pos),
            ]:
                cfg = Recipe(rank, lr, True, weight, True)
                for step, model in train_path(
                    base, inputs, seed, examples, neg, supports[kind, seed], cfg, steps
                ):
                    if step != steps:
                        continue
                    vals = control(model)
                    chosen, _ = calibration(kind, vals, val, cal)
                    z = evaluation(model)
                    for mode, t in [
                        ("native", chosen),
                        ("safe", calibrate(chosen, cal, vals[len(val) :])),
                    ]:
                        results.append(
                            {
                                "name": method,
                                "kind": kind,
                                "seed": seed,
                                "mode": mode,
                                **count(
                                    z, t, prior, near, flags, normal, public, external
                                ),
                            }
                        )
                    if method == "personal":
                        params = {
                            k: p.detach().cpu()
                            for k, p in model.named_parameters()
                            if p.requires_grad
                        }
                        torch.save(
                            {
                                "base": kind,
                                "version": version,
                                "seed": seed,
                                "cut": chosen,
                                "recipe": vars(cfg),
                                "steps": step,
                                "weights": params,
                            },
                            LOCAL / f"cv_{kind}_{seed}.pt",
                        )
                        restored, encode_cpu, target = reload_private(
                            kind, seed, tuned=True
                        )
                        assert target == chosen
                        with torch.no_grad():
                            torch.testing.assert_close(
                                model(inputs(train)).cpu(),
                                restored(encode_cpu(train)),
                                atol=1e-4,
                                rtol=1e-4,
                            )
    dump(LOCAL / "cv_eval.json", results)
    print("Checked", len(results), "comparisons")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("confirmed_spam", type=Path)
    run(cli.parse_args().confirmed_spam)
