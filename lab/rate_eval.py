"""Paired, public-only evaluation of fixed augmentation-rate checkpoints."""

import json

import numpy as np
import torch

from .common import ROOT, SEEDS, dump
from .factor_eval import REPORT, prepare, summarize
from .factors import load
from .plm import restore
from .rates import RATES

OUT = ROOT / "reports/rates.json"
ALL = (0, *RATES, 30)


def paired_interval(delta):
    """Resample message columns, keeping all seeds and both models paired."""
    if delta.ndim != 2 or not delta.shape[1]:
        raise ValueError("Expected seed by message differences")
    means = delta.mean(axis=0) * 100
    rng = np.random.default_rng(727)
    samples = np.concatenate(
        [rng.choice(means, (100, len(means))).mean(1) for _ in range(20)]
    )
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {
        "delta_pp": round(float(means.mean()), 3),
        "low": round(float(lo), 3),
        "high": round(float(hi), 3),
    }


def differences(before, after, y, groups, views):
    result = {}
    for name in ("reference", "emoji", "dot", "new"):
        ix = groups[name] if name in groups else views[name]
        labels = y[groups[name if name in groups else "reference"]]
        result[name] = {}
        for metric, mask in (("tp", labels), ("fp", ~labels)):
            delta = after[:, ix[mask]].int() - before[:, ix[mask]].int()
            result[name][metric] = paired_interval(delta.numpy())
    return result


def checks(baseline, current):
    def change(name, key):
        return sum(current[s][name][key] - baseline[s][name][key] for s in baseline)

    return {
        "reference_tp": change("reference", "tp") >= 0,
        "reference_fp": change("reference", "fp") <= 0,
        "auth_fp": change("ref_auth", "fp") <= 0,
        "emoji_fp": change("emoji", "fp") < 0,
        "new_tp": change("new", "tp") >= 0,
        "new_fp": change("new", "fp") <= 0,
    }


def evaluate():
    torch.set_num_threads(3)
    _, groups, y, views, matrix, changed = prepare()
    prior = json.loads(REPORT.read_text())
    if changed != prior["changed"]:
        raise ValueError("Perturbation cohort changed")
    report = {
        "denominators": prior["denominators"],
        "models": {},
        "paired": {},
        "checks": {},
    }
    base = None
    for pct in ALL:
        name = str(pct)
        results = {}
        predictions = []
        for i, seed in enumerate(SEEDS):
            if pct == 0:
                model, cut = restore(seed, "cuda")
            else:
                model, cut = load("D" if pct == 30 else f"rate{pct}", seed)
            pred = matrix.score(model).cpu() > cut
            results[str(seed)] = summarize(
                y, groups, views, pred if base is None else base[i], pred
            )
            predictions.append(pred)
        if pct in (0, 30) and results != prior["models"]["D" if pct else "base"]:
            raise ValueError("Historical control no longer reproduces")
        report["models"][name] = results
        if not pct:
            base = torch.stack(predictions)
        else:
            report["paired"][name] = differences(
                base, torch.stack(predictions), y, groups, views
            )
            report["checks"][name] = checks(report["models"]["0"], results)
        print("evaluated", pct, flush=True)
    dump(OUT, report)


if __name__ == "__main__":
    evaluate()
