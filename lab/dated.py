"""Separate, opt-in chronological extension to the frozen 14-day evaluation."""

import argparse
import os
from datetime import date
from hashlib import sha256
from itertools import groupby
from pathlib import Path

import torch

from . import prospective as study
from .adaptation import Trial
from .common import ROOT
from .followup import paired, strata
from .lora import split_public
from .paired_adapt import FAMILIES, context, feedback, metrics, sample
from .plm_adapt import N

PLAN = study.DIR / "dated-plan.json"
RESULT = study.DIR / "dated-results.json"
SOURCES = (
    "dated",
    "paired_adapt",
    "adaptation",
    "prospective",
    "common",
    "followup",
    "lora",
    "retain",
    "plm",
    "plm_adapt",
    "missed",
    "models",
    "personal",
)


def signature():
    files = [study.LOCK, *(ROOT / f"lab/{name}.py" for name in SOURCES)]
    files.extend(sorted((ROOT / "base").glob("*.py")))
    return {str(f.relative_to(ROOT)): sha256(f.read_bytes()).hexdigest() for f in files}


def prepare():
    current = signature()
    if PLAN.exists():
        if study.read(PLAN) != current:
            raise ValueError("Frozen experiment changed")
        return
    rows, _ = study.collect(date.today())
    if rows or study.RESULT.exists():
        raise ValueError("Freeze before collecting any follow-up messages")
    study.write_once(PLAN, current)


def chronological(trial, method, offset, rows):
    """Score a whole day before using its confirmed base errors on later days."""
    if not rows or len(trial.base) != offset + len(rows):
        raise ValueError("Misaligned follow-up rows")
    days = [r["received_on"] for r in rows]
    if days != sorted(days):
        raise ValueError("Unsorted receipts")
    state = trial.start(method)
    initial = feedback(range(N))
    current = state.step(initial)
    frozen = {k: v[offset:] for k, v in current.items()}
    online = {k: [] for k in current}
    learned = dict(initial)
    updates = []
    for day, ids in groupby(range(len(rows)), key=days.__getitem__):
        ids = list(ids)
        for key, decisions in online.items():
            decisions.extend(current[key][offset + i] for i in ids)
        if day == days[-1]:
            break
        errors = {}
        for i in ids:
            actual = int(rows[i]["label"] == "spam")
            if (trial.base[offset + i] == "spam") != actual:
                errors[offset + i] = actual
        if errors:
            learned.update(errors)
            current = state.step(learned if method == "knn" else errors, steps=4)
            updates.append(
                {
                    "spam": sum(errors.values()),
                    "normal": len(errors) - sum(errors.values()),
                }
            )
    return frozen, online, updates


def evaluate(part, prior, rows, history, families=FAMILIES):
    groups = strata(rows, history)
    result = {"counts": {k: len(v) for k, v in groups.items()}, "runs": {}}
    for name, seed, methods in families:
        trial = Trial(name, seed, part, prior + rows)
        base = trial.base[len(prior) :]
        run = {"base": metrics(base, base, groups)}
        for method in methods:
            control = trial.start(method).step(feedback(range(N), True))
            frozen, online, updates = chronological(trial, method, len(prior), rows)
            run[method] = {"updates": updates}
            for policy in ("alone", "combined"):
                static = frozen[policy]
                daily = online[policy]
                public = control[policy][len(prior) :]
                if policy == "combined" and any(
                    paired(base, v, range(len(rows)))["lost"]
                    for v in (daily, static, public)
                ):
                    raise ValueError("Lost protected base hit")
                run[method][policy] = {
                    "public": metrics(base, public, groups),
                    "personal": metrics(base, static, groups),
                    "daily": metrics(base, daily, groups),
                    "personal_vs_public": metrics(public, static, groups),
                    "daily_vs_personal": metrics(static, daily, groups),
                }
        result["runs"][f"{name}_{seed}"] = run
    return result


def finalize(path):
    if not study.RESULT.exists() or RESULT.exists():
        raise ValueError(
            "Complete the original window first. Existing results are immutable."
        )
    if study.read(PLAN) != signature():
        raise ValueError("Code or study plan changed")
    rows, _ = study.collect(date.today(), final=True)
    part = split_public()
    prior, _, _ = context(path, part)
    result = evaluate(part, prior, rows, study.history(path))
    if result["counts"] != study.read(study.RESULT)["counts"]:
        raise ValueError("Window cohorts differ")
    study.write_once(RESULT, result)


def smoke():
    # Three simulated days of public examples, no personal inputs or report writes.
    part = split_public()
    pos = [sample(k, t) for k, t in part[0] if k == "smishing"]
    neg = [sample(k, t) for k, t in part[0] if k != "smishing"]
    prior = pos[:N] * 2 + neg[:N]
    rows = []
    for day in range(3):
        for row in (pos[N + day], neg[N + day]):
            rows.append(dict(row, received_on=f"2000-01-0{day + 1}"))
    result = evaluate(part, prior, rows, [], (FAMILIES[0], FAMILIES[1]))
    if result["counts"]["spam"] != 3 or result["counts"]["normal"] != 3:
        raise ValueError("Public simulation failed")
    print("Public simulation complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare")
    commands.add_parser("smoke")
    commands.add_parser("finalize").add_argument("--history", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(3)
    if args.action == "prepare":
        prepare()
    elif args.action == "smoke":
        smoke()
    else:
        finalize(args.history)
