"""Compare feedback methods, using fixed held-out cases and predict-before-update rotations."""

import argparse
import os
from pathlib import Path

import torch

from . import prospective as study
from .adaptation import Trial
from .common import ROOT, SEEDS, dump
from .continual import batches
from .followup import paired, summarize
from .ko_auth import FILE, NEW, read, select
from .lora import split_public
from .missed import LOCAL, cohort
from .plm_adapt import N
from .transactions import select as transactions

FAMILIES = (
    ("cnn", 2718, ("knn", "head")),
    *(("teacher", s, ("head", "lora")) for s in SEEDS),
)


def sample(k, t):
    return {"category": k, "body": t, "label": "spam" if k == "smishing" else "normal"}


def context(source, part):
    if study.signature(source) != study.read(study.LOCK)["signature"]:
        raise ValueError("Frozen history or checkpoints changed")
    plan, pos, held, _ = cohort(source)
    if plan != study.read(LOCAL / "split.json"):
        raise ValueError("Split mismatch")
    pub = [t for k, t in part[0] if k == "smishing"][:N]
    neg = [(k, t) for k, t in part[0] if k != "smishing"][:N]
    if not len(pos) == len(pub) == len(neg) == N or len(held) != 10:
        raise ValueError("Unexpected sample count")
    source_rows = study.read(source)["messages"]
    original = [source_rows[i]["body"] for i in plan["train"]]
    rows = [sample("smishing", t) for t in original + pub] + [
        sample(k, t) for k, t in neg
    ]
    return (
        rows,
        pos,
        [sample("smishing", ("[국제발신] " if intl else "") + t) for t, intl in held],
    )


def feedback(ids, public=False):
    return {i + (N if public else 0): 1 for i in ids} | {i + 2 * N: 0 for i in ids}


def metrics(base, current, groups):
    return {
        k: summarize(current, ix) | paired(base, current, ix)
        for k, ix in groups.items()
    }


def stream(trial, method, groups, public=False):
    # Each held group is assessed strictly before its first feedback in that rotation.
    output = []
    for shift in range(len(groups)):
        order = groups[shift:] + groups[:shift]
        state = trial.start(method)
        seen = []
        prior = None
        for batch in order:
            if set(seen) & set(batch):
                raise ValueError("Repeated example")
            if prior is not None:
                output.append(
                    {
                        "n": len(batch),
                        "base": summarize(trial.base, batch),
                        **{
                            k: metrics(trial.base, v, {"next": batch})["next"]
                            for k, v in prior.items()
                        },
                    }
                )
            seen.extend(batch)
            if len(seen) < N:
                prior = state.step(feedback(seen, public), steps=4)
    return output


def run(source):
    part = split_public()
    rows, pos, held = context(source, part)
    groups = {}

    def add(k, more):
        start = len(rows)
        rows.extend(more)
        groups[k] = list(range(start, len(rows)))

    add("held", held)
    add("reference", [sample(k, t) for k, t in part[5] if k == "smishing"])
    add("normal", [sample(k, t) for k, t in part[5] if k != "smishing"])
    groups["auth"] = [i for i in groups["normal"] if rows[i]["category"] == "auth"]
    add(
        "ko_new",
        [sample("auth", r.text) for r in select(read(FILE)) if r.source in NEW],
    )
    extra, _ = transactions(part)
    add("transactions", [sample(r.source, r.text) for r in extra])
    groups["delivery"] = [
        i for i in groups["transactions"] if rows[i]["category"] == "delivery"
    ]
    if list(map(len, groups.values())) != [10, 807, 68, 13, 20, 51, 4]:
        raise ValueError("Benchmark changed")
    prior = study.read(ROOT / "reports/transactions.json")
    rotations = batches(pos)
    result = {}
    for name, seed, methods in FAMILIES:
        trial = Trial(name, seed, part, rows)
        fixed = {"base": metrics(trial.base, trial.base, groups)}
        key = "v21" if name == "cnn" else str(seed)
        if fixed["base"]["transactions"]["spam"] != sum(
            prior["false_positives"][key].values()
        ):
            raise ValueError("Public baseline mismatch")
        missed = [i for i in range(N) if trial.base[i] != "spam"]
        temporal = {}
        for method in methods:
            for label, ids in (
                ("public", feedback(range(N), True)),
                ("personal", feedback(range(N))),
                ("missed", feedback(missed)),
            ):
                if not ids:
                    continue
                preds = trial.start(method).step(ids)
                for policy, values in preds.items():
                    fixed[f"{label}_{method}_{policy}"] = metrics(
                        trial.base, values, groups
                    )
            temporal[method] = stream(trial, method, rotations)
            temporal["public_" + method] = stream(trial, method, rotations, public=True)
        result[key] = {"fixed": fixed, "prequential": temporal, "missed_n": len(missed)}
        print(name, seed, "complete", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    os.umask(0o077)
    torch.set_num_threads(3)
    dump(LOCAL / "paired_adapt.json", run(parser.parse_args().history))
