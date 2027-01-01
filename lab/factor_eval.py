"""Evaluate frozen factorial arms on the same public rows, without threshold fitting."""

import json
import re
from statistics import mean

import torch

from base.data import Sample, clusters
from base.model import compact, normalize

from .audit import corpus, variants
from .common import ROOT, SEEDS, dump
from .factors import ARMS, RUNS, load, templates
from .plm import Matrix, restore, tokenizer

VIEWS = ("clean", "space", "dot", "emoji", "star")
REPORT = ROOT / "reports/factors.json"


def star(text):
    # Different symbol and position than the training augmentation.
    return normalize(
        re.sub(r"(?<![가-힣a-z<])([가-힣a-z]{2})(?=[가-힣a-z])", r"\1★", text, count=1)
    )[0]


def check_alerts(tests):
    extra = list(templates())
    known = {compact(r.text) for r in tests}
    groups = clusters(tests + extra)
    if any(compact(r.text) in known for r in extra) or set(groups[: len(tests)]) & set(
        groups[len(tests) :]
    ):
        raise ValueError("Synthetic training alerts overlap a held-out family")


def prepare_inputs(cohort=None):
    raw, selection, _, val, cal, test, fresh, ref, ext = (
        corpus() if cohort is None else cohort
    )
    previous = json.loads((ROOT / "reports/audit.json").read_text())
    if selection != previous["selection"] or raw != previous["raw"]:
        raise ValueError("Audit cohort changed")
    check_alerts(
        test + fresh + ref + val + [Sample("cal", normalize(t)[0], 0) for _, t in cal]
    )
    rows = test + fresh + ref
    y = torch.tensor([bool(r.label) for r in rows])
    groups = {
        "test": torch.arange(len(test)),
        "new": torch.arange(len(test), len(test) + len(fresh)),
        "reference": torch.arange(len(test) + len(fresh), len(rows)),
    }
    for name in sorted({r.source for r in fresh}):
        groups[name] = torch.tensor(
            [len(test) + i for i, r in enumerate(fresh) if r.source == name]
        )
    for label in sorted({k for k, _ in ext if k != "smishing"}):
        groups["ref_" + label] = torch.tensor(
            [len(test) + len(fresh) + i for i, (k, _) in enumerate(ext) if k == label]
        )
    texts = [r.text for r in rows]
    views = {"clean": torch.arange(len(rows))}
    edits = [variants(r.text) | {"star": star(r.text)} for r in ref]
    changed = {}
    for key in VIEWS[1:]:
        views[key] = torch.arange(len(texts), len(texts) + len(edits))
        texts.extend(e[key] for e in edits)
        changed[key] = sum(e[key] != e["clean"] for e in edits)
    return previous, groups, y, views, texts, changed


def prepare(cohort=None):
    previous, groups, y, views, texts, changed = prepare_inputs(cohort)
    scores = Matrix(texts, tokenizer())
    return previous, groups, y, views, scores, changed


def paired(y, base, current):
    if y.shape != base.shape or y.shape != current.shape:
        raise ValueError("Unpaired predictions")
    result = {}
    for key, mask in (("tp", y), ("fp", ~y)):
        if mask.any():
            result[key] = int((current & mask).sum())
            result[key + "_added"] = int((current & mask & ~base).sum())
            result[key + "_lost"] = int((~current & mask & base).sum())
    return result


def summarize(y, groups, views, before, after):
    result = {}
    for name, ix in groups.items():
        result[name] = paired(y[ix], before[ix], after[ix])
    for key in VIEWS[1:]:
        ix = views[key]
        result[key] = paired(y[groups["reference"]], before[ix], after[ix])
        auth = groups["ref_auth"] - groups["reference"][0]
        result[key + "_auth"] = paired(
            y[groups["ref_auth"]], before[ix[auth]], after[ix[auth]]
        )
    return result


def verify_base(old, new):
    for key in VIEWS[:-1]:
        stats = old["reference"][key]
        current = new["reference" if key == "clean" else key]
        if (
            current["tp"] != stats["positive"]["flag"]
            or current["fp"] != stats["negative"]["flag"]
        ):
            raise ValueError("Baseline differs on reference rows")
    for name, source in old.items():
        if name not in new and name != "all_new":
            continue
        counts = new["new" if name == "all_new" else name]
        if any(
            counts.get(k, 0) != source["clean"].get(label, {}).get("flag", 0)
            for k, label in [("tp", "positive"), ("fp", "negative")]
        ):
            raise ValueError("Baseline differs on audit sources")


def effects(results, denominators):
    table = {}
    for factor in "BDN":
        table[factor] = {}
        for subset, counts in denominators.items():
            if subset not in ("test", "new", "reference", "ref_auth", *VIEWS[1:]):
                continue
            entry = {}
            for metric, n in counts.items():
                if not n:
                    continue
                diffs = []
                for arm in ARMS:
                    if factor not in arm:
                        continue
                    off = arm.replace(factor, "") or "base"
                    for seed in SEEDS:
                        diffs.append(
                            results[arm][str(seed)][subset][metric]
                            - results[off][str(seed)][subset][metric]
                        )
                entry[metric] = round(100 * mean(diffs) / n, 3)
            table[factor][subset] = entry
    return table


def evaluate():
    torch.set_num_threads(3)
    previous, groups, y, views, matrix, changed = prepare()
    denominators = {
        name: {"tp": int(y[ix].sum()), "fp": int((~y[ix]).sum())}
        for name, ix in groups.items()
    }
    for k in VIEWS[1:]:
        denominators[k] = denominators["reference"]
        denominators[k + "_auth"] = denominators["ref_auth"]
    results = {}
    controls = {}
    for arm in ARMS:
        results[arm] = {}
        for seed in SEEDS:
            model, cut = restore(seed, "cuda") if arm == "base" else load(arm, seed)
            pred = matrix.score(model).cpu() > cut
            if arm == "base":
                controls[seed] = pred
            counts = summarize(y, groups, views, controls[seed], pred)
            if arm == "base":
                verify_base(previous["models"][str(seed)], counts)
            results[arm][str(seed)] = counts
        print("evaluated", arm, flush=True)
        dump(RUNS / "evaluation.json", results)
    dump(
        REPORT,
        {
            "changed": changed,
            "denominators": denominators,
            "effects_pp": effects(results, denominators),
            "models": results,
        },
    )


if __name__ == "__main__":
    evaluate()
