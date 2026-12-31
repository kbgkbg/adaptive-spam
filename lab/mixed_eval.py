"""Compare the frozen mixed graph with FP32 on the original regression splits."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import torch

from base.model import compact, normalize

from .branch import Branch, graph, session
from .branch_eval import REPORT as REFERENCE
from .branch_eval import calibrate, decision, inputs, paired, single_scores, validation
from .common import ROOT, SEEDS, dump
from .lora import split_public
from .missed import LOCAL, cohort, public_counts
from .mixed import mixed_graph
from .mixed_select import POLICY, SELECT, locked
from .plm import Matrix, tokenizer, verify
from .retain import PRIVATE

REPORT = ROOT / "reports/mixed_eval.json"


def regression(pred, baseline, normal, test, external):
    n = len(external)
    result = public_counts(pred.tolist(), normal, test, external)
    result.update(
        flips=int((pred != baseline).sum()),
        external_new=int((pred[-n:] & ~baseline[-n:]).sum()),
        external_lost=int((~pred[-n:] & baseline[-n:]).sum()),
    )
    return result


def evaluate(keep, path):
    _, _, val, cal, _, ext, test, _, _ = split_public()
    normal = [(k, t) for k, t in ext if k != "smishing"]
    external = [normalize(t)[0] for k, t in ext if k == "smishing"]
    targets = [normalize(t)[0] for _, t in normal] + [r.text for r in test] + external
    n = len(targets)
    if path:
        plan, _, held, _ = cohort(path)
        if plan != json.loads((LOCAL / "split.json").read_text()):
            raise ValueError("V4.2 split mismatch")
        flags = torch.tensor([f for _, f in held])
        targets.extend(t for t, _ in held)
        targets.extend(compact(t) for t, _ in held)
    guards = [r.text for r in val] + [normalize(t)[0] for _, t in cal]
    tok = tokenizer()
    cases = inputs(Matrix(targets, tok, "cpu"))
    guard = inputs(Matrix(guards, tok, "cpu"))
    source = PRIVATE / "branch.json" if path else REFERENCE
    previous = json.loads(source.read_text())["runs"]
    sweep = json.loads(SELECT.read_text())
    rows = []
    for seed in SEEDS:
        prior = next(r for r in previous if r["seed"] == seed)
        if path:
            digest = sha256((PRIVATE / f"q12_{seed}_r8.pt").read_bytes()).hexdigest()
            if prior["adapter"] != digest:
                raise ValueError("Adapter changed, rerun branch_eval first")
        fp = graph(Branch(paired(seed, bool(path))))
        mixed = session(mixed_graph(fp, keep))
        if path:
            logits = single_scores(mixed, guard)
            cuts = calibrate(logits, val, cal)
            valid = validation(decision(logits, cuts), val, cal)
        else:
            selected = next(
                r
                for r in sweep["runs"]
                if r["seed"] == seed and r["name"] == sweep["winner"]
            )
            cuts = selected["cuts"]
            valid = selected["validation"]
        ref = decision(single_scores(session(fp), cases), prior["ort_fp32"]["cuts"])
        baseline = public_counts(ref[:n].tolist(), normal, test, external)
        if any(prior["ort_fp32"][k] != v for k, v in baseline.items()):
            raise ValueError("FP32 reference changed")
        pred = decision(single_scores(mixed, cases), cuts)
        row = regression(pred[:n], ref[:n], normal, test, external)
        row.update(seed=seed, cuts=list(cuts), validation=valid)
        if path:
            primary, secondary = pred[n:].chunk(2)
            original = ref[n : n + len(flags)]
            if int(original.sum()) != prior["ort_fp32"]["tp"]:
                raise ValueError("Private FP32 counts changed")
            row.update(
                adapter=digest,
                tp=int(primary.sum()),
                new=int((primary & ~original).sum()),
                lost=int((~primary & original).sum()),
                review=int((flags & ~primary & secondary).sum()),
            )
        print("verified", seed, row["flips"], flush=True)
        rows.append(row)
    return {
        "policy": POLICY,
        "keep": keep,
        "normal": len(normal),
        "test": len(test),
        "external": len(external),
        "runs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmed-spam", type=Path)
    path = parser.parse_args().confirmed_spam
    keep = locked()
    if path:
        os.umask(0o077)
        public = json.loads(REPORT.read_text())
        if public["policy"] != POLICY or public["keep"] != keep:
            raise ValueError("Run the public evaluation first")
    torch.set_num_threads(1)
    verify()
    dump(PRIVATE / "mixed.json" if path else REPORT, evaluate(keep, path))


if __name__ == "__main__":
    main()
