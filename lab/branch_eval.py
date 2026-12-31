"""Paired CPU deployment checks. All adapter thresholds use public validation only."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import torch

from base.model import compact, normalize

from .branch import Branch, graph, quantize, score, session
from .common import ROOT, SEEDS, dump, measure
from .lora import split_public
from .missed import LOCAL, cohort, public_counts
from .packed import load_packed
from .plm import PATH, Matrix, tokenizer, verify
from .plm_adapt import projections
from .retain import PRIVATE, Retained, combine, load_adapter, protected_cut

REPORT = ROOT / "reports/branch.json"
POLICY = "q12-split8-dynamic-u8s8-v2"


def paired(seed, private):
    base, old = load_packed(seed)
    base = projections(base)
    adapter, _, extra = load_adapter(
        "q12", seed, base=base, folder=PRIVATE if private else PATH
    )
    return Retained(base, old, adapter, extra, 8).eval()


def inputs(matrix):
    return [matrix.ids[i : i + 1, :n].numpy() for i, n in enumerate(matrix.lengths)]


def single_scores(engine, cases):
    # Parallelize separate requests, never batch independent activation ranges.
    with ThreadPoolExecutor(max_workers=12) as pool:
        return torch.cat(
            list(
                pool.map(
                    lambda i: score(engine, cases[i : i + 32]), range(0, len(cases), 32)
                )
            )
        )


def calibrate(logits, val, cal):
    a, b = logits.unbind(1)
    old = measure(val, cal, a.tolist())["cut"]
    new = measure(val, cal, b.tolist())["cut"]
    negative = torch.tensor([r.label == 0 for r in val] + [True] * len(cal))
    return old, protected_cut(a, old, b, new, negative)


def decision(logits, cuts):
    return combine(logits[:, 0], cuts[0], logits[:, 1], cuts[1]) > 0


def validation(pred, val, cal):
    split = len(val)
    return {
        "tp": sum(int(v) for v, r in zip(pred[:split], val, strict=True) if r.label),
        "fp": sum(
            int(v) for v, r in zip(pred[:split], val, strict=True) if not r.label
        ),
        "alert_fp": int(pred[split:].sum()),
        "auth_fp": sum(
            int(v) for v, (k, _) in zip(pred[split:], cal, strict=True) if k == "auth"
        ),
    }


def evaluate(part, path):
    _, _, val, cal, _, ext, test, _, _ = part
    normal = [(k, t) for k, t in ext if k != "smishing"]
    external = [normalize(t)[0] for k, t in ext if k == "smishing"]
    targets = [normalize(t)[0] for _, t in normal] + [r.text for r in test] + external
    if path:
        plan, _, held, _ = cohort(path)
        if plan != json.loads((LOCAL / "split.json").read_text()):
            raise ValueError("V4.2 partition mismatch")
        flags = torch.tensor([f for _, f in held])
        targets += [t for t, _ in held] + [compact(t) for t, _ in held]
    tok = tokenizer()
    guards = [r.text for r in val] + [normalize(t)[0] for _, t in cal]
    matrix = Matrix(guards + targets, tok, "cpu")
    cases = inputs(matrix)
    n = len(guards)
    width = len(normal) + len(test) + len(external)
    results = []
    for seed in SEEDS:
        pair = paired(seed, bool(path))
        cuts = (pair.old, pair.extra)
        branch = Branch(pair)
        fp = graph(branch)
        q = quantize(fp)
        integer_ops = sum(node.op_type == "MatMulInteger" for node in q.graph.node)
        if integer_ops != 81:
            raise ValueError("Unexpected INT8 graph coverage")
        # Compare the serial and shared implementations on identical GPU batches.
        pair.cuda()
        branch.cuda()
        matrix.ids = matrix.ids.cuda()
        prior = matrix.score(pair).cpu()
        logits = matrix.score(branch).cpu()
        serial = prior > 0
        delta = (
            (prior - combine(logits[:, 0], cuts[0], logits[:, 1], cuts[1]))
            .abs()
            .max()
            .item()
        )
        if not torch.equal(serial, decision(logits, cuts)):
            raise ValueError("Prefix split changed a decision")
        matrix.ids = matrix.ids.cpu()
        row = {
            "seed": seed,
            "integer_ops": integer_ops,
            "shared_margin_max_error": delta,
        }

        def record(values, limits, reference=serial):
            pred = decision(values, limits)
            reg = pred[n : n + width]
            ref = reference[n : n + width]
            metrics = public_counts(reg.tolist(), normal, test, external)
            metrics["validation"] = validation(pred[:n], val, cal)
            metrics["flips"] = int((ref != reg).sum())
            metrics["external_new"] = int(
                (reg[-len(external) :] & ~ref[-len(external) :]).sum()
            )
            metrics["external_lost"] = int(
                (~reg[-len(external) :] & ref[-len(external) :]).sum()
            )
            if path:
                primary, secondary = pred[n + width :].chunk(2)
                baseline = reference[n + width : n + width + len(flags)]
                metrics.update(
                    tp=int(primary.sum()),
                    review=int((flags & ~primary & secondary).sum()),
                    new=int((primary & ~baseline).sum()),
                    lost=int((~primary & baseline).sum()),
                )
            return metrics

        row["shared"] = record(logits, cuts)
        print(seed, "shared verified", flush=True)
        floats = single_scores(session(fp), cases)
        if path:
            row["adapter"] = sha256(
                (PRIVATE / f"q12_{seed}_r8.pt").read_bytes()
            ).hexdigest()
        row["ort_fp32_fixed"] = record(floats, cuts)
        fcuts = calibrate(floats[:n], val, cal)
        row["ort_fp32"] = record(floats, fcuts)
        row["ort_fp32"]["cuts"] = list(fcuts)
        row["ort_fp32"]["max_error"] = float((floats - logits).abs().max())
        print(seed, "float", row["ort_fp32"]["flips"], flush=True)
        ints = single_scores(session(q), cases)
        row["ort_int8_fixed"] = record(ints, cuts)
        calibrated = calibrate(ints[:n], val, cal)
        row["ort_int8"] = record(ints, calibrated)
        row["ort_int8"]["cuts"] = list(calibrated)
        row["ort_int8"]["max_error"] = float((ints - logits).abs().max())
        print(seed, "int8", row["ort_int8"]["flips"], flush=True)
        results.append(row)
    return {
        "policy": POLICY,
        "normal": len(normal),
        "external": len(external),
        "test": len(test),
        "validation": n,
        "runs": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmed-spam", type=Path)
    path = parser.parse_args().confirmed_spam
    if path:
        os.umask(0o077)
        if json.loads(REPORT.read_text())["policy"] != POLICY:
            raise ValueError("Run public checks first")
    torch.set_num_threads(1)
    verify()
    result = evaluate(split_public(), path)
    dump(PRIVATE / "branch.json" if path else REPORT, result)


if __name__ == "__main__":
    main()
