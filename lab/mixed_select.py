"""Lock a mixed precision policy without evaluating the external or local holdouts."""

import json

import torch

from base.model import normalize

from .branch import Branch, graph, session
from .branch_eval import calibrate, decision, inputs, paired, single_scores, validation
from .common import ROOT, SEEDS, dump
from .lora import split_public
from .mixed import SENSITIVITY, mixed_graph, ranking
from .plm import Matrix, tokenizer, verify

SELECT = ROOT / "reports/mixed_select.json"
POLICY = "q12-branch-mixed-v1"


def candidates(order):
    return {
        "int8": [],
        **{f"top{k}": sorted(order[:k]) for k in (2, 4, 6)},
        "last4": [9, 10, 11, 12],
    }


def select(rows, order):
    eligible = []
    for name, keep in candidates(order).items():
        trials = [r for r in rows if r["name"] == name]
        if sorted(r["seed"] for r in trials) != sorted(SEEDS) or any(
            r["keep"] != keep for r in trials
        ):
            raise ValueError("Incomplete or inconsistent policy sweep")
        if not keep or any(
            r["integer_ops"] < 40
            or r["validation"]["fp"] > 23
            or r["validation"]["alert_fp"] > 3
            or r["validation"]["auth_fp"]
            for r in trials
        ):
            continue
        eligible.append(
            (sum(r["flips"] for r in trials), -trials[0]["integer_ops"], name)
        )
    if not eligible:
        raise ValueError("No qualifying mixed policy")
    return min(eligible)[2]


def locked():
    report = json.loads(SELECT.read_text())
    order = ranking(json.loads(SENSITIVITY.read_text())["trials"])
    name = select(report["runs"], order)
    if report["policy"] != POLICY or report["winner"] != name:
        raise ValueError("Precision policy changed")
    return candidates(order)[name]


def run():
    verify()
    torch.set_num_threads(1)
    order = ranking(json.loads(SENSITIVITY.read_text())["trials"])
    _, _, val, cal, dev, *_ = split_public()
    texts = [r.text for r in val] + [normalize(t)[0] for _, t in cal + dev]
    cases = inputs(Matrix(texts, tokenizer(), "cpu"))
    n = len(val) + len(cal)
    rows = []
    for seed in SEEDS:
        fp = graph(Branch(paired(seed, False)))
        for name, keep in {"fp32": [], **candidates(order)}.items():
            model = fp if name == "fp32" else mixed_graph(fp, keep)
            ops = sum(node.op_type == "MatMulInteger" for node in model.graph.node)
            logits = single_scores(session(model), cases)
            cuts = calibrate(logits[:n], val, cal)
            pred = decision(logits, cuts)
            if name == "fp32":
                reference = pred
            rows.append(
                {
                    "name": name,
                    "seed": seed,
                    "keep": keep,
                    "integer_ops": ops,
                    "cuts": list(cuts),
                    "validation": validation(pred[:n], val, cal),
                    "flips": int((pred != reference).sum()),
                    "dev_tp": int(pred[n:].sum()),
                    "dev_flips": int((pred[n:] != reference[n:]).sum()),
                }
            )
            print(seed, name, rows[-1]["flips"], flush=True)
    winner = select(rows, order)
    dump(
        SELECT,
        {
            "policy": POLICY,
            "validation": n,
            "dev": len(dev),
            "runs": rows,
            "winner": winner,
        },
    )
    print("locked", winner, locked(), flush=True)


if __name__ == "__main__":
    run()
