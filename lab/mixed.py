"""Profile recovery of one original Electra layer at a time, on public validation only."""

import re
from collections import Counter
from statistics import mean

import torch

from base.model import normalize

from .branch import Branch, graph, quantize, session
from .branch_eval import inputs, paired, single_scores
from .common import ROOT, SEEDS, dump
from .lora import split_public
from .plm import Matrix, tokenizer, verify

SENSITIVITY = ROOT / "reports/sensitivity.json"
LAYERS = tuple(range(13))  # 0 is the projection from the token embedding.


def layer_index(name):
    if name == "/project/MatMul":
        return 0
    match = re.fullmatch(r"/(shared|first|second)\.(\d+)/.+/MatMul", name)
    if match is None:
        raise ValueError(f"Unknown weight projection: {name}")
    branch, index = match.groups()
    return int(index) + (1 if branch == "shared" else 9)


def projections_by_depth(model):
    weights = {t.name for t in model.graph.initializer}
    groups = {
        n.name: layer_index(n.name)
        for n in model.graph.node
        if n.op_type == "MatMul" and n.input[1] in weights
    }
    # Four unchanged projections in each adapted block already use FP32 via Identity.
    if Counter(groups.values()) != {
        i: 1 if i == 0 else 6 if i <= 8 else 8 for i in LAYERS
    }:
        raise ValueError("Unexpected exported architecture")
    return groups


def mixed_graph(model, keep):
    if not set(keep) <= set(LAYERS):
        raise ValueError("Unknown layer")
    groups = projections_by_depth(model)
    names = [k for k, v in groups.items() if v in keep]
    result = quantize(model, keep_fp32=names)
    if sum(n.op_type == "MatMulInteger" for n in result.graph.node) != len(
        groups
    ) - len(names):
        raise ValueError("Unexpected precision map")
    return result


def ranking(rows):
    errors = {}
    for i in LAYERS:
        samples = [r for r in rows if r["depth"] == i]
        if sorted(r["seed"] for r in samples) != sorted(SEEDS):
            raise ValueError("Missing sensitivity measurement")
        errors[i] = mean(r["mse"] for r in samples)
    return sorted(LAYERS, key=lambda i: (errors[i], i))


def run():
    verify()
    torch.set_num_threads(1)
    _, _, val, cal, _, *_ = split_public()
    tok = tokenizer()
    # A balanced sample of public SMS plus all 70 calibration alerts.
    texts = [
        r.text for label in (0, 1) for r in [x for x in val if x.label == label][:64]
    ]
    texts.extend(normalize(t)[0] for _, t in cal)
    cases = inputs(Matrix(texts, tok, "cpu"))
    rows = []
    for seed in SEEDS:
        model = graph(Branch(paired(seed, False)))
        reference = single_scores(session(model), cases)
        for depth in (-1, *LAYERS):
            q = mixed_graph(model, [] if depth < 0 else [depth])
            scores = single_scores(session(q), cases)
            error = scores - reference
            rows.append(
                {
                    "seed": seed,
                    "depth": depth,
                    "mse": error.square().mean().item(),
                    "max_error": error.abs().max().item(),
                }
            )
        print("profiled", seed, flush=True)
    dump(SENSITIVITY, {"samples": len(cases), "ranking": ranking(rows), "trials": rows})


if __name__ == "__main__":
    run()
