"""Frozen public regression and same-session CPU measurements for both depths."""

import torch

from base.model import normalize

from .common import ROOT, SEEDS, dump
from .plm import Matrix, restore, tokenizer, verify
from .plm_eval import evaluate, perturb, public_sets, time_cpu
from .shallow import FAMILIES, load


def run():
    verify()
    torch.set_num_threads(1)
    tok = tokenizer()
    test, normal, positive = public_sets()
    original = [normalize(t)[0] for _, t in positive]
    dots = [perturb(t) for t in original]
    inputs = [r.text for r in test]
    matrix = Matrix(
        inputs + [normalize(t)[0] for _, t in normal] + original + dots, tok
    )
    rows = []
    for name in ("teacher", *FAMILIES):
        for seed in SEEDS:
            model, cut = (
                restore(seed, "cuda") if name == "teacher" else load(name, seed, "cuda")
            )
            result = evaluate(test, normal, positive, matrix.score(model).tolist(), cut)
            if seed == SEEDS[0]:
                result["forward_ms_p50_p95"] = time_cpu(model, inputs, tok)
            rows.append(dict(name=name, seed=seed, **result))
            print(
                name,
                seed,
                result["smishing_tp"],
                result["notification_fp"],
                result["auth_fp"],
                flush=True,
            )
    dump(
        ROOT / "reports/shallow_eval.json",
        {
            "external": len(positive),
            "alerts": len(normal),
            "auth": sum(k == "auth" for k, _ in normal),
            "runs": rows,
        },
    )


if __name__ == "__main__":
    run()
