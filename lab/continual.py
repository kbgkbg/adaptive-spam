"""Compare one-shot and incremental feedback with a fixed 12-step budget."""

import argparse
import copy
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from base.model import normalize

from .common import ROOT, SEEDS, dump, measure
from .lora import Recipe, configure, split_public
from .missed import LOCAL, cohort, components
from .plm import Matrix, restore, tokenizer, verify
from .plm_adapt import LR, STEPS, WEIGHT, N, projections, support
from .retain import combine, protected_cut


def batches(texts):
    groups = [[], [], []]
    for g in sorted(components(texts), key=len, reverse=True):
        min(groups, key=len).extend(g)
    if not all(groups):
        raise ValueError("Need at least three template families")
    return groups


def schedules(groups):
    yield "joint", [sorted(i for group in groups for i in group)]
    for i in range(3):
        ordered = groups[i:] + groups[:i]
        yield "latest", ordered
        yield "replay", ordered


def run(path):
    verify()
    tok = tokenizer()
    feedback, replay, val, cal, _, ext, _, training, alerts = split_public()
    pos = [normalize(t)[0] for k, t in feedback if k == "smishing"][:N]
    neg = [normalize(t)[0] for k, t in feedback if k != "smishing"][:N]
    held = []
    if path:
        plan, pos, held, _ = cohort(path)
        if plan != json.loads((LOCAL / "split.json").read_text()):
            raise ValueError("Locked split mismatch")
    groups = batches(pos)
    guard = Matrix([r.text for r in val] + [normalize(t)[0] for _, t in cal], tok)
    mask = torch.tensor([r.label == 0 for r in val] + [True] * len(cal), device="cuda")
    train = Matrix(pos, tok)
    final = Matrix([t for t, _ in held] + [normalize(t)[0] for _, t in ext], tok)

    def metrics(pred):
        hits = pred[len(held) :].tolist()

        def count(kind):
            return sum(b for b, (k, _) in zip(hits, ext, strict=True) if k == kind)

        return {
            "held": int(pred[: len(held)].sum()) if held else None,
            "external_tp": count("smishing"),
            "auth_fp": count("auth"),
            "alert_fp": sum(hits) - count("smishing"),
        }

    out = {"sizes": list(map(len, groups)), "rows": []}
    for seed in SEEDS:
        base, cut = restore(seed, "cuda")
        base = projections(base)
        raw = guard.score(base)
        old = train.score(base)
        before = final.score(base)
        extra = support(base, tok, training, alerts, replay, cut)
        x = Matrix(pos + neg + [normalize(t)[0] for _, t in extra], tok).ids
        y = torch.tensor(
            [1] * N + [0] * N + [int(k == "smishing") for k, _ in extra],
            device="cuda",
            dtype=torch.float32,
        )
        out["rows"].append(
            {
                "seed": seed,
                "arm": "base",
                "train_tp": int((old > cut).sum()),
                **metrics(before > cut),
            }
        )
        for arm, order in schedules(groups):
            torch.manual_seed(seed + 2 * N)
            model = copy.deepcopy(base).eval()
            params = configure(model, Recipe(8, LR, True, WEIGHT, True))
            opt = torch.optim.AdamW(params, lr=LR)
            seen = []
            last = old > cut
            learned = torch.zeros_like(last)
            stages = []
            for batch in order:
                seen.extend(batch)
                ids = seen if arm == "replay" else batch
                ix = ids + [i + N for i in ids] + list(range(2 * N, len(x)))
                n = 2 * len(ids)
                for _ in range(STEPS // len(order)):
                    opt.zero_grad(set_to_none=True)
                    losses = F.binary_cross_entropy_with_logits(
                        model(x[ix]), y[ix], reduction="none"
                    )
                    (
                        WEIGHT * losses[:n].mean() + (1 - WEIGHT) * losses[n:].mean()
                    ).backward()
                    if not all(p.grad is not None and p.grad.is_cuda for p in params):
                        raise RuntimeError("Missing CUDA gradients")
                    opt.step()
                scores = guard.score(model)
                limit = protected_cut(
                    raw, cut, scores, measure(val, cal, scores.tolist())["cut"], mask
                )
                pred = combine(old, cut, train.score(model), limit) > 0
                learned[batch] = pred[batch]
                stages.append(
                    {
                        "n": len(batch),
                        "base": int((old[batch] > cut).sum()),
                        "prior": int(last[batch].sum()),
                        "after": int(pred[batch].sum()),
                    }
                )
                last = pred
            end = combine(before, cut, final.score(model), limit) > 0
            out["rows"].append(
                {
                    "seed": seed,
                    "arm": arm,
                    "first": groups.index(order[0]) if len(order) > 1 else None,
                    "stages": stages,
                    "forgot": int((learned & ~last).sum()),
                    "train_tp": int(last.sum()),
                    **metrics(end),
                }
            )
        print(seed, "complete", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmed-spam", type=Path)
    path = parser.parse_args().confirmed_spam
    if path:
        os.umask(0o077)
    torch.set_num_threads(2)
    print(torch.cuda.get_device_name(), flush=True)
    dump((LOCAL if path else ROOT / "reports") / "continual.json", run(path))
