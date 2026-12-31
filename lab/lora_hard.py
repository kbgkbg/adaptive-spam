"""V4.1 follow-up: mine replay examples from training data only. Lock the winner."""

import json
from itertools import product

import torch

from base.model import normalize

from .common import ROOT, SEEDS, dump
from .lora import (
    LAB,
    STEPS,
    Recipe,
    Scorer,
    base_hash,
    batch,
    config_dict,
    pick,
    split_public,
    updates,
    validate,
)
from .personal import load


def mine(base, ck, training, alerts):
    """Keep margin examples for each class plus the highest scoring training alerts."""
    texts = [r.text for r in training] + [normalize(t)[0] for _, t in alerts]
    scores = Scorer(texts, ck["alphabet"])(base)
    replay = []
    for label in (0, 1):
        ids = [i for i, r in enumerate(training) if r.label == label]
        ids.sort(key=lambda i: abs(scores[i] - ck["threshold"]))
        replay.extend(
            ("smishing" if label else "normal", training[i].text) for i in ids[:32]
        )
    top = sorted(range(len(alerts)), key=lambda i: -scores[len(training) + i])[:32]
    replay.extend(alerts[i] for i in top)
    if len(replay) != 96:
        raise ValueError("Missing training examples")
    return replay


def run():
    torch.set_num_threads(2)
    print(torch.cuda.get_device_name(), flush=True)
    feedback, replay, val, cal, dev, _, _, training, alerts = split_public()
    original = json.loads((ROOT / "reports/lora_search.json").read_text())
    first = json.loads((LAB / "locked.json").read_text())
    assert (
        first["base"] == {str(s): base_hash(s) for s in SEEDS}
        and first["winners"] == original["winners"]
    )
    extra = []
    for seed in SEEDS:
        base, ck = load(f"tiny_{seed}", "cuda")
        check = Scorer(
            [r.text for r in val] + [normalize(t)[0] for _, t in cal + dev],
            ck["alphabet"],
        )
        enriched = replay + mine(base, ck, training, alerts)
        x, y = batch(feedback + enriched, ck["alphabet"])
        for rank, lr, w in product((0, 4, 8), (0.0005, 0.002, 0.006), (0.5, 0.85)):
            cfg = Recipe(rank, lr, True, w, True)
            for step, model in updates(
                base, cfg, seed, len(feedback), x, y, max(STEPS)
            ):
                m = validate(check(model), val, cal)
                extra.append(
                    {
                        "family": "lora" if rank else "head",
                        "seed": seed,
                        "config": config_dict(cfg),
                        "steps": step,
                        **m,
                    }
                )
        print("mine + validation done", seed, flush=True)
    runs = original["runs"] + extra
    winners = {family: pick(runs, family) for family in ("head", "lora")}
    print(winners, flush=True)
    dump(ROOT / "reports/lora_hard.json", {"winners": winners, "runs": extra})
    dump(LAB / "final.json", {"winners": winners, "base": first["base"]})


if __name__ == "__main__":
    run()
