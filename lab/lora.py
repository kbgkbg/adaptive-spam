"""V4.1: tune Tiny adapters on a fixed public feedback pool. No test inference here."""

import copy
import itertools
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from statistics import mean

import torch
from torch.nn import functional as F

from base.augment import augment
from base.data import Sample, clusters
from base.eval_v21 import challenge
from base.model import normalize
from base.notifications import prepare

from .common import OUT, ROOT, SEEDS, dump, measure
from .personal import attach, load, tokens

STEPS = (4, 12, 32, 64)
BUDGETS = (5, 10, 30, 50, 100)
SPLIT = 2718
LAB = OUT / "lora41"


@dataclass(frozen=True)
class Recipe:
    rank: int
    lr: float
    head: bool
    feedback: float
    hard: bool = False


def group_split(rows, count, rng):
    groups = defaultdict(list)
    for g, row in zip(
        clusters([Sample("alert", normalize(t)[0], 0) for _, t in rows]),
        rows,
        strict=True,
    ):
        groups[g].append(row)
    order = list(groups.values())
    rng.shuffle(order)
    choices = {0: ()}
    for i, group in enumerate(order):
        for n, ids in list(choices.items()):
            if n + len(group) <= count:
                choices.setdefault(n + len(group), (*ids, i))
        if count in choices:
            break
    chosen = set(choices[count])
    fit = [r for i, g in enumerate(order) if i in chosen for r in g]
    test = [r for i, g in enumerate(order) if i not in chosen for r in g]
    rng.shuffle(fit)
    return fit, test


def split_public():
    parts, train, cal, normal, cards = prepare()
    previous = list(itertools.chain.from_iterable(parts.values())) + augment(
        parts["train"]
    )
    previous.extend(
        Sample("external", normalize(t)[0], 0) for _, t in train + cal + normal + cards
    )
    bad = challenge(previous)
    assert len(bad) == 1007 and len(normal) == 118
    rng = random.Random(SPLIT)
    rng.shuffle(bad)
    good, hold = group_split(normal, 50, rng)
    # All three base seeds see the same feedback, selection and regression rows.
    feedback = list(itertools.chain.from_iterable(zip(bad[:50], good, strict=True)))
    select = bad[50:200]
    test = bad[200:] + hold
    groups = [feedback, select, test, cal]
    keys = [{normalize(t)[0] for _, t in rows} for rows in groups]
    if any(a & b for a, b in itertools.combinations(keys, 2)):
        raise ValueError("Overlap across public partitions")
    rng = random.Random(77)
    replay = [
        ("smishing" if label else "normal", t)
        for label in (0, 1)
        for t in rng.sample([r.text for r in parts["train"] if r.label == label], 16)
    ]
    return (
        feedback,
        replay,
        parts["validation"],
        cal,
        select,
        test,
        parts["test"],
        parts["train"],
        train,
    )


def base_hash(seed):
    return sha256((OUT / "runs" / f"tiny_{seed}.pt").read_bytes()).hexdigest()


def configure(model, cfg):
    if not cfg.rank and not cfg.head:
        raise ValueError("No trainable weights")
    attach(model, cfg.rank)
    model.head.requires_grad_(cfg.head)
    return [p for p in model.parameters() if p.requires_grad]


def updates(base, cfg, seed, n, train, labels, until):
    torch.manual_seed(seed + n)
    model = copy.deepcopy(base).eval()  # Same dropout-off protocol as V4.
    params = configure(model, cfg)
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    for step in range(1, until + 1):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(
            model(train), labels, reduction="none"
        )
        (
            cfg.feedback * loss[:n].mean() + (1 - cfg.feedback) * loss[n:].mean()
        ).backward()
        opt.step()
        if step in STEPS:
            yield step, model


def batch(rows, alphabet):
    return (
        tokens([normalize(t)[0] for _, t in rows], alphabet, "cuda"),
        torch.tensor(
            [k == "smishing" for k, _ in rows], device="cuda", dtype=torch.float32
        ),
    )


class Scorer:
    """Length bucketing is fixed across all candidates. Restore the original order."""

    def __init__(self, texts, alphabet):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        self.inverse = torch.tensor(order, device="cuda").argsort()
        self.batches = [
            tokens([texts[i] for i in order[j : j + 256]], alphabet, "cuda")
            for j in range(0, len(order), 256)
        ]

    @torch.inference_mode()
    def __call__(self, model):
        scores = torch.cat([model(x) for x in self.batches])[self.inverse]
        if not scores.isfinite().all():
            raise ValueError("Non-finite predictions")
        return scores.tolist()


def validate(scores, val, cal):
    m = len(val) + len(cal)
    metrics = measure(val, cal, scores[:m])
    cut = metrics["cut"]
    return {
        k: metrics[k] for k in ("cut", "fp", "auth_fp", "alert_fp", "tp", "positive")
    } | {"dev_tp": sum(v > cut for v in scores[m:]), "dev_n": len(scores) - m}


def grids():
    for rank, lr, head, w in itertools.product(
        (0, 4, 8), (0.0005, 0.002, 0.006), (False, True), (0.5, 0.85)
    ):
        if rank or head:
            yield Recipe(rank, lr, head, w)


def config_dict(cfg):
    params = asdict(cfg)
    if not cfg.hard:
        params.pop("hard")
    return params


def pick(runs, family):
    # Keep the public recall loss within two percentage points for EVERY base.
    floor = {
        r["seed"]: r["tp"] / r["positive"] - 0.02 for r in runs if r["family"] == "base"
    }
    groups = defaultdict(list)
    for row in runs:
        if row["family"] == family:
            groups[(Recipe(**row["config"]), row["steps"])].append(row)
    candidates = []
    for (cfg, steps), rows in groups.items():
        if sorted(r["seed"] for r in rows) != sorted(floor):
            raise ValueError("Incomplete seed group")
        if any(
            r["auth_fp"]
            or r["alert_fp"] > 3
            or r["fp"] > 23
            or r["tp"] / r["positive"] < floor[r["seed"]]
            for r in rows
        ):
            continue
        # Primary objective: average smishing recall. Break ties on weakest seed,
        # fewer alert/public false positives, and smaller updates.
        key = (
            sum(r["dev_tp"] for r in rows),
            min(r["dev_tp"] for r in rows),
            -sum(r["alert_fp"] for r in rows),
            -sum(r["fp"] for r in rows),
            -steps,
            -cfg.rank,
        )
        candidates.append(
            (
                key,
                {
                    "config": config_dict(cfg),
                    "steps": steps,
                    "dev_recall": mean(r["dev_tp"] / r["dev_n"] for r in rows),
                },
            )
        )
    if not candidates:
        raise ValueError("No candidate passed validation")
    return max(candidates, key=lambda pair: pair[0])[1] | {"eligible": len(candidates)}


def run():
    torch.set_num_threads(2)
    print(torch.cuda.get_device_name(), flush=True)
    LAB.mkdir(exist_ok=True)
    feedback, replay, val, cal, dev, *_ = split_public()
    print(
        "feedback, replay, val, calibration, dev",
        *(len(x) for x in (feedback, replay, val, cal, dev)),
        flush=True,
    )
    runs = []
    for seed in SEEDS:
        base, ck = load(f"tiny_{seed}", "cuda")
        score = Scorer(
            [r.text for r in val] + [normalize(t)[0] for _, t in cal + dev],
            ck["alphabet"],
        )
        x, y = batch(feedback + replay, ck["alphabet"])
        baseline = validate(score(base), val, cal)
        print(seed, baseline, flush=True)
        runs.append({"family": "base", "seed": seed, **baseline})
        for i, cfg in enumerate(grids()):
            for step, adapted in updates(
                base, cfg, seed, len(feedback), x, y, max(STEPS)
            ):
                result = validate(score(adapted), val, cal)
                runs.append(
                    {
                        "family": "lora" if cfg.rank else "head",
                        "config": config_dict(cfg),
                        "steps": step,
                        "seed": seed,
                        **result,
                    }
                )
            if i % 5 == 4:
                print(seed, i + 1, "training paths", flush=True)
        dump(LAB / f"dev_{seed}.json", [r for r in runs if r["seed"] == seed])
    winners = {family: pick(runs, family) for family in ("head", "lora")}
    print(winners, flush=True)
    dump(ROOT / "reports/lora_search.json", {"winners": winners, "runs": runs})
    dump(
        LAB / "locked.json",
        {"winners": winners, "base": {str(s): base_hash(s) for s in SEEDS}},
    )


if __name__ == "__main__":
    run()
