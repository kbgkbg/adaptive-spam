"""Local-only, grouped holdout of confirmed V1 pass-through spam. Never print SMS."""

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from base.data import Sample, clusters
from base.model import compact, encode, normalize, pack
from base.predict import classify, load_model
from base.train import threshold
from base.v21 import calibrate

from .common import ROOT, SEEDS, dump
from .lora import Recipe, base_hash, configure, split_public, updates
from .lora_hard import mine
from .models import Projection
from .personal import load, tokens

LOCAL = ROOT / "private" / "missed-lora"
SPLIT_SEED = 2718
BUDGETS = (5, 10, 20, 30, 31)
RANK = 8
STEPS = 32


def similarity(a, b):
    return max(
        SequenceMatcher(None, x, y, autojunk=False).ratio() for x, y in ((a, b), (b, a))
    )


def components(texts):
    # Connected components of the original detector plus whole-string similarity.
    keys = [compact(t) for t in texts]
    labels = clusters([Sample("local", t, 1) for t in texts])
    for i, key in enumerate(keys):
        for j in range(i):
            if labels[i] != labels[j] and similarity(key, keys[j]) >= 0.70:
                src, dst = labels[j], labels[i]
                labels = [dst if g == src else g for g in labels]
    by_group = defaultdict(list)
    for i, g in enumerate(labels):
        by_group[g].append(i)
    return list(by_group.values())


def grouped(texts, nval, seed):
    keys = [compact(t) for t in texts]
    order = components(texts)
    rng = random.Random(seed)
    rng.shuffle(order)
    possible = {0: ()}
    for group in order:
        for count, ids in list(possible.items()):
            if count + len(group) <= nval:
                possible.setdefault(count + len(group), ids + tuple(group))
    if nval not in possible:
        raise ValueError("Cannot split without breaking a template group")
    val = list(possible[nval])
    train = [i for i in range(len(texts)) if i not in val]
    rng.shuffle(train)
    near = [max(similarity(keys[i], keys[j]) for j in train) for i in val]
    assert max(near) < 0.70
    return train, val, len(order), near


def cohort(path):
    try:
        messages = json.loads(path.read_text(encoding="utf-8-sig"))["messages"]
        bodies = [r["body"] for r in messages]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Expected confirmed SMS bodies") from exc
    if len(bodies) != 87 or not all(
        isinstance(t, str) and compact(normalize(t)[0]) for t in bodies
    ):
        raise ValueError("Expected 87 nonempty confirmed spam examples")
    original, cut = load_model("v1")
    actions = [classify(original, cut, t)["action"] for t in bodies]
    if Counter(actions) != {"allow": 41, "review": 10, "spam": 36}:
        raise ValueError("Source differs from the historical V1 cohort")
    selected = [i for i, a in enumerate(actions) if a == "allow"]
    normalized = [normalize(bodies[i]) for i in selected]
    train, val, groups, near = grouped([t for t, _ in normalized], 10, SPLIT_SEED)
    plan = {
        "seed": SPLIT_SEED,
        "groups": groups,
        "train": [selected[i] for i in train],
        "validation": [selected[i] for i in val],
    }
    return plan, [normalized[i][0] for i in train], [normalized[i] for i in val], near


class Bag(nn.Module):
    """V1 with the exact same encoder weights and support for a 48 -> 128 update."""

    def __init__(self, m):
        super().__init__()
        self.embedding = m.embedding
        self.encoder = m.encoder
        layer = Projection(48, 128)
        layer.load_state_dict(self.encoder[0].state_dict())
        self.encoder[0] = layer
        self.head = m.head

    def features(self, x):
        return self.encoder(self.embedding(*x))

    def forward(self, x):
        return self.head(self.features(x)).flatten()


def prepare_base(kind, seed, device):
    if kind == "v1":
        model, cut = load_model("v1")
        base = Bag(model).eval().to(device)

        def inputs(texts):
            return tuple(x.to(device) for x in pack([encode(t) for t in texts]))

        ver = sha256((ROOT / "artifacts/base.pt").read_bytes()).hexdigest()
    elif kind == "tiny":
        base, ck = load(f"tiny_{seed}", device)
        cut = ck["threshold"]

        def inputs(texts):
            return tokens(texts, ck["alphabet"], device)

        ver = base_hash(seed)
    else:
        raise ValueError("Unknown base")
    return base, inputs, cut, ver


class Scores:
    def __init__(self, texts, inputs):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        self.rev = torch.tensor(order).argsort()
        self.batches = [
            inputs([texts[i] for i in order[k : k + 128]])
            for k in range(0, len(order), 128)
        ]

    @torch.inference_mode()
    def __call__(self, m, ref=None):
        values = []
        for x in self.batches:
            h = m.features(x)
            z = m.head(h).flatten()
            if ref is not None:
                vectors, y = ref
                w, ix = (F.normalize(h) @ vectors.T).topk(3, dim=1)
                z = z + 2 * (w.clamp_min(0) * (2 * y[ix] - 1)).mean(1) * (w[:, 0] > 0.7)
            values.append(z.cpu())
        result = torch.cat(values)[self.rev]
        if not torch.isfinite(result).all():
            raise ValueError("Invalid score")
        return result.tolist()


def reload_private(kind, seed, device="cpu", *, tuned=False):
    base, inputs, _, ver = prepare_base(kind, seed, device)
    prefix = "cv_" if tuned else ""
    ck = torch.load(
        LOCAL / f"{prefix}{kind}_{seed}.pt", map_location="cpu", weights_only=True
    )
    if (ck["base"], ck["seed"], ck["version"]) != (kind, seed, ver):
        raise ValueError("Wrong adapter version")
    configure(base, Recipe(**ck["recipe"]))
    if set(ck["weights"]) != {k for k, p in base.named_parameters() if p.requires_grad}:
        raise ValueError("Unexpected state")
    base.load_state_dict(ck["weights"], strict=False)
    return base.eval(), inputs, ck["cut"]


def count(scores, cut, prior, near, flags, normal, public, external):
    # [train, private validation, compact validation, alerts, public, external]
    pred = [s > cut for s in scores]
    n = len(flags)
    tr = pred[:31]
    val = pred[31 : 31 + n]
    folds = pred[31 + n : 31 + 2 * n]
    i = 31 + 2 * n
    return {
        "cut": cut,
        "train_tp": sum(tr),
        "tp": sum(val),
        "review": sum(
            f and not a and b for f, a, b in zip(flags, val, folds, strict=True)
        ),
        "new": sum(a and not b for a, b in zip(val, prior, strict=True)),
        "lost": sum(b and not a for a, b in zip(val, prior, strict=True)),
        "similar_tp": sum(a and r >= 0.45 for a, r in zip(val, near, strict=True)),
        **public_counts(pred[i:], normal, public, external),
    }


def public_counts(pred, normal, public, external):
    """Shared tail of the public and opt-in personal evaluation sets."""
    i = len(normal)
    alerts = pred[:i]
    test = pred[i : i + len(public)]
    tail = pred[i + len(public) :]
    if len(tail) != len(external):
        raise ValueError("Wrong external sample count")
    return {
        "alert_fp": sum(alerts),
        "auth_fp": sum(
            a and row[0] == "auth" for a, row in zip(alerts, normal, strict=True)
        ),
        "public_tp": sum(a and r.label == 1 for a, r in zip(test, public, strict=True)),
        "public_fp": sum(a and r.label == 0 for a, r in zip(test, public, strict=True)),
        "external_tp": sum(tail),
    }


def support_rows(kind, seed, base, inputs, initial, training, alerts, replay):
    if kind == "tiny":
        hard = mine(
            base,
            {
                "alphabet": torch.load(
                    ROOT / "artifacts/lab/runs" / f"tiny_{seed}.pt",
                    map_location="cpu",
                    weights_only=True,
                )["alphabet"],
                "threshold": initial,
            },
            training,
            alerts,
        )
    else:
        pool = [r.text for r in training] + [normalize(t)[0] for _, t in alerts]
        margins = Scores(pool, inputs)(base)
        hard = []
        for label in (0, 1):
            ids = [i for i, r in enumerate(training) if r.label == label]
            ids.sort(key=lambda i: abs(margins[i] - initial))
            hard.extend(
                ("smishing" if label else "normal", training[i].text) for i in ids[:32]
            )
        hard.extend(
            alerts[i]
            for i in sorted(
                range(len(alerts)), key=lambda i: -margins[len(training) + i]
            )[:32]
        )
    support = replay + hard
    rx = [normalize(t)[0] for _, t in support]
    ry = [float(k == "smishing") for k, _ in support]

    return rx, ry


def run(path):
    os.umask(0o077)
    torch.set_num_threads(2)
    print("GPU", torch.cuda.get_device_name(), flush=True)
    plan, train, held, near = cohort(path)
    LOCAL.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (LOCAL / "split.json").exists() and json.loads(
        (LOCAL / "split.json").read_text()
    ) != plan:
        raise ValueError("Do not overwrite a different partition")
    dump(LOCAL / "split.json", plan)
    print("Grouped split", plan["groups"], len(train), len(held), flush=True)
    feedback, replay, val, cal, _, ext, public, training, alerts = split_public()
    # Same public negatives and replacement positives for all adapters.
    controls = [normalize(t)[0] for k, t in feedback if k == "smishing"][:31]
    negatives = [normalize(t)[0] for k, t in feedback if k != "smishing"][:31]
    normal = [(k, t) for k, t in ext if k != "smishing"]
    external = [normalize(t)[0] for k, t in ext if k == "smishing"]
    assert len(normal) == 68 and len(external) == 807
    private = [t for t, _ in held]
    public_keys = {compact(r.text) for r in training + val + public}
    public_keys.update(
        compact(normalize(t)[0]) for _, t in feedback + alerts + cal + ext
    )
    if set(map(compact, train + private)) & public_keys:
        raise ValueError("Exact overlap with public data")
    guard = [r.text for r in val] + [normalize(t)[0] for _, t in cal]
    check = (
        train
        + private
        + [compact(t) for t in private]
        + [normalize(t)[0] for _, t in normal]
        + [r.text for r in public]
        + external
    )
    flags = [flag for _, flag in held]
    out = {
        "groups": plan["groups"],
        "train": len(train),
        "validation": len(held),
        "similar": sum(x >= 0.45 for x in near),
        "alerts": len(normal),
        "auth": sum(k == "auth" for k, _ in normal),
        "external": len(external),
        "runs": [],
    }

    def run_one(kind, seed):
        base, inputs, initial, version = prepare_base(kind, seed, "cuda")
        calibrator = Scores(guard, inputs)
        evaluation = Scores(check, inputs)
        original = evaluation(base)
        prior = [v > initial for v in original[31:41]]
        if kind == "v1":
            assert not any(prior)
        rx, ry = support_rows(
            kind, seed, base, inputs, initial, training, alerts, replay
        )

        def record(name, n, model, ref=None):
            control = calibrator(model, ref)
            native = threshold(val, control[: len(val)])
            safe = calibrate(native, cal, control[len(val) :])
            cuts = {
                "fixed": initial,
                "native": native if kind == "v1" else safe,
                "safe": safe,
            }
            if name in ("base", "knn"):
                cuts["native"] = initial
            scores = evaluation(model, ref)
            for mode, cut in cuts.items():
                metrics = count(
                    scores, cut, prior, near, flags, normal, public, external
                )
                out["runs"].append(
                    {
                        "kind": kind,
                        "seed": seed,
                        "name": name,
                        "n": n,
                        "mode": mode,
                        **metrics,
                    }
                )
            return cuts["native"]

        record("base", 0, base)
        for n in BUDGETS:
            labels = [1.0] * n + [0.0] * n
            with torch.no_grad():
                refs = F.normalize(base.features(inputs(train[:n] + negatives[:n])))
            record("knn", n, base, (refs, torch.tensor(labels, device="cuda")))
            for name, pos, rank in [
                ("public", controls, RANK),
                ("head", train, 0),
                ("personal", train, RANK),
            ]:
                cfg = Recipe(rank, 0.0005, True, 0.5, True)
                x = inputs(pos[:n] + negatives[:n] + rx)
                y = torch.tensor(labels + ry, device="cuda")
                for step, model in updates(base, cfg, seed, 2 * n, x, y, STEPS):
                    if step != STEPS:
                        continue
                    params = {
                        k: p for k, p in model.named_parameters() if p.requires_grad
                    }
                    assert all(
                        p.grad is not None
                        and p.grad.is_cuda
                        and p.grad.isfinite().all()
                        for p in params.values()
                    )
                    cut = record(name, n, model)
                    if n == 31 and name == "personal":
                        state = {
                            "base": kind,
                            "seed": seed,
                            "version": version,
                            "cut": cut,
                            "recipe": vars(cfg),
                            "weights": {k: p.detach().cpu() for k, p in params.items()},
                        }
                        torch.save(state, LOCAL / f"{kind}_{seed}.pt")
                        restored, encode_cpu, target = reload_private(kind, seed)
                        assert target == cut
                        with torch.no_grad():
                            torch.testing.assert_close(
                                model(inputs(train)).cpu(),
                                restored(encode_cpu(train)),
                                atol=1e-4,
                                rtol=1e-4,
                            )
        print("Completed", kind, seed, flush=True)

    for kind in ("v1", "tiny"):
        for seed in SEEDS:
            run_one(kind, seed)
    dump(LOCAL / "aggregate.json", out)
    print("Aggregate comparisons", len(out["runs"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("confirmed_spam", type=Path)
    run(p.parse_args().confirmed_spam)
