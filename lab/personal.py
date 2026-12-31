"""V4: paired offline simulation. No handset data, no updates to base checkpoints."""

import copy
import functools
import operator
import random
import time

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from base.augment import augment
from base.data import Sample
from base.eval_v21 import challenge
from base.model import normalize
from base.notifications import prepare

from .common import OUT, ROOT, SEEDS, dump, encode
from .models import Projection, build

COUNTS = (5, 10, 30, 50, 100)


def load(name, device="cpu"):
    ck = torch.load(OUT / "runs" / f"{name}.pt", weights_only=True, map_location="cpu")
    model = build(len(ck["alphabet"]) + 4, ck["config"])
    model.load_state_dict(ck["state"])
    return model.eval().to(device), ck


def tokens(texts, alphabet, device):
    ids = {c: i for i, c in enumerate(alphabet, 4)}
    return pad_sequence(
        [torch.tensor(encode(t, ids)) for t in texts], batch_first=True
    ).to(device)


def attach(model, rank):
    model.requires_grad_(False)
    model.head.requires_grad_(True)
    for module in list(model.modules()):
        if isinstance(module, Projection) and rank:
            module.attach(rank)
    return [p for p in model.parameters() if p.requires_grad]


def evaluate(y, pred, auth):
    pos = y.bool()
    return {
        "tp": int((pred & pos).sum()),
        "positive": int(pos.sum()),
        "normal": int((~pos).sum()),
        "fp": int((pred & ~pos).sum()),
        "auth": int(auth.sum()),
        "auth_fp": int((pred & auth).sum()),
    }


def neighbors(ref, target, y, base, cut):
    sims = F.normalize(target) @ F.normalize(ref).T
    weights, ix = sims.topk(min(3, len(ref)), dim=1)
    # Opposite high-similarity examples can override a borderline base logit.
    votes = ((y[ix] * 2 - 1) * weights.clamp_min(0)).mean(1)
    return (base + 2 * votes * (weights[:, 0] > 0.7)) > cut


def simulate(seed, positive, normal, replay):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    core = f"tiny_{seed}"
    model, ck = load(core, "cuda")
    cut = ck["threshold"]
    good = rng.sample(normal, len(normal))
    bad = rng.sample(positive, len(positive))
    feedback = [row for pair in zip(bad[:50], good[:50]) for row in pair]
    test = bad[50:] + good[50:]

    def batch(rows):
        return (
            tokens([normalize(t)[0] for _, t in rows], ck["alphabet"], "cuda"),
            torch.tensor(
                [k == "smishing" for k, _ in rows], device="cuda", dtype=torch.float32
            ),
        )

    x, y = batch(test)
    auth = torch.tensor([k == "auth" for k, _ in test], device="cuda")
    with torch.no_grad():
        h = torch.cat([model.features(t) for t in x.split(128)])
        base = model.head(h).flatten()
    result = [dict(method="frozen", seed=seed, n=0, **evaluate(y, base > cut, auth))]
    for n in COUNTS:
        f, labels = batch(feedback[:n])
        with torch.no_grad():
            pred = neighbors(model.features(f), h, labels, base, cut)
        result.append(dict(method="knn", n=n, seed=seed, **evaluate(y, pred, auth)))
        train, truth = batch(feedback[:n] + replay)
        for rank in (0, 4, 8):
            torch.manual_seed(seed + n)
            adapted = copy.deepcopy(model)
            params = attach(adapted, rank)
            opt = torch.optim.AdamW(params, lr=0.002)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(12):
                opt.zero_grad()
                loss = F.binary_cross_entropy_with_logits(
                    adapted(train), truth, reduction="none"
                )
                (0.5 * loss[:n].mean() + 0.5 * loss[n:].mean()).backward()
                opt.step()
            torch.cuda.synchronize()
            ms = (time.perf_counter() - start) * 1000
            method = f"lora{rank}" if rank else "head"
            # Store trainable deltas/head separately, then verify reloading on the same base.
            file = OUT / f"{core}_{method}_{n}.pt"
            delta = {
                k: v.detach().cpu()
                for k, v in adapted.named_parameters()
                if v.requires_grad
            }
            torch.save({"base": core, "rank": rank, "weights": delta}, file)
            restored = copy.deepcopy(model)
            attach(restored, rank)
            saved = torch.load(file, weights_only=True, map_location="cpu")
            restored.load_state_dict(saved["weights"], strict=False)
            with torch.no_grad():
                torch.testing.assert_close(restored(f), adapted(f))
                scores = torch.cat([restored(t) for t in x.split(128)])
            result.append(
                dict(
                    method=method,
                    n=n,
                    seed=seed,
                    update_ms=round(ms, 2),
                    trainable=sum(p.numel() for p in params),
                    **evaluate(y, scores > cut, auth),
                )
            )
    return result


def main():
    torch.set_num_threads(2)
    parts, train, cal, normal, cards = prepare()
    previous = functools.reduce(operator.iadd, parts.values(), []) + augment(
        parts["train"]
    )
    previous.extend(
        Sample("external", normalize(t)[0], 0) for _, t in train + cal + normal + cards
    )
    positive = challenge(previous)
    assert (len(normal), len(positive)) == (118, 1007)
    rng = random.Random(77)
    replay = [
        ("smishing" if label else "normal", t)
        for label in (0, 1)
        for t in rng.sample([r.text for r in parts["train"] if r.label == label], 16)
    ]
    results = []
    for seed in SEEDS:
        results += simulate(seed, positive, normal, replay)
        print(seed, results[-1], flush=True)
    dump(OUT / "personal.json", results)
    dump(ROOT / "reports" / "personal.json", results)


if __name__ == "__main__":
    main()
