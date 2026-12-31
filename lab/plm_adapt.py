"""KoELECTRA personalization. Opt in separately to the locked V4.2 local split."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import torch
from torch.nn import functional as F

from base.model import compact, normalize
from base.predict import load_model

from .common import ROOT, SEEDS, dump, measure
from .distill import load_student
from .lora import Recipe, Scorer, configure, split_public, updates
from .missed import LOCAL, cohort, count
from .models import Projection
from .plm import PATH, Matrix, restore, tokenizer, verify

N = 31
LR = 0.0005
STEPS = 12
WEIGHT = 0.85
ADAPTED = LOCAL / "koelectra"


def projections(model):
    # Reuse the existing unscaled low-rank implementation on the final four layers.
    for block in model.encoder.encoder.layer[-4:]:
        attn = block.attention.self
        for key in ("query", "value"):
            old = getattr(attn, key)
            new = Projection(old.in_features, old.out_features).to(old.weight.device)
            new.load_state_dict(old.state_dict())
            setattr(attn, key, new)
    return model.eval()


def support(model, tok, training, alerts, replay, cut):
    texts = [r.text for r in training] + [normalize(t)[0] for _, t in alerts]
    scores = Matrix(texts, tok).score(model).tolist()
    selected = list(replay)
    for label in (0, 1):
        ix = [i for i, r in enumerate(training) if r.label == label]
        ix.sort(key=lambda i: abs(scores[i] - cut))
        selected.extend(("smishing" if label else "normal", texts[i]) for i in ix[:32])
    ix = sorted(range(len(alerts)), key=lambda i: -scores[len(training) + i])
    selected.extend(alerts[i] for i in ix[:32])
    assert len(selected) == 128
    return selected


def fit(base, tok, seed, rank, examples, negatives, extra):
    assert len(examples) == len(negatives) == N
    texts = examples + negatives + [normalize(t)[0] for _, t in extra]
    x = Matrix(texts, tok).ids
    y = torch.tensor(
        [1.0] * N + [0.0] * N + [float(k == "smishing") for k, _ in extra],
        device="cuda",
    )
    cfg = Recipe(rank, LR, True, WEIGHT, True)
    for step, m in updates(base, cfg, seed, 2 * N, x, y, STEPS):
        if step == STEPS:
            p = [v for v in m.parameters() if v.requires_grad]
            if sum(v.numel() for v in p) != 257 + 8 * 512 * rank or not all(
                v.grad is not None and v.grad.is_cuda for v in p
            ):
                raise ValueError("Unexpected trainable layers")
            return m
    raise ValueError("Check step schedule")


@torch.inference_mode()
def representations(model, matrix):
    # Token mean at layer 6; ignore padding, CLS and SEP.
    result = []
    for x in matrix.ids.split(96):
        x = x[:, : int(x.ne(0).sum(1).max())]
        out = model.encoder(
            input_ids=x, attention_mask=x.ne(0).long(), output_hidden_states=True
        )
        mask = (x.ne(0) & x.ne(2) & x.ne(3)).unsqueeze(-1)
        z = out.hidden_states[6]
        result.append((z * mask).sum(1) / mask.sum(1).clamp_min(1))
    return F.normalize(torch.cat(result))


def direction(features):
    if len(features) != 2 * N:
        raise ValueError("Expected balanced feedback")
    pos, neg = features.chunk(2)
    center = features.mean(0)
    axis = F.normalize(pos.mean(0) - neg.mean(0), dim=0)
    return center, axis


def margin(x, center, axis):
    return F.normalize(x - center) @ axis


def assess(values, val, cal, dev_size):
    z = values.tolist()
    m = measure(val, cal, z[:-dev_size])
    return {"dev_tp": sum(v > m["cut"] for v in z[-dev_size:]), **m}


def pick(rows):
    eligible = []
    for scale in (0, 1, 2, 4, 8):
        group = [r for r in rows if r["scale"] == scale]
        if sorted(r["seed"] for r in group) != sorted(SEEDS):
            raise ValueError("Incomplete seed set")
        if all(
            r["recall"] >= r["baseline_recall"] - 0.02
            and r["auth_fp"] == 0
            and r["alert_fp"] <= 3
            and r["fp"] <= 23
            for r in group
        ):
            eligible.append((sum(r["dev_tp"] for r in group), -scale))
    return -max(eligible)[1]


def select_scale(part, tok):
    feedback, _, val, cal, dev, *_ = part
    held = Matrix([r.text for r in val] + [normalize(t)[0] for _, t in cal + dev], tok)
    paired = Matrix(
        [
            normalize(t)[0]
            for c in [True, False]
            for k, t in [p for p in feedback if (p[0] == "smishing") == c][:N]
        ],
        tok,
    )
    rows = []
    for seed in SEEDS:
        model, _ = restore(seed, "cuda")
        base = held.score(model)
        reference = assess(base, val, cal, len(dev))["recall"]
        adjustment = margin(
            representations(model, held), *direction(representations(model, paired))
        )
        for scale in (0, 1, 2, 4, 8):
            rows.append(
                {
                    "seed": seed,
                    "scale": scale,
                    "baseline_recall": reference,
                    **assess(base + scale * adjustment, val, cal, len(dev)),
                }
            )
    return {"scale": pick(rows), "trials": rows}


def store_local(model, seed, cut, probe):
    path = ADAPTED / f"lora_{seed}.pt"
    digest = sha256((PATH / f"teacher_{seed}.pt").read_bytes()).hexdigest()
    weights = {
        k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad
    }
    torch.save(
        {"teacher": digest, "cut": cut, "weights": weights, "rank": 8, "layers": 4},
        path,
    )
    loaded, restored_cut = load_local(seed)
    assert restored_cut == cut
    with torch.inference_mode():
        torch.testing.assert_close(
            loaded(probe.cpu()), model(probe).cpu(), atol=2e-4, rtol=2e-4
        )


def load_local(seed):
    ck = torch.load(ADAPTED / f"lora_{seed}.pt", weights_only=True, map_location="cpu")
    if (
        ck["teacher"] != sha256((PATH / f"teacher_{seed}.pt").read_bytes()).hexdigest()
        or ck["layers"] != 4
    ):
        raise ValueError("Teacher version mismatch")
    model = projections(restore(seed)[0])
    configure(model, Recipe(ck["rank"], LR, True, WEIGHT, True))
    if {k for k, p in model.named_parameters() if p.requires_grad} != set(
        ck["weights"]
    ):
        raise ValueError("Adapter version mismatch")
    model.load_state_dict(ck["weights"], strict=False)
    return model.eval(), ck["cut"]


def experiment(part, tok, scale, private_path=None):
    feedback, replay, val, cal, _, ext, test, training, alerts = part
    public = [normalize(t)[0] for k, t in feedback if k == "smishing"][:N]
    negatives = [normalize(t)[0] for k, t in feedback if k != "smishing"][:N]
    normal = [(k, t) for k, t in ext if k != "smishing"]
    external = [normalize(t)[0] for k, t in ext if k == "smishing"]
    targets = [normalize(t)[0] for _, t in normal] + [r.text for r in test] + external
    if private_path:
        plan, train, held, near = cohort(private_path)
        if plan != json.loads((LOCAL / "split.json").read_text()):
            raise ValueError("Partition changed. Refusing to train")
        ADAPTED.mkdir(mode=0o700, exist_ok=True)
        flags = [f for _, f in held]
        validation = [t for t, _ in held]
        targets = train + validation + [compact(t) for t in validation] + targets
    guard = Matrix([r.text for r in val] + [normalize(t)[0] for _, t in cal], tok)
    query = Matrix(targets, tok)
    results = []

    def record(seed, name, values, cut, prior):
        z = values.tolist()
        if private_path:
            metrics = count(z, cut, prior, near, flags, normal, test, external)
        else:
            metrics = count([0.0] * N + z, cut, [], [], [], normal, test, external)
            for k in ("train_tp", "tp", "review", "new", "lost", "similar_tp"):
                del metrics[k]
        results.append({"seed": seed, "name": name, **metrics})

    for seed in SEEDS:
        model, initial = restore(seed, "cuda")
        model = projections(model)
        logs = query.score(model)
        original = guard.score(model)
        prior = (logs[N : N + 10] > initial).tolist() if private_path else []
        record(seed, "base", logs, initial, prior)
        emb = representations(model, query)
        valid_emb = representations(model, guard)
        extra = support(model, tok, training, alerts, replay, initial)
        sources = [("public", public)]
        if private_path:
            sources.append(("personal", train))
        for source, examples in sources:
            pairs = Matrix(examples + negatives, tok)
            center, axis = direction(representations(model, pairs))
            if scale:
                calibration = original + scale * margin(valid_emb, center, axis)
                threshold = measure(val, cal, calibration.tolist())["cut"]
                record(
                    seed,
                    source + "_proto",
                    logs + scale * margin(emb, center, axis),
                    threshold,
                    prior,
                )
            for rank, label in [(0, "head"), (8, "lora")]:
                adapted = fit(model, tok, seed, rank, examples, negatives, extra)
                threshold = measure(val, cal, guard.score(adapted).tolist())["cut"]
                scores = query.score(adapted)
                record(seed, source + "_" + label, scores, threshold, prior)
                if source == "personal" and rank:
                    store_local(adapted, seed, threshold, pairs.ids[:8])
        if private_path:
            cnn = Scorer(targets, load_model("v2.1")[0].alphabet)
            for variant in ("control", "kd", "v21"):
                if variant == "v21" and seed != SEEDS[0]:
                    continue
                net, cut = (
                    load_model("v2.1")
                    if variant == "v21"
                    else load_student(variant, seed)
                )
                scores = torch.tensor(cnn(net.cuda()))
                record(seed, variant, scores, cut, (scores[N : N + 10] > cut).tolist())
        print("paired comparisons", seed, flush=True)
    return results


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmed-spam", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    print(torch.cuda.get_device_name(), flush=True)
    verify()
    tok = tokenizer()
    part = split_public()
    report = ROOT / "reports/plm_adapt.json"
    if args.confirmed_spam:
        frozen = json.loads(report.read_text())
        scale = frozen["scale"]
        if pick(frozen["trials"]) != scale:
            raise ValueError("Wrong public selection")
        results = experiment(part, tok, scale, args.confirmed_spam)
        dump(ADAPTED / "aggregate.json", results)
    else:
        config = select_scale(part, tok)
        print("locked public prototype scale", config["scale"], flush=True)
        rows = experiment(part, tok, config["scale"])
        dump(report, {**config, "runs": rows})


if __name__ == "__main__":
    run()
