"""Paired regression after locking the V4.1 recipe. Never choose a recipe here."""

import json
from dataclasses import asdict
from statistics import mean

import torch

from base.model import normalize
from base.predict import load_model

from .common import ROOT, SEEDS, dump
from .lora import (
    BUDGETS,
    LAB,
    Recipe,
    Scorer,
    base_hash,
    batch,
    config_dict,
    split_public,
    updates,
    validate,
)
from .lora_hard import mine
from .personal import load, neighbors
from .predict import restore


def counts(rows, y, pred):
    n = len(rows)
    assert len(y) == len(pred) and len(y) > n
    auth = torch.tensor([k == "auth" for k, _ in rows])
    external = y[:n]
    public = y[n:]
    return {
        "tp": int((pred[:n] & external).sum()),
        "positive": int(external.sum()),
        "fp": int((pred[:n] & ~external).sum()),
        "normal": int((~external).sum()),
        "auth": int(auth.sum()),
        "auth_fp": int((auth & pred[:n]).sum()),
        "public_tp": int((pred[n:] & public).sum()),
        "public_fp": int((pred[n:] & ~public).sum()),
    }


def summarize(results):
    table = []
    for name, n in dict.fromkeys((r["name"], r["n"]) for r in results):
        rows = [r for r in results if r["name"] == name and r["n"] == n]
        ratios = [r["tp"] / r["positive"] for r in rows]
        table.append(
            {
                "name": name,
                "n": n,
                "recall": mean(ratios),
                "min_recall": min(ratios),
                **{
                    key: sum(r[key] for r in rows)
                    for key in ("fp", "normal", "auth_fp", "auth")
                },
                **{
                    key: mean(r[key] for r in rows)
                    for key in ("public_tp", "public_fp")
                },
            }
        )
    return table


def save_checked(model, cfg, seed, n, steps, cut, probe):
    weights = {
        k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad
    }
    path = LAB / f"tiny_{seed}_{n}.pt"
    torch.save(
        {
            "config": asdict(cfg),
            "weights": weights,
            "cut": cut,
            "steps": steps,
            "base_sha256": base_hash(seed),
            "feedback_count": n,
        },
        path,
    )
    restored, ck = restore("tiny", seed, "lora41", n)
    assert ck["threshold"] == cut
    with torch.no_grad():
        torch.testing.assert_close(
            model(probe).cpu(), restored(probe.cpu()), atol=1e-4, rtol=1e-4
        )
    return {
        "trainable": sum(v.numel() for v in weights.values()),
        "bytes": path.stat().st_size,
    }


def run():
    torch.set_num_threads(2)
    print(torch.cuda.get_device_name(), flush=True)
    lock = json.loads((LAB / "final.json").read_text())
    record = json.loads((ROOT / "reports/lora_search.json").read_text())
    extra = json.loads((ROOT / "reports/lora_hard.json").read_text())
    assert lock["winners"] == extra["winners"]
    record["runs"].extend(extra["runs"])
    winners = lock["winners"]
    recipes = {
        "old4": (Recipe(4, 0.002, True, 0.5), 12),
        "old8": (Recipe(8, 0.002, True, 0.5), 12),
    }
    for key, entry in winners.items():
        recipes[key] = (Recipe(**entry["config"]), entry["steps"])
    if (
        winners["lora"] != record["winners"]["lora"]
        and winners["lora"]["config"] != record["winners"]["lora"]["config"]
    ):
        first = record["winners"]["lora"]
        recipes["first"] = (Recipe(**first["config"]), first["steps"])
    main_cfg, steps = recipes["lora"]
    if main_cfg.head:
        recipes["matched"] = (
            Recipe(0, main_cfg.lr, True, main_cfg.feedback, main_cfg.hard),
            steps,
        )
    feedback, replay, val, cal, dev, test, public, training, alerts = split_public()
    texts = [normalize(t)[0] for _, t in test] + [r.text for r in public]
    y = torch.tensor(
        [k == "smishing" for k, _ in test] + [bool(r.label) for r in public]
    )
    results = []
    cnn, cut = load_model("v2.1")
    cnn_scores = torch.tensor(Scorer(texts, cnn.alphabet)(cnn.cuda()))
    results.append(
        {
            "name": "cnn_v21",
            "seed": 2718,
            "n": 0,
            "cut": cut,
            **counts(test, y, cnn_scores > cut),
        }
    )
    for seed in SEEDS:
        assert lock["base"][str(seed)] == base_hash(seed)
        base, ck = load(f"tiny_{seed}", "cuda")
        initial = ck["threshold"]
        alphabet = ck["alphabet"]
        check = Scorer(
            [r.text for r in val] + [normalize(t)[0] for _, t in cal + dev], alphabet
        )
        score = Scorer(texts, alphabet)
        base_scores = torch.tensor(score(base))
        results.append(
            {
                "name": "frozen",
                "n": 0,
                "seed": seed,
                "cut": initial,
                **counts(test, y, base_scores > initial),
            }
        )
        with torch.no_grad():
            features = torch.cat([base.features(t) for t in score.batches])[
                score.inverse
            ]
        hard = (
            mine(base, ck, training, alerts)
            if any(cfg.hard for cfg, _ in recipes.values())
            else []
        )
        for n in BUDGETS:
            x, labels = batch(feedback[:n] + replay, alphabet)
            with torch.no_grad():
                voted = neighbors(
                    base.features(x[:n]),
                    features,
                    labels[:n],
                    base_scores.cuda(),
                    initial,
                )
            results.append(
                {"name": "knn", "seed": seed, "n": n, **counts(test, y, voted.cpu())}
            )
            enhanced = batch(feedback[:n] + replay + hard, alphabet) if hard else None
            for method, (cfg, steps) in recipes.items():
                features_train, labels_train = enhanced if cfg.hard else (x, labels)
                for step, model in updates(
                    base, cfg, seed, n, features_train, labels_train, steps
                ):
                    if step != steps:
                        continue
                    v = check(model)
                    m = validate(v, val, cal)
                    if n == 100:
                        expected = next(
                            r
                            for r in record["runs"]
                            if r["seed"] == seed
                            and r.get("config") == config_dict(cfg)
                            and r["steps"] == steps
                        )
                        assert all(
                            m[k] == expected[k]
                            for k in ("tp", "fp", "auth_fp", "alert_fp", "dev_tp")
                        )
                    cuts = {"fixed": initial, "cal": m["cut"]}
                    if method == "lora":
                        cuts["strict"] = max(
                            m["cut"], max(v[len(val) : len(val) + len(cal)])
                        )
                        size = save_checked(model, cfg, seed, n, steps, m["cut"], x[:6])
                    else:
                        size = {}
                    z = torch.tensor(score(model))
                    for mode, cut in cuts.items():
                        results.append(
                            {
                                "name": method + "_" + mode,
                                "seed": seed,
                                "n": n,
                                "cut": cut,
                                **size,
                                **counts(test, y, z > cut),
                            }
                        )
        print("paired checks complete", seed, flush=True)
    summary = summarize(results)
    for row in summary:
        if row["n"] in (0, 100):
            print(row, flush=True)
    dump(
        ROOT / "reports/lora_eval.json",
        {"winners": winners, "summary": summary, "runs": results},
    )


if __name__ == "__main__":
    run()
