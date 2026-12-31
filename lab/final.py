"""Fixed-seed regression checks on previously examined public test sets."""

import functools
import json
import operator
import time

import numpy as np
import torch

from base.augment import augment
from base.data import Sample
from base.eval_v21 import challenge
from base.model import normalize
from base.notifications import prepare, replay
from base.train import metrics

from .classic import matrices, tree
from .common import OUT, ROOT, dump, measure
from .personal import load, tokens


def report(test, normal, scores, cut):
    end = len(test) + len(normal)
    return {
        "public": metrics(test, scores[: len(test)], cut),
        "notification_fp": int(sum(s > cut for s in scores[len(test) : end])),
        "auth_fp": int(
            sum(
                k == "auth" and s > cut
                for (k, _), s in zip(normal, scores[len(test) : end])
            )
        ),
        "smishing_tp": int(sum(s > cut for s in scores[end:])),
        "cut": cut,
    }


def profile(model, x):
    import torch.profiler as p

    with (
        torch.no_grad(),
        p.profile(
            activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.CUDA],
            record_shapes=True,
        ) as trace,
    ):
        for _ in range(10):
            model(x)
        torch.cuda.synchronize()
    trace.export_chrome_trace(str(OUT / "cnn_trace.json"))
    (OUT / "ops.txt").write_text(
        trace.key_averages().table(sort_by="self_cuda_time_total", row_limit=12)
    )


def main():
    torch.set_num_threads(1)
    parts, train, cal, normal, cards = prepare()
    previous = functools.reduce(operator.iadd, parts.values(), []) + augment(
        parts["train"]
    )
    previous.extend(
        Sample("external", normalize(t)[0], 0) for _, t in train + cal + normal + cards
    )
    positive = challenge(previous)
    test = parts["test"]
    texts = [r.text for r in test] + [normalize(t)[0] for _, t in normal + positive]
    assert len(normal) == 118 and len(positive) == 1007
    result = {}
    winner = json.loads((OUT / "optuna.json").read_text())["best"]
    for name in ("reference", f"search{winner}", "tiny"):
        model, ck = load(name + "_2718", "cuda")
        x = tokens(texts, ck["alphabet"], "cuda")
        with torch.no_grad():
            scores = torch.cat([model(b) for b in x.split(128)]).tolist()
            if name.startswith("search"):
                profile(model, x[:32])
            model.cpu()
            times = []
            for row in x[:350].cpu():
                start = time.perf_counter_ns()
                model(row[None, :])
                times.append((time.perf_counter_ns() - start) / 1e6)
        result[name] = report(test, normal, scores, ck["threshold"])
        result[name]["cpu_forward_ms_p50_p95"] = np.percentile(
            times[50:], [50, 95]
        ).tolist()
        print(name, result[name], flush=True)
    rows = parts["train"] + augment(parts["train"]) + replay(train)
    _, _, xt, y, weights, transform = matrices(rows)
    clf = tree(2718)
    clf.fit(xt, y, sample_weight=weights)
    val = parts["validation"]
    val_scores = clf.predict(
        transform([r.text for r in val] + [normalize(t)[0] for _, t in cal])[2],
        output_margin=True,
    ).tolist()
    check = measure(val, cal, val_scores)
    original = json.loads((OUT / "classic.json").read_text())
    assert check == next(
        r["best"] for r in original if r["name"] == "xgb_hybrid" and r["seed"] == 2718
    )
    scores = clf.predict(transform(texts)[2], output_margin=True).tolist()
    result["xgb_hybrid"] = report(test, normal, scores, check["cut"])
    clf.save_model(OUT / "hybrid.ubj")
    print(result["xgb_hybrid"])
    dump(ROOT / "reports" / "regression.json", result)


if __name__ == "__main__":
    main()
