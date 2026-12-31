"""Regression checks after fitting. No private inputs or selection on test scores."""

import itertools
import random
import re
import time

import numpy as np
import torch

from base.augment import augment
from base.data import Sample
from base.eval_v21 import challenge
from base.model import normalize
from base.notifications import prepare
from base.predict import load_model
from base.train import metrics

from .common import ROOT, SEEDS, dump
from .distill import load_student
from .lora import Scorer
from .personal import tokens
from .plm import Matrix, restore, tokenizer, verify


def perturb(text):
    # One inserted dot after every pair in each Hangul run. Do not change placeholders.
    return re.sub(r"([가-힣]{2})(?=[가-힣])", r"\1.", text)[:512]


def public_sets():
    parts, train, cal, normal, cards = prepare()
    previous = list(itertools.chain.from_iterable(parts.values())) + augment(
        parts["train"]
    )
    previous.extend(
        Sample("external", normalize(t)[0], 0) for _, t in train + cal + normal + cards
    )
    positive = challenge(previous)
    assert (len(normal), len(positive)) == (118, 1007)
    return parts["test"], normal, positive


def evaluate(test, normal, positive, scores, cut):
    n = len(test)
    original = metrics(test, scores[:n], cut)
    m = len(normal)
    alerts = scores[n : n + m]
    external = scores[n + m : n + m + len(positive)]
    dotted = scores[n + m + len(positive) :]
    assert len(dotted) == len(positive)
    return {
        "public": original,
        "english_tp": sum(
            r.source == "sms.zip" and r.label == 1 and z > cut
            for r, z in zip(test, scores[:n], strict=True)
        ),
        "notification_fp": sum(z > cut for z in alerts),
        "auth_fp": sum(
            k == "auth" and z > cut for (k, _), z in zip(normal, alerts, strict=True)
        ),
        "smishing_tp": sum(z > cut for z in external),
        "dotted_tp": sum(z > cut for z in dotted),
        "dotted_lost": sum(a > cut >= b for a, b in zip(external, dotted, strict=True)),
        "dotted_new": sum(b > cut >= a for a, b in zip(external, dotted, strict=True)),
    }


@torch.inference_mode()
def time_cpu(model, texts, tok):
    model.cpu().eval()
    batch = random.Random(2718).sample(texts, 400)
    if tok:
        ids = Matrix(batch, tok, "cpu")
        xs = [ids.ids[i : i + 1, :k] for i, k in enumerate(ids.lengths)]
    else:
        xs = [tokens([t], model.alphabet, "cpu") for t in batch]
    durations = []
    for x in xs:
        start = time.perf_counter_ns()
        model(x)
        durations.append((time.perf_counter_ns() - start) / 1e6)
    return np.percentile(durations[100:], [50, 95]).tolist()


def run():
    torch.set_num_threads(1)
    verify()
    test, normal, positive = public_sets()
    original = [normalize(t)[0] for _, t in positive]
    dots = [perturb(t) for t in original]
    texts = (
        [r.text for r in test] + [normalize(t)[0] for _, t in normal] + original + dots
    )
    tok = tokenizer()
    ids = Matrix(texts, tok)
    cnn, threshold = load_model("v2.1")
    cnn.cuda()
    scorer = Scorer(texts, cnn.alphabet)
    runs = []
    for name in ("v21", "teacher", "control", "kd"):
        for seed in SEEDS[:1] if name == "v21" else SEEDS:
            if name == "teacher":
                model, cut = restore(seed, "cuda")
                scores = ids.score(model).tolist()
            else:
                model, cut = (
                    (cnn, threshold)
                    if name == "v21"
                    else load_student(name, seed, "cuda")
                )
                assert model.alphabet == cnn.alphabet
                scores = scorer(model)
            result = evaluate(test, normal, positive, scores, cut)
            result.update(name=name, seed=seed, cut=cut)
            if seed == SEEDS[0]:
                result["forward_ms_p50_p95"] = time_cpu(
                    model, texts[: len(test)], tok if name == "teacher" else None
                )
            print(name, seed, result, flush=True)
            runs.append(result)
    dump(
        ROOT / "reports/plm_eval.json",
        {
            "external": len(positive),
            "changed": sum(a != b for a, b in zip(original, dots, strict=True)),
            "alerts": len(normal),
            "auth": sum(k == "auth" for k, _ in normal),
            "runs": runs,
        },
    )


if __name__ == "__main__":
    run()
