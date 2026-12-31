"""Paired evaluation of fixed FP32 checkpoints. No optimizer or threshold fitting."""

import torch

from base.model import compact, normalize
from base.predict import classify, load_model

from .branch import SharedDecision
from .common import SEEDS
from .missed import components
from .plm import PATH, Matrix, restore, tokenizer, verify
from .plm_adapt import projections
from .plm_predict import decide
from .retain import PRIVATE, Retained, load_adapter

METHODS = ("base", "public_lora", "personal_head", "personal_lora")
CATEGORIES = ("auth", "payment", "bank", "delivery", "booking", "other")


def arms(seed, personal):
    base, cut = restore(seed)
    base = projections(base)
    yield "base", base, cut
    for name in METHODS[1:]:
        if name.startswith("personal") and not personal:
            continue
        folder = PATH if name == "public_lora" else PRIVATE
        rank = 0 if name == "personal_head" else 8
        adapter, _, limit = load_adapter(
            "teacher", seed, rank, base=base, folder=folder
        )
        pair = Retained(base, cut, adapter, limit, rank).eval()
        yield name, SharedDecision(pair) if rank else pair, 0.0


@torch.inference_mode()
def predict_all(rows, personal=True):
    verify()
    torch.set_num_threads(2)
    cnn, cut = load_model("v2.1")
    predictions = {"v21": [classify(cnn, cut, r["body"])["action"] for r in rows]}
    views = []
    spans = []
    for r in rows:
        text, flag = normalize(r["body"])
        if not compact(text):
            raise ValueError("Empty normalized input")
        start = len(views)
        views.append(text)
        if flag:
            views.append(compact(text))
        spans.append(slice(start, len(views)))
    matrix = Matrix(views, tokenizer(), "cpu")
    for seed in SEEDS:
        for name, model, cut in arms(seed, personal):
            scores = matrix.score(model).tolist()
            predictions[f"{name}_{seed}"] = [
                decide(scores[span], cut) for span in spans
            ]
    return predictions


def group_spam(rows, history):
    """First occurrence of each cluster, separating matches to earlier personal SMS."""
    spam = [i for i, r in enumerate(rows) if r["label"] == "spam"]
    texts = [normalize(t)[0] for t in history] + [
        normalize(rows[i]["body"])[0] for i in spam
    ]
    prior = set()
    first = set()
    for group in components(texts):
        current = [spam[j - len(history)] for j in group if j >= len(history)]
        if not current:
            continue
        if min(group) < len(history):
            prior.update(current)
        else:
            first.add(min(current))
    return {
        "spam": spam,
        "prior_template": sorted(prior),
        "new_template": [i for i in spam if i not in prior],
        "new_template_first": sorted(first),
    }


def strata(rows, history=None):
    groups = (
        group_spam(rows, history)
        if history is not None
        else {"spam": [i for i, r in enumerate(rows) if r["label"] == "spam"]}
    )
    normal = [i for i, r in enumerate(rows) if r["label"] == "normal"]
    groups["normal"] = normal
    for k in CATEGORIES:
        groups[k] = [i for i in normal if rows[i]["category"] == k]
    for k in ("spam", "normal", "auth"):
        groups["international_" + k] = [
            i for i in groups[k] if normalize(rows[i]["body"])[1]
        ]
    return groups


def summarize(actions, indices):
    n = len(indices)
    hits = sum(actions[i] == "spam" for i in indices)
    reviews = sum(actions[i] == "review" for i in indices)
    return {
        "n": n,
        "spam": hits,
        "review": reviews,
        "allow": n - hits - reviews,
        "spam_rate": hits / n if n else None,
    }


def paired(before, after, indices):
    return {
        "new": sum(before[i] != "spam" and after[i] == "spam" for i in indices),
        "lost": sum(before[i] == "spam" and after[i] != "spam" for i in indices),
        "from_allow": sum(before[i] == "allow" and after[i] == "spam" for i in indices),
        "from_review": sum(
            before[i] == "review" and after[i] == "spam" for i in indices
        ),
    }


def report(rows, predictions, history=None):
    if any(
        len(v) != len(rows) or not set(v) <= {"spam", "review", "allow"}
        for v in predictions.values()
    ):
        raise ValueError("Invalid decision vector")
    groups = strata(rows, history)
    metrics = {
        name: {k: summarize(actions, ids) for k, ids in groups.items()}
        for name, actions in predictions.items()
    }
    changes = {}
    for seed in SEEDS:
        candidate = f"personal_lora_{seed}"
        if candidate not in predictions:
            continue
        for ref in METHODS[:-1]:
            control = f"{ref}_{seed}"
            comparison = {
                k: paired(predictions[control], predictions[candidate], ids)
                for k, ids in groups.items()
            }
            if ref == "base" and any(r["lost"] for r in comparison.values()):
                raise ValueError("Combined model dropped a base detection")
            changes[control] = comparison
    return {
        "counts": {k: len(v) for k, v in groups.items()},
        "metrics": metrics,
        "personal_lora_vs": changes,
    }


def public_check():
    from .common import ROOT, dump
    from .lora import split_public

    _, _, _, _, _, ext, *_ = split_public()
    rows = [
        {"body": body, "label": "spam" if k == "smishing" else "normal", "category": k}
        for k, body in ext
    ]
    result = report(rows, predict_all(rows, personal=False))
    if (
        result["counts"]["spam"],
        result["counts"]["normal"],
        result["counts"]["auth"],
    ) != (807, 68, 13):
        raise ValueError("Public split mismatch")
    dump(ROOT / "reports/followup_public.json", result)
    print("Public evaluation complete")


if __name__ == "__main__":
    public_check()
