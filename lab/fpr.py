"""Compare frozen scorers at a common public-validation false-positive budget."""

import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from base.audit import components
from base.baseline import fit
from base.data import SEED
from base.predict import load_model

from .audit import corpus
from .common import ROOT, SEEDS, dump
from .contrast import ARMS
from .factor_eval import VIEWS, prepare_inputs, verify_base
from .factors import load
from .ko_auth import FILE, NEW, read, select
from .lora import Scorer
from .otp_eval import challenge
from .plm import Matrix, restore, tokenizer

OUT = ROOT / "reports/fpr.json"
PER_NEGATIVES = 200  # one false positive per 200 validation negatives


def cutoffs(negatives):
    """Strict > at inference. Never split ties at the budget boundary."""
    x = np.asarray(negatives)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite vector of validation negatives")
    budget = len(x) // PER_NEGATIVES
    ranked = np.sort(x)[::-1][: budget + 1]
    return {i: float(v) for i, v in enumerate(ranked) if not i or v != ranked[i - 1]}


def shared_budget(candidates):
    """Largest attainable count across all validation runs under the cap."""
    return max(set.intersection(*(set(options) for options in candidates)))


def datasets(cohort):
    previous, groups, labels, views, texts, _ = prepare_inputs(cohort)
    ref = groups["reference"]
    targets = labels.tolist()
    slices = {
        key: groups[key].numpy()
        for key in (
            "test",
            "reference",
            "ref_auth",
            "new",
            "imc_Korean",
            "kr_synthetic",
        )
    }
    for name in VIEWS[1:]:
        slices[name] = views[name].numpy()
        targets.extend(labels[ref].tolist())
    if len(targets) != len(texts):
        raise ValueError("Unexpected perturbation layout")
    slices["otp"] = torch.cat((groups["otp_success"], groups["otp_synthetic"])).numpy()

    def extend(name, rows):
        start = len(texts)
        texts.extend(r.text for r in rows)
        targets.extend(bool(r.label) for r in rows)
        slices[name] = np.arange(start, len(texts))

    extra, _ = challenge(cohort)
    extend("otp_phishing", [r for r in extra if r.source == "otp_phishing"])
    extend("ko_new", [r for r in select(read(FILE)) if r.source in NEW])
    return previous, texts, np.array(targets), slices


def scorers(fit_rows, val, texts):
    # Original TF-IDF excludes V2.1 notification replay. Its weights were not saved.
    vectorizer, model = fit([r for r in fit_rows if r.source != "notification"])
    scores = model.decision_function(vectorizer.transform(texts))
    audit = components(val, scores[: len(val)].tolist())
    original = json.loads((ROOT / "metrics_tfidf.json").read_text())
    if not np.isclose(audit["chosen"], original["threshold"]["chosen"]):
        raise ValueError("TF-IDF validation cutoff changed")
    yield "tfidf", SEED, scores, audit["chosen"]
    cnn, cut = load_model("v2.1")
    yield "v21", SEED, np.array(Scorer(texts, cnn.alphabet)(cnn.cuda())), cut
    matrix = Matrix(texts, tokenizer())
    for arm in ("base", "rate10", *ARMS):
        for seed in SEEDS:
            model, cut = restore(seed, "cuda") if arm == "base" else load(arm, seed)
            yield arm, seed, matrix.score(model).cpu().double().numpy(), cut


def counts(y, flags):
    return {"tp": int(flags[y].sum()), "fp": int(flags[~y].sum())}


def measure(val_y, validation, saved, y, scores, slices, shared):
    if validation.shape != val_y.shape or y.shape != scores.shape:
        raise ValueError("Misaligned evaluation")
    if not np.isfinite(scores).all() or not np.isfinite(validation).all():
        raise ValueError("Invalid logits")
    result = {}
    options = cutoffs(validation[~val_y])
    for policy, cut in (
        ("budget", options[max(options)]),
        ("matched", options[shared]),
        ("original", saved),
    ):
        flags = scores > cut
        result[policy] = {
            "cut": cut,
            "validation": counts(val_y, validation > cut),
            **{k: counts(y[ix], flags[ix]) for k, ix in slices.items()},
        }
    test = slices["test"]
    otp = np.concatenate((slices["otp"], slices["otp_phishing"]))
    # Ranking diagnostics only. No threshold is exported from an evaluation ROC.
    result["public_standardized_pauc"] = roc_auc_score(
        y[test], scores[test], max_fpr=1 / PER_NEGATIVES
    )
    result["otp_auc"] = roc_auc_score(y[otp], scores[otp])
    return result


def verify_original(arm, seed, original, audit, contrast):
    if arm == "tfidf":
        saved = json.loads((ROOT / "metrics_tfidf.json").read_text())
        for split in ("validation", "test"):
            if any(saved[split][k] != original[split][k] for k in ("tp", "fp")):
                raise ValueError("TF-IDF baseline changed")
    elif arm == "v21":
        verify_base(audit["models"]["v21"], original)
    else:
        prior = contrast["models"][arm][str(seed)]
        for key in ("test", "reference", "ref_auth", "new", "otp_phishing", "emoji"):
            if any(prior[key].get(k, 0) != original[key][k] for k in ("tp", "fp")):
                raise ValueError(f"Original counts differ for {arm}/{seed}/{key}")


def run():
    torch.set_num_threads(3)
    cohort = corpus()
    _, _, fit_rows, val, *_ = cohort
    audit, texts, y, slices = datasets(cohort)
    contrast = json.loads((ROOT / "reports/contrast.json").read_text())
    val_y = np.array([bool(r.label) for r in val])
    denoms = {"validation": counts(val_y, np.ones_like(val_y))}
    denoms.update({k: counts(y[ix], np.ones_like(y[ix])) for k, ix in slices.items()})
    models = {}
    runs = list(scorers(fit_rows, val, [r.text for r in val] + texts))
    shared = shared_budget(
        cutoffs(logits[: len(val)][~val_y]) for _, _, logits, _ in runs
    )
    print("Matched validation false positives", shared, flush=True)
    for arm, seed, logits, saved in runs:
        result = measure(
            val_y, logits[: len(val)], saved, y, logits[len(val) :], slices, shared
        )
        verify_original(arm, seed, result["original"], audit, contrast)
        models.setdefault(arm, {})[str(seed)] = result
        print(
            arm,
            seed,
            result["budget"]["test"],
            result["budget"]["reference"],
            flush=True,
        )
    return {
        "validation_fpr_cap": 1 / PER_NEGATIVES,
        "matched_validation_fp": shared,
        "denominators": denoms,
        "models": models,
    }


if __name__ == "__main__":
    dump(OUT, run())
