"""Classical comparators. Fit vocabulary and tree features on training rows only."""

import math
import re
import time

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from base.model import compact

from .common import OUT, SEEDS, data, dump, measure


def shape(text):
    return [
        len(text),
        len(set(text)),
        len(text.split()),
        text.count("<url>"),
        text.count("#"),
        text.count("[web발신]"),
        sum(c.isspace() for c in text),
        len(re.findall("[가-힣]", text)),
        len(re.findall("[a-z]", text)),
        len(re.findall(r"[^\w\s]", text)),
        len(re.findall(r"(.)\1+", text)),
    ]


def matrices(train):
    views = [r.text for r in train] + [compact(r.text) for r in train]
    y = np.tile([r.label for r in train], 2)
    weights = np.repeat([0.7, 0.3], len(train)) * np.where(
        y, math.sqrt((len(y) - y.sum()) / y.sum()), 1.0
    )
    vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        lowercase=False,
        max_features=200000,
        sublinear_tf=True,
    )
    x = vec.fit_transform(views)
    shape_train = csr_matrix(np.array(list(map(shape, views)), dtype="float32"))
    top = np.argsort(-np.asarray(x.sum(axis=0)).ravel())[:2048]
    xt = hstack([shape_train, x[:, top]], format="csr", dtype=np.float32)

    def transform(inputs):
        v = vec.transform(inputs)
        shape_val = csr_matrix(np.array(list(map(shape, inputs)), dtype="float32"))
        return (
            v,
            shape_val,
            hstack([shape_val, v[:, top]], format="csr", dtype=np.float32),
        )

    return x, shape_train, xt, y, weights, transform


def tree(seed):
    return XGBClassifier(
        device="cuda",
        tree_method="hist",
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.85,
        n_jobs=4,
        random_state=seed,
    )


def main():
    train, val, cal = data()
    x, shape_train, xt, y, weights, transform = matrices(train)
    v, shape_val, vt = transform([r.text for r in val] + [t for _, t in cal])
    results = []
    for seed in SEEDS:
        for name, clf in [
            ("lr", LogisticRegression(max_iter=500, solver="lbfgs", random_state=seed)),
            ("svm", LinearSVC(dual=True, random_state=seed, max_iter=2000)),
            ("nb", MultinomialNB(alpha=0.1)),
        ]:
            start = time.perf_counter()
            clf.fit(x, y, sample_weight=weights)
            scores = (
                np.diff(clf.predict_log_proba(v), axis=1).ravel()
                if name == "nb"
                else clf.decision_function(v)
            )
            result = {
                "name": name,
                "seed": seed,
                "seconds": time.perf_counter() - start,
                "best": measure(val, cal, scores.tolist()),
            }
            print(result, flush=True)
            results.append(result)
        for name, a, b in [
            ("xgb_shape", shape_train, shape_val),
            ("xgb_hybrid", xt, vt),
        ]:
            start = time.perf_counter()
            model = tree(seed)
            model.fit(a, y, sample_weight=weights)
            if "cuda:" not in model.get_booster().save_config():
                raise RuntimeError("Expected GPU XGBoost")
            scores = model.predict(b, output_margin=True)
            result = {
                "name": name,
                "seed": seed,
                "seconds": time.perf_counter() - start,
                "best": measure(val, cal, scores.tolist()),
            }
            print(result, flush=True)
            results.append(result)
        dump(OUT / "classic.json", results)


if __name__ == "__main__":
    main()
