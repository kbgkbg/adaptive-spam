"""CPU comparator. Train on the same public split and apply the same validation rule."""
import json
import math
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .audit import components
from .augment import augment
from .data import SEED, split
from .fetch import ROOT
from .model import compact
from .train import metrics


def fit(train):
    """Rebuild the original comparator from public training rows including augmentation."""
    # Mirror the expected 70/30 view mix with sample weights, not label duplication.
    views = [r.text for r in train] + [compact(r.text) for r in train]
    y = np.array([r.label for r in train])
    ratio = math.sqrt((len(y) - y.sum()) / y.sum())
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), lowercase=False,
                                 max_features=200_000, sublinear_tf=True)
    x = vectorizer.fit_transform(views)
    model = LogisticRegression(solver='liblinear', C=1.0, class_weight={0: 1., 1: ratio},
                               max_iter=500, random_state=SEED)
    model.fit(x, np.tile(y, 2), sample_weight=np.repeat([0.7, 0.3], len(train)))
    return vectorizer, model


def main():
    parts, cleaning = split()
    train = parts['train'] + augment(parts['train'])
    val, test = parts['validation'], parts['test']
    vectorizer, model = fit(train)

    def predict(rows):
        return model.decision_function(vectorizer.transform([r.text for r in rows])).tolist()

    validation = predict(val)
    audit = components(val, validation)
    cut = audit['chosen']
    scores = predict(test)
    by_source = {}
    for source in sorted({r.source for r in test}):
        subset, values = zip(*[(r, s) for r, s in zip(test, scores) if r.source == source])
        by_source[source] = metrics(subset, values, cut)
    counts = {k: dict(Counter(f'{r.source}:{r.label}' for r in v)) for k, v in parts.items()}
    report = {
        'architecture': 'Character TF-IDF + logistic regression',
        'features': len(vectorizer.vocabulary_),
        'seed': SEED,
        'counts': counts,
        'cleaning': cleaning,
        'train_augmentation': len(train) - len(parts['train']),
        'sizes': {k: len(v) for k, v in parts.items()},
        'threshold': audit,
        'validation': metrics(val, validation, cut),
        'test': metrics(test, scores, cut),
        'test_by_source': by_source,
    }
    dest = ROOT / 'artifacts' / 'metrics_tfidf.json'
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(report, indent=2)+'\n')
    print(audit, report['test'])


if __name__ == '__main__':
    main()
