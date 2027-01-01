"""Out-of-source and paired text robustness diagnostics. No fitting or selection."""

import argparse
import re
import unicodedata
from collections import Counter

import torch

from base.augment import augment
from base.data import Sample
from base.model import compact, normalize
from base.notifications import replay
from base.predict import load_model

from .audit_data import filter_rows, items, verify_inputs
from .common import ROOT, SEEDS, dump
from .lora import Scorer, split_public
from .plm import Matrix, restore, tokenizer, verify

DECORATION = re.compile(r"(?<=[가-힣a-z])[·\U0001F300-\U0001FAFF](?=[가-힣a-z])")


def variants(text):
    # Fixed edits of normalized words only. Leave number/URL placeholders intact.
    def insert(char):
        return normalize(
            re.sub(
                r"<url>|[가-힣a-z]{3,}",
                lambda m: m[0] if m[0] == "<url>" else m[0][:1] + char + m[0][1:],
                text,
            )
        )[0]

    result = {
        "clean": text,
        "nfd": normalize(unicodedata.normalize("NFD", text))[0],
        "invisible": insert("\u200b"),
        "space": insert(" "),
        "dot": insert("·"),
        "emoji": insert("🔹"),
    }
    for k in ("clean", "space", "dot", "emoji"):
        result[k + "_compact"] = compact(result[k])
        result[k + "_strip"] = DECORATION.sub("", result[k])
    return result


def compare(y, old, new):
    if not len(old) == len(new) == len(y):
        raise ValueError("Mismatched paired inputs")
    return {
        name: {
            "n": int(mask.sum()),
            "flag": int((mask & new).sum()),
            "lost": int((mask & old & ~new).sum()),
            "added": int((mask & ~old & new).sum()),
        }
        for name, mask in (("positive", y), ("negative", ~y))
        if mask.any()
    }


def distribution(rows):
    c = Counter((r.source, r.label) for r in rows)
    return {src: [c[src, 0], c[src, 1]] for src in sorted({r.source for r in rows})}


def corpus(fetch=False):
    files = verify_inputs(fetch)
    verify()
    feedback, _, val, cal, dev, ext, test, training, alerts = split_public()
    fit = training + augment(training) + replay(alerts)
    history = (
        fit
        + val
        + test
        + [
            Sample("previous", normalize(t)[0], int(k == "smishing"))
            for k, t in feedback + cal + dev + ext
        ]
    )
    raw = Counter()
    fresh, audit = filter_rows(items(files, raw), history)
    print("Public rows", sum(raw.values()), len(fresh), flush=True)
    reference = [
        Sample("reference", normalize(t)[0], int(k == "smishing")) for k, t in ext
    ]
    return raw, audit, fit, val, cal, test, fresh, reference, ext


def run(fetch):
    raw, audit, fit, _, _, test, fresh, reference, ext = corpus(fetch)
    rows = fresh + reference
    source = [r.source for r in rows]
    y = torch.tensor([bool(r.label) for r in rows])
    columns = [variants(r.text) for r in rows]
    names = list(columns[0])
    index = {}
    views = {
        k: torch.tensor([index.setdefault(row[k], len(index)) for row in columns])
        for k in names
    }
    sets = {k: torch.tensor([s == k for s in source]) for k in sorted(set(source))}
    sets["all_new"] = ~sets["reference"]
    sets["reference_auth"] = torch.tensor(
        [False] * len(fresh) + [k == "auth" for k, _ in ext]
    )
    sets["reference_ko"] = torch.tensor(
        [r.source == "reference" and bool(re.search("[가-힣]", r.text)) for r in rows]
    )
    sets["natural_decoration"] = torch.tensor(
        [bool(DECORATION.search(r.text)) for r in rows]
    )
    sets["new_hangul"] = sets["all_new"] & torch.tensor(
        [bool(re.search("[가-힣]", r.text)) for r in rows]
    )
    result = {
        "raw": raw,
        "selection": audit,
        "training": distribution(fit),
        "test": distribution(test),
        "changed": {
            s: {
                k: int(((ix != views["clean"]) & mask).sum()) for k, ix in views.items()
            }
            for s, mask in sets.items()
        },
        "models": {},
    }

    def record(name, scores, cut):
        predict = {k: scores[ix] > cut for k, ix in views.items()}
        old = predict["clean"]
        for k in ("clean", "space", "dot", "emoji"):
            predict[k + "_or_fold"] = predict[k] | predict.pop(k + "_compact")
        result["models"][name] = {
            s: {
                k: compare(y[mask], old[mask], pred[mask])
                for k, pred in predict.items()
            }
            for s, mask in sets.items()
        }

    texts = list(index)
    cnn, cut = load_model("v2.1")
    record("v21", torch.tensor(Scorer(texts, cnn.alphabet)(cnn.cuda())), cut)
    matrix = Matrix(texts, tokenizer())
    for seed in SEEDS:
        model, cut = restore(seed, "cuda")
        record(str(seed), matrix.score(model).cpu(), cut)
        print(seed, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    torch.set_num_threads(2)
    dump(ROOT / "reports/audit.json", run(parser.parse_args().fetch))
