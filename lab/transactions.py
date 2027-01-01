"""Additional Korean evaluation candidates. Never run the downloaded source code."""

import csv
import io
import json
import os
import re
from collections import Counter
from hashlib import sha256
from urllib.request import urlopen
from zipfile import ZipFile

from base.augment import augment
from base.data import Sample
from base.model import normalize
from base.normal import AD, DIR, category, read, template

from .ko_auth import FILE, screen
from .ko_auth import read as read_auth
from .otp_eval import KOREAN

GO = "github.com/magekims/go-credit-sms-parser"
VERSION = "v0.0.0-20210910103239-21b2c2514849"
FILES = {
    "go-card.zip": (
        f"https://proxy.golang.org/{GO}/@v/{VERSION}.zip",
        "47a25be24925c2b2cb96e2ad526753b120623d70208e220cfb6165aefab7c1de",
    ),
    "bank.ts": (
        (
            "https://gist.githubusercontent.com/muminoff/5e1aeb5e01097aa421b1dbd8ef06ed03/raw/"
            "5cd11ccbbda647e7730b38335b1edfdbc12eefad/sms-parser.ts"
        ),
        "287af928c5394d7879307ba7dd1855a5499ed53a25c6f0b46378ead5b972e5d4",
    ),
}


def fixture(name, fetch):
    url, checksum = FILES[name]
    path = DIR / name
    if not path.exists() and fetch:
        with urlopen(url, timeout=45) as response:
            data = response.read(1_000_000)
        if sha256(data).hexdigest() != checksum:
            raise ValueError("Unexpected source")
        DIR.mkdir(exist_ok=True, parents=True)
        with path.open("xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
            f.write(data)
    data = path.read_bytes()
    if sha256(data).hexdigest() != checksum:
        raise ValueError("Fixture checksum mismatch")
    return data


def examples(fetch):
    with ZipFile(io.BytesIO(fixture("go-card.zip", fetch))) as archive:
        test = archive.read(f"{GO}@{VERSION}/parser_test.go").decode()
    for quoted in re.findall(r'\bsms\s*:?=\s*("[^"]+")', test):
        yield "go_payment", json.loads(quoted)
    bank = fixture("bank.ts", fetch).decode().split("const testSMSMessages = [")[1]
    for literal in re.findall(r"`([^`]+)`", bank.split("];")[0]):
        yield "ts_bank", literal


# Zero-based data record numbers in the checksum-pinned CSV, excluding its header.
# Reviewed before inference. Codes and account status notices stay separate.
REVIEWED = {
    "billing": [448, 752, 868, 1352, 3160],
    "delivery": [
        2022,
        2077,
        2079,
        2134,
        2224,
        2417,
        2659,
        2660,
        2822,
        2851,
        2997,
        2998,
        2999,
        3001,
        3083,
        3128,
        3314,
        3401,
        3589,
    ],
    "payment": [
        1685,
        1686,
        2365,
        2516,
        2604,
        2769,
        2785,
        2906,
        3366,
        3413,
        3414,
        3498,
        3707,
        3708,
        3709,
        3710,
        3717,
        3718,
        3719,
        3720,
        3721,
        3722,
        3723,
        3734,
        3735,
        3736,
        3853,
        3854,
        3855,
        3856,
        3860,
        3862,
        3863,
    ],
    "bank": [
        998,
        1061,
        1504,
        1524,
        1936,
        2171,
        2801,
        3011,
        3026,
        3027,
        3035,
        3037,
        3078,
        3080,
        3081,
        3149,
    ],
    "account": [
        909,
        1043,
        1486,
        1493,
        1616,
        1631,
        1854,
        1861,
        2307,
        2337,
        2362,
        2367,
        2370,
        2407,
        2525,
        2766,
        2803,
        2805,
        2996,
        3010,
        3057,
        3250,
        3711,
    ],
    "code": [1500, 2248, 2249, 2250],
}


def candidate_pool(fetch=False):
    reader = csv.reader(io.StringIO(read("kor.csv", fetch), newline=""))
    next(reader)
    rows = [(b, label) for b, label, *_ in reader]
    blocked = {template(t) for t, label in rows if label != "정상"}
    for src, text in examples(fetch):
        if template(text) not in blocked:
            yield src, text
    for k, indices in REVIEWED.items():
        for i in indices:
            body, label = rows[i]
            if (
                label != "정상"
                or category(body)
                or AD.search(template(body))
                or template(body) in blocked
            ):
                raise ValueError("Invalid reviewed notification")
            yield k, body


def masked(kind, raw):
    text = normalize(raw)[0]
    if kind == "code":
        text = re.sub(r"(인증코드\s*:\s*)[a-z#]+", r"\1#", text)
    return Sample(kind, text, 0)


def select(part, fetch=False):
    feedback, _, val, cal, dev, ext, test, train, alerts = part
    history = train + augment(train) + val + test + read_auth(FILE)
    bodies = [t for _, t in feedback + cal + dev + ext + alerts] + list(KOREAN)
    bodies.extend(
        re.findall(r"<<-eos\n(.*?)\n\s*eos", read("card.rb", False), re.DOTALL)
    )
    history.extend(Sample("old", normalize(t)[0], 0) for t in bodies)
    samples = [masked(k, t) for k, t in candidate_pool(fetch)]
    kept = screen(samples, history)
    return kept, {
        "candidates": Counter(r.source for r in samples),
        "screened": Counter(r.source for r in kept),
    }


def evaluate(fetch=False):
    import torch

    from base.predict import load_model

    from .common import ROOT, SEEDS, dump
    from .lora import Scorer, split_public
    from .plm import Matrix, restore, tokenizer, verify

    torch.set_num_threads(2)
    verify()
    rows, result = select(split_public(), fetch)
    texts = [r.text for r in rows]
    by_model = {}

    def record(key, scores, cut):
        by_model[key] = {
            kind: sum(
                int(score > cut)
                for r, score in zip(rows, scores, strict=True)
                if r.source == kind
            )
            for kind in result["screened"]
        }

    cnn, cut = load_model("v2.1")
    record("v21", Scorer(texts, cnn.alphabet)(cnn.cuda()), cut)
    matrix = Matrix(texts, tokenizer())
    for seed in SEEDS:
        model, cut = restore(seed, "cuda")
        record(str(seed), matrix.score(model).tolist(), cut)
    result["false_positives"] = by_model
    print(result)
    dump(ROOT / "reports/transactions.json", result)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    evaluate(parser.parse_args().fetch)
