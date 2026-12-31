"""Pinned public evaluation only. Never open URLs found in SMS content."""

import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import requests

from base.data import Sample, clusters
from base.model import compact, normalize

from .common import ROOT

CACHE = ROOT / "data/audit"
MANIFEST = ROOT / "reports/audit_sources.json"
CAP = 512


def verify_inputs(fetch=False):
    meta = json.loads(MANIFEST.read_text())
    CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)

    def check(item):
        name, digest = item
        file = CACHE / name
        if fetch and not file.exists():
            url = meta["sources"].get(name, meta["incident_root"] + name)
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            if sha256(r.content).hexdigest() != digest:
                raise ValueError(f"Unexpected download for {name}")
            file.write_bytes(r.content)
        if sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed: {name}")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(check, meta["sha256"].items()))
    return [f for f in meta["sha256"] if f.startswith("inc-")]


def items(files, raw):
    def read(name):
        with (CACHE / name).open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                raw[name] += 1
                yield row

    for f in files:
        case = json.loads((CACHE / f).read_text())
        for m in case["message_samples_used"]:
            raw["dimension"] += 1
            # Ambiguous interrupted incidents and multi-message chains are excluded.
            if (
                case["case_type"] in ("malicious", "benign")
                and len(case["message_samples_used"]) == 1
                and m["delivery_channel"] == "SMS"
            ):
                yield (
                    "kr_synthetic",
                    int(case["case_type"] == "malicious"),
                    m["text"].removeprefix("[TRAINING]").strip(),
                )
    for r in read("x.csv"):
        yield (
            "smishx",
            {"legitimate": 0, "spam": 1, "smishing": 1}[r["label"]],
            r["SMS"],
        )
    for r in read("imc.csv"):
        lang = r["language"]
        if r["scam_type"]:
            yield (
                "imc_"
                + (
                    lang
                    if lang
                    in {"Korean", "English", "Japanese", "Spanish", "French", "German"}
                    else "other"
                ),
                1,
                r["text"],
            )
    for r in read("ncsu.csv"):
        yield "ncsu", 1, r["message"]
    for r in read("shield.csv"):
        if r["channel"] == "sms" and r["source"] == "mishra_soni":
            yield (
                "shield_mishra",
                {"safe": 0, "spam": 1, "scam": 1}[r["label"]],
                r["text"],
            )
    for r in json.loads((CACHE / "india.json").read_text())["rows"]:
        raw["india.json"] += 1
        if r["kind"] != "non_financial" and r["provenance"] != "synthetic_adversarial":
            yield "payment_synthetic", 0, r["raw_sms"]
    for r in read("otp.csv"):
        if r["predicted_is_otp"] == "True" and r["is_phishing_original"] == "False":
            yield "otp_" + r["classification_status"], 0, r["sms_text"]


def filter_rows(rows, previous, cap=CAP):
    counts = defaultdict(Counter)
    unique = {}
    conflicting = set()
    for src, y, body in rows:
        counts[src]["eligible"] += 1
        text = normalize(body)[0]
        key = compact(text)
        if not key:
            continue
        if key in unique and unique[key].label != y:
            conflicting.add(key)
        unique.setdefault(key, Sample(src, text, y))
    # Pass ALL retained keys through the historical near-duplicate detector before sampling.
    candidates = [v for k, v in unique.items() if k not in conflicting]
    groups = clusters(previous + candidates)
    seen = set(groups[: len(previous)])
    blocked = {compact(v.text) for v in previous}
    merged = defaultdict(list)
    for g, r in zip(groups[len(previous) :], candidates, strict=True):
        counts[r.source]["unique"] += 1
        merged[g].append(r)
    strata = defaultdict(list)
    for g, group in merged.items():
        if (
            g in seen
            or any(compact(r.text) in blocked for r in group)
            or len({r.label for r in group}) != 1
        ):
            continue
        r = group[0]
        strata[r.source, r.label].append(r)
        counts[r.source]["families"] += 1
    selected = []
    for key, bucket in sorted(strata.items()):
        bucket.sort(key=lambda r: sha256(r.text.encode()).digest())
        counts[key[0]]["pos" if key[1] else "neg"] = len(bucket[:cap])
        selected.extend(bucket[:cap])
    return selected, {
        "conflict_keys": len(conflicting),
        "sources": dict(counts),
        "cap": cap,
    }
