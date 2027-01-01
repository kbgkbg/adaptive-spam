"""Isolate OTP loss weighting and template diversity at the frozen 10% schedule."""

import re
from random import Random

import torch

from base.model import compact

from .common import ROOT, SEEDS, data, dump
from .factors import RUNS, fit_arm, templates
from .plm import Matrix, tokenizer, verify
from .rates import subsets

ARMS = ("otp_normal", "otp_paired", "otp_varied")
TRAINING = ROOT / "reports/otp_training.json"
PATTERN = re.compile(
    r"인증번호|인증코드|인증숫자|일회용비밀번호|본인확인번호|인증#|#인증|로그인코드|"
    r"verificationcode|otp|passcode|onetimepassword|securitycode"
)


def mentions(text):
    # Sampling and diagnostics only. No lexical rules at inference.
    return bool(PATTERN.search(compact(text)))


def trusted(row):
    return row.label == 0 and (
        row.source in {"train_paraphrase", "otp.csv"}
        or (row.source == "notification" and mentions(row.text))
    )


def loss_weights(rows, paired):
    # Keep the total loss weight for each class unchanged.
    chosen = [
        trusted(r) or (paired and r.label == 1 and mentions(r.text)) for r in rows
    ]
    scale = {}
    for label in (0, 1):
        flags = [flag for flag, r in zip(chosen, rows, strict=True) if r.label == label]
        scale[label] = len(flags) / (len(flags) + sum(flags))
    return [(1 + flag) * scale[r.label] for r, flag in zip(rows, chosen, strict=True)]


def diverse(rows, noisy):
    pool = [
        r
        for r in templates()
        if any(word in r.text for word in ("번호", "인증", "코드", "otp", "code"))
    ]
    if len(pool) != 64:
        raise ValueError("Unexpected OTP templates")
    slots = []
    seen = set()
    for i, (r, t) in enumerate(zip(rows, noisy, strict=True)):
        if r.source == "notification" and trusted(r):
            if r.text in seen and t == r.text:
                slots.append(i)
            seen.add(r.text)
    enriched = list(rows)
    views = list(noisy)
    for i, new in zip(Random(728).sample(slots, len(pool)), pool, strict=True):
        enriched[i] = new
        views[i] = new.text
    return enriched, views


def train():
    torch.set_num_threads(3)
    verify()
    RUNS.mkdir(exist_ok=True)
    rows, val, cal = data()
    noisy = next(texts for rate, texts in subsets(rows) if rate == 10)
    tok = tokenizer()
    guard = Matrix([r.text for r in val] + [t for _, t in cal], tok)
    y = torch.tensor([r.label for r in rows], dtype=torch.float32, device="cuda")
    info = {
        "training": len(rows),
        "trusted": sum(map(trusted, rows)),
        "positive_mentions": sum(r.label and mentions(r.text) for r in rows),
        "runs": [],
    }
    print(torch.cuda.get_device_name(), info, flush=True)
    for arm in ARMS:
        weights = None
        if arm == "otp_varied":
            active, texts = diverse(rows, noisy)
        else:
            active, texts = rows, noisy
            weights = torch.tensor(
                loss_weights(rows, arm == "otp_paired"),
                dtype=torch.float32,
                device="cuda",
            )
        changed = sum(r.text != t for r, t in zip(active, texts, strict=True))
        if changed != 4345 or [r.label for r in active] != [r.label for r in rows]:
            raise ValueError("Augmentation schedule changed")
        full = Matrix(texts, tok)
        fold = Matrix([compact(r.text) for r in active], tok)
        for seed in SEEDS:
            trial = fit_arm(arm, seed, changed, full, fold, y, val, cal, guard, weights)
            info["runs"].append(trial)
            dump(RUNS / "otp_progress.json", info)
    dump(TRAINING, info)


if __name__ == "__main__":
    train()
