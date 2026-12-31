"""Three orthogonal changes to public-only KoELECTRA training. No test input."""

from collections import Counter
from itertools import product
from math import sqrt
from random import Random

import torch

from base.data import Sample
from base.model import compact, normalize

from .audit import variants
from .common import ROOT, SEEDS, data, dump, measure
from .plm import MAXLEN, PATH, REV, Matrix, Teacher, tokenizer, train_encoder, verify

RUNS = PATH / "factors"
ARMS = ("base", "B", "D", "N", "BD", "BN", "DN", "BDN")
MAIN = {"korean.csv", "phishing.zip", "sms.zip"}


def weights(rows):
    """Temper major source frequencies within each class. Keep rare controls intact."""
    sizes = Counter((r.label, r.source) for r in rows if r.source in MAIN)
    scale = {}
    for label in (0, 1):
        group = [v for (y, _), v in sizes.items() if y == label]
        if group:
            scale[label] = sum(group) / sum(map(sqrt, group))
    return [
        scale[r.label] / sqrt(sizes[r.label, r.source]) if r.source in MAIN else 1.0
        for r in rows
    ]


def templates():
    """Purpose-written bilingual dummy alerts. No user or evaluation text."""
    for service, notice, tail in [
        (
            ["하늘도서관", "가온교통", "마루배움터", "여울저장소"],
            [
                "새 기기 로그인 번호 #",
                "회원 가입 확인용 코드 #",
                "기기 등록 인증번호 #",
                "계정 연결 확인 번호 #",
            ],
            ["요청한 화면에만 입력하세요.", "유효 시간은 #분입니다."],
        ),
        (
            ["하늘페이", "가온카드", "마루은행", "여울체크"],
            [
                "체크카드 #원 승인 #시 #분",
                "정기 결제 #원 처리 완료",
                "교통비 #원 출금 완료",
                "카드 승인 취소 #원",
            ],
            ["이번 달 누적 #원", "사용 가능 잔액 #원"],
        ),
        (
            ["Sky Library", "Maple Transit", "Meadow Archive", "Cedar Classroom"],
            [
                "Your device pairing code is #",
                "Use OTP # to sign in",
                "Registration passcode #",
                "One-time code # for account linking",
            ],
            ["Valid for # minutes.", "Do not share this code."],
        ),
        (
            ["Sky Credit", "Maple Pay", "Meadow Savings", "Cedar Card"],
            [
                "Card ending # charged USD #",
                "Recurring payment of Rs # complete",
                "INR # debited from a/c #",
                "Your purchase of USD # was reversed",
            ],
            ["Available balance #.", "Statement date #/#."],
        ),
    ]:
        for name, body, end in product(service, notice, tail):
            yield Sample("synthetic_alert", normalize(f"[{name}] {body}. {end}")[0], 0)


def enrich(rows):
    # Replace two repeated slots per template without removing any real alert.
    result = list(rows)
    seen = set()
    slots = []
    for i, r in enumerate(rows):
        if r.source == "notification" and r.label == 0:
            if r.text in seen:
                slots.append(i)
            seen.add(r.text)
    extra = list(templates()) * 2
    for i, r in zip(Random(724).sample(slots, len(extra)), extra, strict=True):
        result[i] = r
    return result


def distort(rows):
    rng = Random(725)
    texts = []
    for row in rows:
        view = rng.randrange(10)
        texts.append(
            variants(row.text)[("dot", "space", "emoji")[view]]
            if view < 3
            else row.text
        )
    return texts


def train():
    verify()
    torch.set_num_threads(3)
    print(torch.cuda.get_device_name(), flush=True)
    RUNS.mkdir(exist_ok=True)
    rows, val, cal = data()
    tok = tokenizer()
    guard = Matrix([r.text for r in val] + [t for _, t in cal], tok)
    y = torch.tensor([r.label for r in rows], dtype=torch.float32, device="cuda")
    w = torch.tensor(weights(rows), dtype=torch.float32, device="cuda")
    info = {"n": len(rows), "seeds": SEEDS, "runs": []}
    for normal in (False, True):
        active = enrich(rows) if normal else rows
        clean = [r.text for r in active]
        assert [r.label for r in active] == [r.label for r in rows]
        assert weights(active) == weights(rows)
        fold = Matrix([compact(t) for t in clean], tok)
        for noise in (False, True):
            texts = distort(active) if noise else clean
            changed = sum(a != b for a, b in zip(clean, texts, strict=True))
            full = Matrix(texts, tok)
            for arm in ARMS[1:]:
                if ("N" in arm) != normal or ("D" in arm) != noise:
                    continue
                for seed in SEEDS:
                    file = RUNS / f"{arm}_{seed}.pt"
                    print(arm, seed, changed, flush=True)
                    torch.manual_seed(seed)
                    model = Teacher().cuda()
                    hist, best, _ = train_encoder(
                        seed,
                        model,
                        full,
                        fold,
                        y,
                        val,
                        cal,
                        guard,
                        row_weights=w if "B" in arm else None,
                    )
                    ck = {
                        "revision": REV,
                        "maxlen": MAXLEN,
                        "arm": arm,
                        "seed": seed,
                        "cut": best["cut"],
                        "state": model.state_dict(),
                    }
                    tmp = file.with_suffix(".tmp")
                    torch.save(ck, tmp)
                    tmp.replace(file)
                    loaded, cut = load(arm, seed)
                    metrics = measure(val, cal, guard.score(loaded).tolist())
                    if (
                        metrics
                        != {k: v for k, v in best.items() if k not in ("epoch", "loss")}
                        or metrics["cut"] != cut
                    ):
                        raise RuntimeError("Reload failed validation")
                    info["runs"].append(
                        {
                            "arm": arm,
                            "seed": seed,
                            "changed": changed,
                            "selected": best["epoch"],
                            "epochs": hist,
                        }
                    )
                    dump(RUNS / "progress.json", info)
    dump(ROOT / "reports/factor_training.json", info)


def load(arm, seed):
    ck = torch.load(RUNS / f"{arm}_{seed}.pt", weights_only=True, map_location="cpu")
    if (ck["arm"], ck["seed"], ck["revision"], ck["maxlen"]) != (
        arm,
        seed,
        REV,
        MAXLEN,
    ):
        raise ValueError("Mismatched experiment checkpoint")
    model = Teacher(False)
    model.load_state_dict(ck["state"])
    return model.eval().cuda(), ck["cut"]


if __name__ == "__main__":
    train()
