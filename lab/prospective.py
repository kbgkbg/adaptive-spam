"""Prepare and evaluate one local, prospective two-week window. No training."""

import argparse
import json
import os
import sys
from collections import Counter
from datetime import date, timedelta
from getpass import getpass
from hashlib import sha256
from pathlib import Path

import torch

from base.model import compact, normalize

from .common import ROOT, SEEDS, dump
from .followup import CATEGORIES, METHODS, predict_all, report
from .missed import LOCAL, cohort
from .plm import PATH, verify
from .retain import PRIVATE

DIR = ROOT / "private" / "prospective"
LOCK = DIR / "freeze.json"
DATA = DIR / "window.json"
RESULT = DIR / "results.json"
DAYS = 14
VERSION = "fp32-14d-v1"


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeError, ValueError):
        raise ValueError("Invalid JSON") from None


def write_once(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def history(path):
    plan, *_ = cohort(path)
    if read(LOCAL / "split.json") != plan:
        raise ValueError("V4.2 partition mismatch")
    return [r["body"] for r in read(path)["messages"]]


def signature(source):
    verify()
    files = [
        ROOT / "artifacts/cnn_v21.pt",
        ROOT / "artifacts/base.pt",
        LOCAL / "split.json",
    ]
    for seed in SEEDS:
        files.extend(
            [
                PATH / f"teacher_{seed}.pt",
                PATH / f"teacher_{seed}_r8.pt",
                PRIVATE / f"teacher_{seed}_r0.pt",
                PRIVATE / f"teacher_{seed}_r8.pt",
            ]
        )
    return {
        "protocol": VERSION,
        "days": DAYS,
        "seeds": list(SEEDS),
        "arms": list(METHODS),
        "history": sha256(source.read_bytes()).hexdigest(),
        "weights_and_split": {
            str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files
        },
    }


def masked(raw):
    if not isinstance(raw, str):
        raise TypeError("Expected a message body")
    text, international = normalize(raw)
    if not compact(text):
        raise ValueError("Empty normalized message")
    return ("[국제발신] " if international else "") + text


def clean(row):
    if not isinstance(row, dict) or set(row) != {
        "received_on",
        "body",
        "label",
        "category",
        "confirmed",
    }:
        raise ValueError("Unexpected fields in message")
    if row["confirmed"] is not True:
        raise ValueError("Only human-confirmed messages may enter the window")
    label = row["label"]
    categories = (
        ("spam",) if label == "spam" else CATEGORIES if label == "normal" else ()
    )
    if row["category"] not in categories:
        raise ValueError("Invalid label or category")
    try:
        day = date.fromisoformat(row["received_on"])
    except (TypeError, ValueError):
        raise ValueError("Expected an ISO receipt date") from None
    return {**row, "received_on": day.isoformat(), "body": masked(row["body"])}


def window(rows, earliest, today, start=None, *, final=False):
    clean_rows = sorted([clean(r) for r in rows], key=lambda r: r["received_on"])
    if not clean_rows:
        if final or start:
            raise ValueError("No confirmed observations")
        return None, []
    first = date.fromisoformat(clean_rows[0]["received_on"])
    last = date.fromisoformat(clean_rows[-1]["received_on"])
    if first < earliest or last > today or (start and start != first.isoformat()):
        raise ValueError("Receipt date outside the frozen collection window")
    end = first + timedelta(days=DAYS)
    if last >= end:
        raise ValueError("Observation outside the 14-day window")
    if final and today < end:
        raise ValueError("Collection is still open")
    return first.isoformat(), clean_rows


def collect(today, additions=(), final=False, *, batch=False):
    state = read(DATA)
    lock = read(LOCK)
    if state["freeze"] != sha256(LOCK.read_bytes()).hexdigest():
        raise ValueError("Collection manifest changed")
    start, rows = window(
        [*state["messages"], *additions],
        date.fromisoformat(lock["prepared_on"]),
        today,
        state["start"],
        final=final,
    )
    if additions:
        if RESULT.exists():
            raise ValueError("Finalized window")
        if batch:
            # Do not double-count when a previously imported export is submitted again.
            existing = {(r["received_on"], r["body"]) for r in state["messages"]}
            if any(
                (r["received_on"], masked(r["body"])) in existing for r in additions
            ):
                raise ValueError("Batch overlaps a previous receipt date and template")
        dump(DATA, {**state, "start": start, "messages": rows})
    return rows, {
        "start": start,
        "evaluate_from": (date.fromisoformat(start) + timedelta(days=DAYS)).isoformat()
        if start
        else None,
        "categories": dict(Counter(r["category"] for r in rows)),
        "finalized": RESULT.exists(),
    }


def check(today, additions=(), final=False, *, batch=False):
    rows, info = collect(today, additions, final, batch=batch)
    print(json.dumps(info, ensure_ascii=False))
    return rows


def prepare(source, today):
    history(source)
    current = signature(source)
    if LOCK.exists():
        if read(LOCK)["signature"] != current:
            raise ValueError("Frozen files differ. Existing window left untouched")
        check(today)
        return
    if DATA.exists() or RESULT.exists():
        raise ValueError("Existing local files without a manifest")
    write_once(LOCK, {"prepared_on": today.isoformat(), "signature": current})
    write_once(
        DATA,
        {
            "freeze": sha256(LOCK.read_bytes()).hexdigest(),
            "start": None,
            "messages": [],
        },
    )
    check(today)


def summary(result):
    lines = [
        "# adaptive-spam · 14일 평가",
        "",
        "각 행은 같은 문자에 대한 판정이다. 분모가 없으면 —로 표기한다. 검토 권고는 탐지에서 제외했다.",
        "",
        "| 모델과 시드 | 스팸 탐지 | 새 문구군 첫 사례 탐지 | 정상 오탐 | 인증 오탐 | 결제 오탐 | 배송 오탐 | 정상 검토 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in result["metrics"].items():
        cells = []
        for key in (
            "spam",
            "new_template_first",
            "normal",
            "auth",
            "payment",
            "delivery",
        ):
            entry = metrics[key]
            cells.append(f"{entry['spam']}/{entry['n']}" if entry["n"] else "—")
        lines.append(
            f"| {name} | " + " | ".join(cells) + f" | {metrics['normal']['review']} |"
        )
    lines.extend(
        [
            "",
            "## 같은 시드의 개인 LoRA와 비교",
            "",
            "| 대조군 | 새 문구군 첫 사례 추가 | 기존 탐지 누락 | 정상 추가 오탐 | 인증 추가 오탐 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, metrics in result["personal_lora_vs"].items():
        new = metrics["new_template_first"]
        lines.append(
            f"| {name} | {new['new']} | {new['lost']} | {metrics['normal']['new']} | {metrics['auth']['new']} |"
        )
    if result["missing"]:
        lines.extend(
            [
                "",
                "표본이 없어 판단을 보류한 항목은 "
                + ", ".join(result["missing"])
                + "이다.",
            ]
        )
    lines.extend(
        [
            "",
            "새 문구군은 이전 개인 스팸 87건에 대한 문구 유사도로 구분했다. 시드별 판정은 독립 표본이 아니다.",
            "",
        ]
    )
    return "\n".join(lines)


def finalize(source, today):
    if RESULT.exists() or RESULT.with_suffix(".md").exists():
        raise ValueError("A final report already exists")
    rows = check(today, final=True)
    if signature(source) != read(LOCK)["signature"]:
        raise ValueError("Checkpoints, history, or protocol changed")
    prior = history(source)
    result = report(rows, predict_all(rows), prior)
    result["missing"] = [
        k
        for k in ("new_template_first", "normal", "auth", "payment", "delivery")
        if result["counts"][k] == 0
    ]
    markdown = summary(result)
    write_once(RESULT, result)
    with RESULT.with_suffix(".md").open("x", encoding="utf-8") as out:
        out.write(markdown)
    print("Local result:", RESULT.with_suffix(".md"))


def smoke():
    examples = [
        ("spam", "가상 경품 응모 안내"),
        ("auth", "[국제발신] 가상 로그인 인증번호 000000"),
        ("payment", "가상 결제 승인 000원"),
        ("delivery", "가상 배송 완료 안내"),
    ]
    rows = [
        {
            "body": masked(text),
            "category": category,
            "label": "spam" if category == "spam" else "normal",
        }
        for category, text in examples
    ]
    predictions = predict_all(rows)
    result = report(rows, predictions, ["가상 과거 문자"])
    if result["counts"]["international_auth"] != 1 or len(predictions) != 1 + len(
        SEEDS
    ) * len(METHODS):
        raise ValueError("Incomplete smoke test")
    print("Synthetic checks passed:", len(predictions), "model configurations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "finalize"):
        commands.add_parser(name).add_argument("--history", type=Path, required=True)
    commands.add_parser("check")
    commands.add_parser("smoke")
    commands.add_parser("import").add_argument("file", type=Path)
    add = commands.add_parser("add")
    add.add_argument("category", choices=["spam", *CATEGORIES])
    add.add_argument("--received-on", default=date.today().isoformat())
    add.add_argument("--confirmed", action="store_true", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    today = date.today()
    if args.action == "smoke":
        smoke()
    elif args.action == "prepare":
        DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
        prepare(args.history, today)
    elif args.action == "check":
        check(today)
    elif args.action == "finalize":
        finalize(args.history, today)
    elif args.action == "import":
        batch = read(args.file)
        if (
            not isinstance(batch, dict)
            or set(batch) != {"messages"}
            or not isinstance(batch["messages"], list)
        ):
            raise ValueError("Expected a batch of confirmed messages")
        check(today, batch["messages"], batch=True)
    else:
        body = getpass("가린 문자 본문 > ") if sys.stdin.isatty() else sys.stdin.read()
        check(
            today,
            [
                {
                    "received_on": args.received_on,
                    "body": body,
                    "category": args.category,
                    "label": "spam" if args.category == "spam" else "normal",
                    "confirmed": args.confirmed,
                }
            ],
        )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(
            str(exc)
            if isinstance(exc, ValueError)
            else "Check local files and input format"
        ) from None
