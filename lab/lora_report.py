"""Render the paired V4.1 results without reading checkpoints or messages."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"
NAMES = {
    "cnn_v21": "V2.1 CNN (한 시드)",
    "frozen": "Tiny 기본",
    "knn": "Tiny + k-NN",
    "old4_fixed": "기존 rank 4 · 고정",
    "old4_cal": "기존 rank 4 · 재보정",
    "old8_fixed": "기존 rank 8 · 고정",
    "old8_cal": "기존 rank 8 · 재보정",
    "matched_cal": "동일 설정에서 LoRA 제거 · 재보정",
    "head_cal": "별도 최적화한 분류기 · 재보정",
    "first_cal": "1차 탐색 LoRA · 재보정",
    "lora_fixed": "최종 LoRA · 고정",
    "lora_cal": "최종 LoRA · 재보정",
    "lora_strict": "최종 LoRA · 검증 알림 전부 보호",
}


def main():
    data = json.loads((ROOT / "lora_eval.json").read_text())
    index = {(r["name"], r["n"]): r for r in data["summary"]}
    lines = [
        "# V4.1 · 같은 문자에 적용한 LoRA 비교",
        "",
        "스미싱 807건과 정상 알림 68건을 모든 설정에서 공통으로 평가했다. 인증은 정상 알림에 포함된다. 공개 시험은 별도 5,403건이다. 이전 버전에서 본 공개 자료를 다시 나눈 회귀 점검이므로 실사용 성능 추정에는 한계가 있다.",
        "",
        "## 피드백 100건",
        "",
        "Tiny의 재현율과 공개 시험 건수는 세 시드의 평균이다. 알림과 인증 오탐은 같은 사례를 세 번씩 평가한 합계다. V2.1은 기존 체크포인트 한 개만 평가했다.",
        "",
        "| 방법 | 스미싱 재현율 | 최저 시드 | 정상 알림 오탐 | 인증 오탐 | 공개 탐지 / 729 | 공개 오탐 / 4,674 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, label in NAMES.items():
        r = index.get((name, 100), index.get((name, 0)))
        if not r:
            continue
        lines.append(
            f"| {label} | {r['recall']:.2%} | {r['min_recall']:.2%} | {r['fp']}/{r['normal']} | {r['auth_fp']}/{r['auth']} | {r['public_tp']:.2f} | {r['public_fp']:.2f} |"
        )
    lines += [
        "",
        "## 피드백 수에 따른 변화",
        "",
        "각 칸은 평균 스미싱 재현율과 인증 오탐 합계다. 100건으로 설정을 고른 뒤 적은 피드백에서도 같은 설정을 사용했다. 소량 피드백 결과에는 설정 선택에 사용한 추가 사례의 영향이 있을 수 있다.",
        "",
        "| 방법 | 5건 | 10건 | 30건 | 50건 | 100건 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, label in NAMES.items():
        if (name, 100) not in index:
            continue
        row = [label]
        for n in [5, 10, 30, 50, 100]:
            r = index[name, n]
            row.append(f"{r['recall']:.2%} · {r['auth_fp']}건")
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "## 임계값 변화와 시드별 결과",
        "",
        "기존 모델에서 기본 임계값을 유지한 경우와 검증 자료로 임계값을 다시 설정한 경우를 비교했다. 최종 LoRA는 피드백 100건을 사용했다. 검증 알림 전부 보호 조건은 정상 알림 검증 70건의 최고 점수까지 임계값을 높여 본 추가 점검이다.",
        "",
        "| 시드 | 기본 임계값 | 보정 임계값 | 기본 탐지 | 최종 LoRA 고정 | 최종 LoRA 재보정 | 보정 후 인증 오탐 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for seed in sorted({r["seed"] for r in data["runs"]}):
        rows = {
            r["name"]: r
            for r in data["runs"]
            if r["seed"] == seed and r["n"] in (0, 100)
        }
        old, new = rows["frozen"], rows["lora_cal"]
        lines.append(
            f"| {seed} | {old['cut']:.3f} | {new['cut']:.3f} | {old['tp']} | {rows['lora_fixed']['tp']} | {new['tp']} | {new['auth_fp']}/{new['auth']} |"
        )
    lines += [
        "",
        "[선택 기준과 한계](../README.md#v41-lora-최적화) · [기본 탐색](lora_search.json) · [어려운 사례 추가](lora_hard.json) · [평가 집계](lora_eval.json)",
    ]
    (ROOT / "lora.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
