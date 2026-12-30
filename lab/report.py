"""Regenerate the validation and feedback tables from aggregate results."""

from pathlib import Path
import statistics as st
import json

ROOT = Path(__file__).resolve().parents[1] / "reports"


def main():
    report = json.loads((ROOT / "study.json").read_text())
    lines = [
        "# 모델 선택 실험",
        "",
        "공개 검증 양성 770건과 정상 4,673건, 별도 알림 검증 70건을 사용했다. 세 시드에 대한 평균과 표본 표준편차다. 공개 정상 오탐과 알림 오탐은 각각 평균 건수다. 매번 임계값을 검증에서 정하므로 이 점수는 모델 선택용이다.",
        "",
        "| 설정 | 재현율 평균 ± 표준편차 (%p) | 평균 정밀도 AP | 공개 정상 오탐 | 알림 오탐 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in sorted(report["summary"].items(), key=lambda p: -p[1]["recall"]):
        lines.append(
            f"| {name} | {row['recall'] * 100:.2f} ± {row['recall_sd'] * 100:.2f} | {row['ap']:.4f} | {row['fp']:.2f} | {row['alert_fp']:.2f} |"
        )
    lines += [
        "",
        "## 피드백 시뮬레이션",
        "",
        "각 시드에서 동일한 평가군을 고정하고 피드백 수를 바꿨다. 표의 각 칸은 스미싱 재현율 평균과 인증 오탐 합계다. 시드당 양성 957건, 정상 68건이다. 인증 후보는 세 시드에 걸쳐 54회 평가했다. 같은 문자가 다른 시드에도 등장할 수 있다.",
        "",
        "| 방법 | 0건 | 5건 | 10건 | 30건 | 50건 | 100건 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    results = json.loads((ROOT / "personal.json").read_text())
    for name in ["frozen", "knn", "head", "lora4", "lora8"]:
        row = [name]
        for n in (0, 5, 10, 30, 50, 100):
            v = [x for x in results if x["method"] == name and x["n"] == n]
            if v:
                assert len(v) == 3 and sum(x["auth"] for x in v) == 54
                row.append(
                    f"{st.mean(x['tp'] / x['positive'] for x in v) * 100:.2f}% · {sum(x['auth_fp'] for x in v)}건"
                )
            else:
                row.append("—")
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "[재현 절차와 해석](../README.md#모델-선택과-개인화-실험) · [실험별 수치](study.json) · [개인화 집계](personal.json)",
    ]
    (ROOT / "comparison.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
