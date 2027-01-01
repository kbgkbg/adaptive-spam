"""Evaluate OTP false alarms and check for losses on disjoint phishing candidates."""

import csv
import json

import torch

from base.data import Sample
from base.model import normalize

from .audit import corpus
from .audit_data import CACHE, filter_rows
from .common import ROOT, SEEDS, dump
from .factor_eval import paired, prepare, summarize
from .factors import RUNS, load, templates
from .otp_train import ARMS, mentions
from .plm import Matrix, restore, tokenizer
from .rate_eval import OUT as PRIOR
from .rate_eval import paired_interval

OUT = ROOT / "reports/otp.json"

# Hand-written evaluation fixtures, never passed to fit_arm.
KOREAN = (
    "전자책 대여 기기 확인 숫자는 #입니다. 다른 사람에게 알려주지 마세요.",
    "열람실 좌석 신청을 위한 본인확인번호 [#]를 입력해 주세요.",
    "계정 복구 요청 확인용 일회용 비밀번호 #, 유효시간 #초",
    "휴대폰 번호 변경 확인을 위해 #을 앱에 입력하세요.",
    "개인정보 열람 서비스 인증 번호는 #입니다.",
    "모바일 승차권 발급을 위한 인증번호는 (#)입니다. #분 후 만료됩니다.",
    "공유 자전거 대여 확인 코드 #. 본인만 사용해 주세요.",
    "보호자 등록을 위한 확인번호는 #입니다.",
    "온라인 강의실에 접속하려면 인증 숫자 #을 입력하세요.",
    "비밀번호 재설정 요청이 접수되었습니다. 확인 번호 #",
    "새 브라우저에서 로그인하려면 # 코드를 입력해 주세요.",
    "기기 이전을 승인하는 일회용 번호 [#]입니다.",
    "회원 탈퇴 전 본인 확인을 위한 코드 #",
    "예약 조회 화면에 표시된 입력란에 #을 기입해 주세요.",
    "본인인증 요청 #회차, 승인번호 #입니다.",
    "간편 결제 비밀번호 등록용 인증코드 #. 직원도 이 번호를 묻지 않습니다.",
    "진료 기록 열람용 인증번호 #은 #분 동안만 유효합니다.",
    "카드 온라인 사용 등록 확인 코드 [#]입니다.",
    "자동이체 등록용 OTP는 #입니다. 타인에게 전달하지 마세요.",
    "공연 예매 회원 본인 확인을 위해 #을 입력해 주세요.",
    "전자 서명에 필요한 숫자 #입니다. 공유하지 마세요.",
    "배달 주소 변경 인증 번호는 #입니다.",
    "새 계정 생성 확인을 위해 전송된 보안코드 [#]",
    "추가 로그인 인증을 요청하셨습니다. 코드 #을 기기에 입력하세요.",
)


def challenge(cohort):
    _, _, fit, val, cal, test, fresh, ref, _ = cohort
    previous = (
        fit
        + val
        + test
        + fresh
        + ref
        + list(templates())
        + [Sample("cal", normalize(t)[0], 0) for _, t in cal]
    )
    candidates = [("ko_fixtures", 0, t) for t in KOREAN]
    with (CACHE / "otp.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            text = r["sms_text"]
            if r["is_phishing_original"] == "False":
                previous.append(Sample("nonphishing", normalize(text)[0], 0))
            elif (
                r["is_phishing_original"] == "True"
                and r["predicted_is_otp"] == "True"
                and mentions(normalize(text)[0])
            ):
                candidates.append(("otp_phishing", 1, text))
    return filter_rows(candidates, previous)


def gates(models, arm):
    def total(a, k, m):
        return sum(r[k][m] for r in models[a].values())

    def diff(k, m, control="rate10"):
        return total(arm, k, m) - total(control, k, m)

    return {
        "otp_fp": sum(diff(k, "fp") for k in ("otp_success", "otp_synthetic")) < 0,
        "otp_success_fp": diff("otp_success", "fp") <= 0,
        "alert_fp": diff("reference", "fp") <= 0,
        "auth_fp": diff("ref_auth", "fp") <= 0,
        "reference_tp": diff("reference", "tp") >= 0,
        "new_tp": diff("new", "tp") >= 0,
        "otp_phishing_tp": diff("otp_phishing", "tp") >= 0,
        "new_fp_vs_base": diff("new", "fp", "base") <= 0,
    }


def evaluate(arms=ARMS, output=OUT):
    torch.set_num_threads(3)
    cohort = corpus()
    _, groups, y, views, matrix, _ = prepare(cohort)
    old = json.loads(PRIOR.read_text())
    extra, selection = challenge(cohort)
    print("challenge counts", selection, flush=True)
    added = Matrix([r.text for r in extra], tokenizer())
    offset = len(matrix.ids)
    ix = {
        name: torch.tensor(
            [i + offset for i, r in enumerate(extra) if r.source == name]
        )
        for name in ("ko_fixtures", "otp_phishing")
    }
    if not all(len(v) for v in ix.values()):
        raise ValueError("Empty challenge slice")
    labels = torch.cat(
        (
            y,
            torch.zeros(offset - len(y), dtype=torch.bool),
            torch.tensor([bool(r.label) for r in extra]),
        )
    )
    denom = old["denominators"].copy()
    for k, idx in ix.items():
        denom[k] = {"tp": int(labels[idx].sum()), "fp": int((~labels[idx]).sum())}
    models = {}
    controls = {}
    paired_stats = {}
    baseline = {}
    for arm in ("base", "rate10", *arms):
        models[arm] = {}
        preds = []
        for seed in SEEDS:
            model, cut = restore(seed, "cuda") if arm == "base" else load(arm, seed)
            pred = torch.cat((matrix.score(model), added.score(model))).cpu() > cut
            if arm == "base":
                baseline[seed] = pred
            if arm in ("base", "rate10"):
                original = summarize(y, groups, views, baseline[seed], pred)
                if original != old["models"]["0" if arm == "base" else "10"][str(seed)]:
                    raise ValueError("Prior control mismatch")
                controls[seed] = pred
            ref = controls[seed]
            metrics = summarize(y, groups, views, ref, pred)
            for name, idx in ix.items():
                metrics[name] = paired(labels[idx], ref[idx], pred[idx])
            models[arm][str(seed)] = metrics
            preds.append(pred)
        if arm in arms:
            delta = (
                torch.stack(preds).int()
                - torch.stack([controls[s] for s in SEEDS]).int()
            )
            paired_stats[arm] = {
                k: paired_interval(delta[:, idx].numpy())
                for k, idx in (groups | ix).items()
                if k
                in (
                    "ref_auth",
                    "otp_success",
                    "otp_synthetic",
                    "ko_fixtures",
                    "otp_phishing",
                )
            }
        print("evaluated", arm, flush=True)
        dump(RUNS / f"{output.stem}_evaluation.json", models)
    dump(
        output,
        {
            "denominators": denom,
            "challenge": selection,
            "changes_vs_rate10": paired_stats,
            "checks": {a: gates(models, a) for a in arms},
            "models": models,
        },
    )


if __name__ == "__main__":
    evaluate()
