"""Contrastive comparisons reuse the frozen OTP benchmark and its controls."""

from .common import ROOT
from .contrast import ARMS
from .otp_eval import evaluate

OUT = ROOT / "reports/contrast.json"

if __name__ == "__main__":
    evaluate(ARMS, OUT)
