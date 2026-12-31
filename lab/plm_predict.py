"""Score one message locally using a frozen teacher, private adapter or CNN."""

import argparse
import json
import sys
from getpass import getpass

import torch

from base.model import compact, normalize
from base.predict import classify

from .common import SEEDS
from .distill import load_student
from .plm import Matrix, tokenizer, verify
from .plm_adapt import load_local
from .retain import MODELS, inference


def decide(scores, cut):
    return (
        "spam"
        if scores[0] > cut
        else ("review" if len(scores) > 1 and scores[1] > cut else "allow")
    )


@torch.inference_mode()
def predict(name, seed, raw, method="base"):
    if name not in (*MODELS, "q12") and method != "base":
        raise ValueError("Choose teacher, hard4, kd4 or q12 for personalization")
    if name in ("control", "kd"):
        return classify(*load_student(name, seed), raw)
    text, international = normalize(raw)
    folded = compact(text)
    if not folded:
        return {"action": "allow", "international": international}
    verify()
    model, cut = (
        load_local(seed) if name == "personal" else inference(name, seed, method)
    )
    scores = (
        Matrix([text, folded] if international else [text], tokenizer(), "cpu")
        .score(model)
        .tolist()
    )
    field = "margin" if method.endswith("_retain") else "logit"
    return {
        "action": decide(scores, cut),
        "international": international,
        field: round(scores[0], 4),
        f"extra_{field}": round(scores[1], 4) if international else None,
        "cut": round(cut, 4),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--model", choices=[*MODELS, "q12", "personal", "control", "kd"], required=True
    )
    cli.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    cli.add_argument(
        "--method",
        choices=["base", "head", "lora", "head_retain", "lora_retain"],
        default="base",
    )
    args = cli.parse_args()
    torch.set_num_threads(1)
    body = getpass("문자 > ") if sys.stdin.isatty() else sys.stdin.read()
    print(json.dumps(predict(args.model, args.seed, body, args.method)))
