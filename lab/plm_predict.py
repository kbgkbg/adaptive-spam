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
from .plm import Matrix, restore, tokenizer, verify
from .plm_adapt import load_local


def decide(scores, cut):
    return (
        "spam"
        if scores[0] > cut
        else ("review" if len(scores) > 1 and scores[1] > cut else "allow")
    )


@torch.inference_mode()
def predict(name, seed, raw):
    if name in ("control", "kd"):
        return classify(*load_student(name, seed), raw)
    text, international = normalize(raw)
    folded = compact(text)
    if not folded:
        return {"action": "allow", "international": international}
    verify()
    model, cut = load_local(seed) if name == "personal" else restore(seed)
    scores = (
        Matrix([text, folded] if international else [text], tokenizer(), "cpu")
        .score(model)
        .tolist()
    )
    return {
        "action": decide(scores, cut),
        "international": international,
        "logit": round(scores[0], 4),
        "extra_logit": round(scores[1], 4) if international else None,
        "cut": round(cut, 4),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--model", choices=["teacher", "personal", "control", "kd"], required=True
    )
    cli.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    args = cli.parse_args()
    torch.set_num_threads(1)
    body = getpass("문자 > ") if sys.stdin.isatty() else sys.stdin.read()
    print(json.dumps(predict(args.model, args.seed, body)))
