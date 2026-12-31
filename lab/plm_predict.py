"""Score one message locally using a frozen teacher, private adapter or CNN."""

import argparse
import json
import sys
from getpass import getpass
from hashlib import sha256

import torch

from base.model import compact, normalize
from base.predict import classify

from .branch import Branch, SharedDecision, graph, quantize, score, session
from .common import SEEDS
from .distill import load_student
from .plm import Matrix, tokenizer, verify
from .plm_adapt import load_local
from .retain import MODELS, PRIVATE, combine, inference


def decide(scores, cut):
    return (
        "spam"
        if scores[0] > cut
        else ("review" if len(scores) > 1 and scores[1] > cut else "allow")
    )


def runtime_scores(pair, seed, runtime, matrix):
    from .branch_eval import POLICY, inputs

    if runtime == "ort_mixed":
        from .mixed import mixed_graph
        from .mixed_select import POLICY as mixed_policy
        from .mixed_select import locked

        keep = locked()
        report = json.loads((PRIVATE / "mixed.json").read_text())
        if report["policy"] != mixed_policy or report["keep"] != keep:
            raise ValueError("Run mixed_eval with the current layer selection")
    else:
        report = json.loads((PRIVATE / "branch.json").read_text())
        if report["policy"] != POLICY:
            raise ValueError("Run branch_eval with current settings")
    row = next(r for r in report["runs"] if r["seed"] == seed)
    if (
        row["adapter"]
        != sha256((PRIVATE / f"q12_{seed}_r8.pt").read_bytes()).hexdigest()
    ):
        raise ValueError("Runtime thresholds belong to a different adapter")
    model = graph(Branch(pair))
    if runtime == "ort_mixed":
        old, extra = row["cuts"]
        model = mixed_graph(model, keep)
    else:
        old, extra = row[runtime]["cuts"]
        if runtime == "ort_int8":
            model = quantize(model)
    engine = session(model)
    scores = score(engine, inputs(matrix))
    return combine(scores[:, 0], old, scores[:, 1], extra)


@torch.inference_mode()
def predict(name, seed, raw, method="base", runtime="auto"):
    supported = name == "q12" and method == "lora_retain"
    if runtime == "auto":
        runtime = "shared" if supported else "torch"
    if runtime != "torch" and not supported:
        raise ValueError(
            "Shared and ONNX paths require --model q12 --method lora_retain"
        )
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
    matrix = Matrix([text, folded] if international else [text], tokenizer(), "cpu")
    if runtime in ("ort_fp32", "ort_int8", "ort_mixed"):
        scores = runtime_scores(model, seed, runtime, matrix).tolist()
    else:
        if runtime == "shared":
            model = SharedDecision(model)
        scores = matrix.score(model).tolist()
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
    cli.add_argument(
        "--runtime",
        choices=["auto", "torch", "shared", "ort_fp32", "ort_int8", "ort_mixed"],
        default="auto",
    )
    args = cli.parse_args()
    torch.set_num_threads(1)
    body = getpass("문자 > ") if sys.stdin.isatty() else sys.stdin.read()
    print(json.dumps(predict(args.model, args.seed, body, args.method, args.runtime)))
