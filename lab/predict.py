"""Use a local study checkpoint or a simulated feedback adapter. No input logging."""

import argparse
import json
import sys
from getpass import getpass

import torch

from base.model import compact, normalize

from .common import OUT, SEEDS
from .personal import attach, load, tokens


def restore(which, seed, method, n):
    if which == "tuned":
        trial = json.loads((OUT / "optuna.json").read_text())["best"]
        which = f"search{trial}"
    stem = f"{which}_{seed}"
    model, ck = load(stem)
    if method == "lora41":
        from .lora import LAB, Recipe, base_hash, configure

        if which != "tiny":
            raise ValueError("V4.1 requires a Tiny checkpoint")
        saved = torch.load(
            LAB / f"{stem}_{n}.pt", map_location="cpu", weights_only=True
        )
        if saved["base_sha256"] != base_hash(seed) or saved["feedback_count"] != n:
            raise ValueError("Adapter and base version or feedback count mismatch")
        configure(model, Recipe(**saved["config"]))
        keys = {k for k, p in model.named_parameters() if p.requires_grad}
        if keys != set(saved["weights"]):
            raise ValueError("Invalid adapter weights")
        model.load_state_dict(saved["weights"], strict=False)
        ck["threshold"] = saved["cut"]
    elif method != "frozen":
        if which != "tiny":
            raise ValueError("The simulated adapter requires its own Tiny base")
        adapter = torch.load(
            OUT / f"{stem}_{method}_{n}.pt", map_location="cpu", weights_only=True
        )
        if adapter["base"] != stem:
            raise ValueError("Mismatched adapter")
        attach(model, adapter["rank"])
        if set(adapter["weights"]) != {
            k for k, p in model.named_parameters() if p.requires_grad
        }:
            raise ValueError("Missing or unexpected weights")
        model.load_state_dict(adapter["weights"], strict=False)
    return model.eval(), ck


@torch.inference_mode()
def classify(model, ck, body):
    text, international = normalize(body)
    if not compact(text):
        return {"action": "allow"}
    x = tokens(
        [text, compact(text)] if international else [text], ck["alphabet"], "cpu"
    )
    scores = model(x).tolist()
    cut = ck["threshold"]
    decision = (
        "spam"
        if scores[0] > cut
        else ("review" if international and scores[1] > cut else "allow")
    )
    return {"action": decision, "logit": round(scores[0], 4), "cut": round(cut, 4)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=["reference", "tiny", "tuned"], default="tuned"
    )
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument(
        "--method",
        choices=["frozen", "head", "lora4", "lora8", "lora41"],
        default="frozen",
    )
    parser.add_argument(
        "--feedback", type=int, choices=[5, 10, 30, 50, 100], default=100
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Fold Tiny LoRA into a separate in-memory model",
    )
    args = parser.parse_args()
    if args.merge and args.method not in ("lora4", "lora8", "lora41"):
        parser.error("--merge requires LoRA")
    torch.set_num_threads(1)
    model, ck = restore(args.model, args.seed, args.method, args.feedback)
    if args.merge:
        from .lora_merge import merged_copy

        model = merged_copy(model)
    body = getpass("문자 > ") if sys.stdin.isatty() else sys.stdin.read()
    print(json.dumps(classify(model, ck, body)))
