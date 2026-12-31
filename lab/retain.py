"""Preserve existing detections while learning from public or locked local feedback."""

import argparse
import copy
import json
import os
from hashlib import sha256
from pathlib import Path

import torch

from base.model import compact, normalize

from .common import ROOT, SEEDS, dump, measure
from .lora import Recipe, configure, split_public
from .missed import LOCAL, cohort, count, public_counts
from .packed import filename, load_packed
from .plm import PATH, Matrix, restore, tokenizer, verify
from .plm_adapt import LR, STEPS, WEIGHT, N, fit, projections, support
from .shallow import FAMILIES, checkpoint, load

MODELS = ("teacher", *FAMILIES)
PRIVATE = LOCAL / "retain"
REPORT = ROOT / "reports/retain.json"
POLICY = {
    "models": list(MODELS),
    "seeds": list(SEEDS),
    "ranks": [0, 8],
    "positives": N,
    "lr": LR,
    "steps": STEPS,
    "feedback": WEIGHT,
    "rule": "no-new-validation-fp-v1",
}


def protected_cut(base, old_cut, updated, new_cut, normal):
    """Guard only previously correct validation negatives. Strict > at inference."""
    if (
        base.shape != updated.shape
        or normal.shape != base.shape
        or normal.dtype != torch.bool
    ):
        raise ValueError("Unaligned validation scores")
    protected = updated[normal & (base <= old_cut)]
    if not protected.numel() or not torch.isfinite(protected).all():
        raise ValueError("Missing or invalid protected scores")
    return max(new_cut, protected.max().item())


def combine(base, old_cut, updated, extra_cut):
    return torch.maximum(base - old_cut, updated - extra_cut)


def base_model(name, seed, device):
    if name == "q12":
        return load_packed(seed, device)
    return restore(seed, device) if name == "teacher" else load(name, seed, device)


def fingerprint(name, seed):
    if name == "q12":
        path = filename(seed)
    else:
        path = (
            PATH / f"teacher_{seed}.pt" if name == "teacher" else checkpoint(name, seed)
        )
    return sha256(path.read_bytes()).hexdigest()


def save_adapter(model, name, seed, rank, cut, extra_cut, *, folder=PRIVATE):
    torch.save(
        {
            "weights": {
                k: v.detach().cpu()
                for k, v in model.named_parameters()
                if v.requires_grad
            },
            "sha": fingerprint(name, seed),
            "rank": rank,
            "cut": cut,
            "extra_cut": extra_cut,
        },
        folder / f"{name}_{seed}_r{rank}.pt",
    )


def load_adapter(name, seed, rank=8, *, base=None, folder=PRIVATE):
    state = torch.load(
        folder / f"{name}_{seed}_r{rank}.pt", map_location="cpu", weights_only=True
    )
    if state["sha"] != fingerprint(name, seed) or state["rank"] != rank:
        raise ValueError("Mismatched personal adapter")
    if base is None:
        model = projections(base_model(name, seed, "cpu")[0])
    else:
        # Share the frozen parameters, but keep distinct Q/V modules and heads.
        model = copy.deepcopy(base, {id(p): p for p in base.encoder.parameters()})
    configure(model, Recipe(rank, LR, True, WEIGHT, True))
    if {k for k, v in model.named_parameters() if v.requires_grad} != set(
        state["weights"]
    ):
        raise ValueError("Incomplete adapter")
    model.load_state_dict(state["weights"], strict=False)
    return model.eval(), state["cut"], state["extra_cut"]


class Retained(torch.nn.Module):
    """Compare signed margins. The head-only method needs one encoder pass."""

    def __init__(self, base, old, adapter, extra, rank):
        super().__init__()
        self.base, self.adapter = base, adapter
        self.old, self.extra, self.rank = old, extra, rank

    def forward(self, x):
        if self.rank:
            return combine(self.base(x), self.old, self.adapter(x), self.extra)
        z = self.base.features(x)
        return combine(
            self.base.head(z).flatten(),
            self.old,
            self.adapter.head(z).flatten(),
            self.extra,
        )


def inference(name, seed, method):
    if method == "base":
        return base_model(name, seed, "cpu")
    if method not in ("head", "lora", "head_retain", "lora_retain"):
        raise ValueError("Unknown adaptation method")
    rank = 8 if method.startswith("lora") else 0
    if not method.endswith("_retain"):
        model, cut, _ = load_adapter(name, seed, rank)
        return model, cut
    base, old = base_model(name, seed, "cpu")
    base = projections(base)
    adapter, _, extra = load_adapter(name, seed, rank, base=base)
    return Retained(base, old, adapter, extra, rank).eval(), 0.0


def experiment(part, tok, policy, path=None, public_control=False):
    feedback, replay, val, cal, _, ext, test, training, alerts = part
    positives = [normalize(t)[0] for k, t in feedback if k == "smishing"][:N]
    negatives = [normalize(t)[0] for k, t in feedback if k != "smishing"][:N]
    normal = [(k, t) for k, t in ext if k != "smishing"]
    external = [normalize(t)[0] for k, t in ext if k == "smishing"]
    targets = [normalize(t)[0] for _, t in normal] + [r.text for r in test] + external
    if path:
        plan, train, held, near = cohort(path)
        if plan != json.loads((LOCAL / "split.json").read_text()):
            raise ValueError("V4.2 split mismatch")
        validation = [t for t, _ in held]
        flags = [f for _, f in held]
        targets = train + validation + [compact(t) for t in validation] + targets
        if not public_control:
            positives = train
        PRIVATE.mkdir(exist_ok=True, mode=0o700)
    guard = Matrix([r.text for r in val] + [normalize(t)[0] for _, t in cal], tok)
    mask = torch.tensor([r.label == 0 for r in val] + [True] * len(cal), device="cuda")
    query = Matrix(targets, tok)
    rows = []
    for name in policy["models"]:
        for seed in SEEDS:
            base, old = base_model(name, seed, "cuda")
            base = projections(base)
            before = guard.score(base)
            baseline = query.score(base)
            extra = support(base, tok, training, alerts, replay, old)

            def record(
                method, scores, cut, name=name, seed=seed, old_hits=baseline > old
            ):
                pred = scores > cut
                metrics = (
                    public_counts(pred.tolist(), normal, test, external)
                    if not path
                    else count(
                        scores.tolist(),
                        cut,
                        old_hits[N : N + len(flags)].tolist(),
                        near,
                        flags,
                        normal,
                        test,
                        external,
                    )
                )
                tail = slice(-len(external), None)
                metrics.update(
                    external_lost=int((old_hits[tail] & ~pred[tail]).sum()),
                    external_new=int((~old_hits[tail] & pred[tail]).sum()),
                )
                rows.append(dict(name=name, seed=seed, method=method, **metrics))

            record("base", baseline, old)
            for rank in policy["ranks"]:
                label = "lora" if rank else "head"
                model = fit(base, tok, seed, rank, positives, negatives, extra)
                after = guard.score(model)
                cut = measure(val, cal, after.tolist())["cut"]
                extra_cut = protected_cut(before, old, after, cut, mask)
                if not torch.equal(
                    combine(before, old, after, extra_cut)[mask] > 0, before[mask] > old
                ):
                    raise ValueError("Validation false positive set changed")
                scores = query.score(model)
                record(label, scores, cut)
                record(
                    label + "_retain", combine(baseline, old, scores, extra_cut), 0.0
                )
                if path and not public_control:
                    save_adapter(model, name, seed, rank, cut, extra_cut)
                    loaded, c, d = load_adapter(name, seed, rank)
                    check = Matrix(positives + validation, tok, "cpu").score(loaded)
                    for threshold in (c, d):
                        if not torch.equal(
                            check > threshold, scores[: len(check)].cpu() > threshold
                        ):
                            raise ValueError("Adapter CPU replay mismatch")
            print(name, seed, "complete", flush=True)
    return {
        "policy": policy,
        "external": len(external),
        "alerts": len(normal),
        "auth": sum(k == "auth" for k, _ in normal),
        "runs": rows,
    }


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmed-spam", type=Path)
    parser.add_argument(
        "--packed", action="store_true", help="Use the 12-layer INT8 storage variant"
    )
    parser.add_argument(
        "--public-control",
        action="store_true",
        help="Evaluate matched public-only updates on the locked local split",
    )
    args = parser.parse_args()
    if args.public_control and not args.confirmed_spam:
        parser.error("--public-control requires the local evaluation file")
    policy = {**POLICY, "models": ["q12"]} if args.packed else POLICY
    report = REPORT.with_name("retain_packed.json") if args.packed else REPORT
    local = PRIVATE / ("packed.json" if args.packed else "aggregate.json")
    if args.public_control:
        local = local.with_name("control_" + local.name)
    if args.confirmed_spam:
        os.umask(0o077)
        if json.loads(report.read_text())["policy"] != policy:
            raise ValueError("Run public controls with the same settings first")
    verify()
    torch.set_num_threads(2)
    print(torch.cuda.get_device_name(), flush=True)
    results = experiment(
        split_public(), tokenizer(), policy, args.confirmed_spam, args.public_control
    )
    if args.public_control:
        public_rows = json.loads(report.read_text())["runs"]
        for row, expected in zip(results["runs"], public_rows, strict=True):
            if any(row[k] != v for k, v in expected.items()):
                raise ValueError(
                    "Public control does not reproduce the saved public counts"
                )
        results["training_source"] = "public"
    dump(local if args.confirmed_spam else report, results)


if __name__ == "__main__":
    run()
