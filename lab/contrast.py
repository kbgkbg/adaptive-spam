"""Training-only supervised contrast on balanced OTP batches at 10% augmentation."""

from random import Random

import torch
from torch.nn import functional as F

from base.model import compact

from .common import ROOT, SEEDS, data, dump
from .factors import RUNS, fit_arm
from .otp_train import mentions, trusted
from .plm import Matrix, tokenizer, verify
from .rates import subsets

ARMS = ("auth_bce", "auth_supcon", "auth_joint")
TRAINING = ROOT / "reports/contrast_training.json"
PER_CLASS = 16
TEMPERATURE = 0.1


def pools(rows):
    groups = [{}, {}]
    for r in rows:
        if trusted(r) or (r.label == 1 and mentions(r.text)):
            groups[r.label].setdefault(compact(r.text), r.text)
    conflict = groups[0].keys() & groups[1].keys()
    return [[t for k, t in group.items() if k not in conflict] for group in groups]


def supervised_contrast(features, labels, temperature=TEMPERATURE):
    if (
        temperature <= 0
        or features.ndim != 2
        or labels.shape != (len(features),)
        or len(features) < 2
    ):
        raise ValueError("Expected aligned embeddings and positive temperature")
    z = F.normalize(features.float(), dim=-1)
    logits = z @ z.T / temperature
    same = labels[:, None].eq(labels[None, :])
    eye = torch.eye(len(labels), device=z.device, dtype=torch.bool)
    pos = same & ~eye
    log_probs = logits - logits.masked_fill(eye, -torch.inf).logsumexp(
        dim=1, keepdim=True
    )
    sizes = pos.sum(1)
    per_anchor = -(pos * log_probs).sum(1) / sizes.clamp_min(1)
    return per_anchor.sum() / sizes.gt(0).sum().clamp_min(1)


class Auxiliary:
    def __init__(self, arm, seed, groups, tok):
        if arm not in ARMS or min(map(len, groups)) < PER_CLASS:
            raise ValueError("Insufficient OTP groups or unknown loss")
        self.rng = Random(seed + 729)
        self.arm = arm
        self.groups = [Matrix(g, tok) for g in groups]
        self.labels = torch.arange(
            2, device="cuda", dtype=torch.float32
        ).repeat_interleave(PER_CLASS)
        self.calls = 0

    def __call__(self, model):
        # All arms use the same inputs, dropout draws and extra forward pass.
        self.calls += 1
        idx = [self.rng.sample(range(len(g.ids)), PER_CLASS) for g in self.groups]
        width = max(g.lengths[ix].max() for g, ix in zip(self.groups, idx, strict=True))
        x = torch.cat(
            [g.batch(ix, width) for g, ix in zip(self.groups, idx, strict=True)]
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features = model.features(x)
            logits = model.head(features).flatten()
        bce = F.binary_cross_entropy_with_logits(logits.float(), self.labels)
        contrast = supervised_contrast(features, self.labels)
        return (0.25 if self.arm != "auth_supcon" else 0.0) * bce + (
            0.05 if self.arm != "auth_bce" else 0.0
        ) * contrast


def train():
    verify()
    torch.set_num_threads(3)
    RUNS.mkdir(exist_ok=True)
    rows, val, cal = data()
    texts = next(t for rate, t in subsets(rows) if rate == 10)
    groups = pools(rows)
    tok = tokenizer()
    full = Matrix(texts, tok)
    fold = Matrix([compact(r.text) for r in rows], tok)
    guard = Matrix([r.text for r in val] + [t for _, t in cal], tok)
    y = torch.tensor([r.label for r in rows], dtype=torch.float32, device="cuda")
    changed = sum(t != r.text for t, r in zip(texts, rows, strict=True))
    if changed != 4345:
        raise ValueError("10% cohort changed")
    info = {
        "training": len(rows),
        "pool_sizes": list(map(len, groups)),
        "temperature": TEMPERATURE,
        "per_class": PER_CLASS,
        "runs": [],
    }
    print(torch.cuda.get_device_name(), info, flush=True)
    for arm in ARMS:
        for seed in SEEDS:
            aux = Auxiliary(arm, seed, groups, tok)
            trial = fit_arm(
                arm, seed, changed, full, fold, y, val, cal, guard, auxiliary=aux
            )
            info["runs"].append(trial | {"aux_steps": aux.calls})
            dump(RUNS / "contrast_progress.json", info)
    dump(TRAINING, info)


if __name__ == "__main__":
    train()
