"""Matched public-only CharacterCNN training with and without teacher supervision."""

import copy
import time

import numpy as np
import torch
from torch.nn import functional as F

from base.cnn import CharacterCNN, vocabulary
from base.model import compact

from .common import ROOT, SEEDS, data, dump, measure
from .lora import Scorer
from .personal import tokens
from .plm import PATH, Matrix, restore, tokenizer, verify

BATCH = 256
TEMP = 2.0
ALPHA = 0.3


def objective(logits, labels, weight, teacher, alpha):
    hard = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=weight)
    if alpha == 0:
        return hard
    # Bernoulli KL, equivalent gradient to soft BCE; T^2 preserves the gradient scale.
    t = teacher.detach() / TEMP
    s = logits / TEMP
    p = t.sigmoid()
    kl = p * (F.logsigmoid(t) - F.logsigmoid(s)) + (1 - p) * (
        F.logsigmoid(-t) - F.logsigmoid(-s)
    )
    return hard * (1 - alpha) + alpha * TEMP**2 * kl.mean()


def load_student(name, seed, device="cpu"):
    ck = torch.load(PATH / f"{name}_{seed}.pt", weights_only=True, map_location="cpu")
    if ck["name"] != name or ck["seed"] != seed:
        raise ValueError("Student version mismatch")
    net = CharacterCNN(ck["alphabet"])
    net.load_state_dict(ck["state"])
    return net.eval().to(device), ck["cut"]


def train_student(seed, alpha, abc, views, y, teacher, guard, val, cal):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CharacterCNN(abc).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    weight = ((len(y) - y.sum()) / y.sum()).sqrt()
    best = None
    history = []
    start = time.perf_counter()
    for epoch in range(8):
        model.train()
        order = rng.permutation(len(y))
        loss_sum = torch.zeros((), device="cuda")
        for i in range(0, len(order), BATCH):
            ix = torch.as_tensor(order[i : i + BATCH], device="cuda")
            view = torch.as_tensor(
                (rng.random(len(ix)) < 0.30).astype(np.int64), device="cuda"
            )
            opt.zero_grad(set_to_none=True)
            logits = model(views[view, ix])
            loss = objective(logits, y[ix], weight, teacher[view, ix], alpha)
            loss.backward()
            if not i and not all(
                p.grad is not None and p.grad.is_cuda for p in model.parameters()
            ):
                raise RuntimeError("Expected CUDA gradients")
            opt.step()
            loss_sum += loss.detach() * len(ix)
        model.eval()
        row = measure(val, cal, guard(model))
        row.update(epoch=epoch + 1, loss=loss_sum.item() / len(y))
        history.append(row)
        key = (row["recall"], row["ap"], -row["fp"])
        if best is None or key > best[0]:
            best = (key, copy.deepcopy(model.state_dict()), row)
    _, state, chosen = best
    name = "kd" if alpha else "control"
    path = PATH / f"{name}_{seed}.pt"
    torch.save(
        {
            "name": name,
            "alphabet": abc,
            "seed": seed,
            "state": {k: v.cpu() for k, v in state.items()},
            "cut": chosen["cut"],
        },
        path,
    )
    reloaded, cut = load_student(name, seed, "cuda")
    check = measure(val, cal, guard(reloaded))
    assert cut == check["cut"] and all(chosen[k] == v for k, v in check.items())
    print(name, seed, chosen, flush=True)
    return {
        "seed": seed,
        "name": name,
        "alpha": alpha,
        "best": chosen,
        "validation": history,
        "parameters": sum(p.numel() for p in model.parameters()),
        "bytes": path.stat().st_size,
        "seconds": round(time.perf_counter() - start, 2),
    }


def run():
    verify()
    torch.set_num_threads(3)
    print(torch.cuda.get_device_name(), flush=True)
    train, val, cal = data()
    tok = tokenizer()
    abc = vocabulary(train)
    full = [r.text for r in train]
    both = full + [compact(t) for t in full]
    teacher_inputs = Matrix(both, tok)
    views = tokens(both, abc, "cuda").reshape(2, len(train), -1)
    y = torch.tensor([r.label for r in train], device="cuda", dtype=torch.float32)
    guard = Scorer([r.text for r in val] + [t for _, t in cal], abc)
    runs = []
    for seed in SEEDS:
        teacher, _ = restore(seed, "cuda")
        targets = teacher_inputs.score(teacher).reshape(2, len(train)).clone()
        del teacher
        for alpha in (0.0, ALPHA):
            runs.append(
                train_student(seed, alpha, abc, views, y, targets, guard, val, cal)
            )
    dump(
        ROOT / "reports/distill.json",
        {"temperature": TEMP, "batch": BATCH, "runs": runs},
    )


if __name__ == "__main__":
    run()
