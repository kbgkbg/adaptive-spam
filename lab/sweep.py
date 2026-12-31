"""Validation-only GPU experiments. Checkpoints and histories stay local."""

import copy
import json
import math
import time

import numpy as np
import optuna
import torch
from torch.nn import functional as F

from base.cnn import vocabulary
from base.model import compact

from .common import OUT, SEEDS, data, dump, encode, measure
from .models import build

BATCH = 512
EPOCHS = 5
RUNS = OUT / "runs"
RUNS.mkdir(exist_ok=True)


def variants():
    yield "reference", {}
    for name, lr in [("sgd", 0.05), ("adam", 0.002), ("adagrad", 0.02)]:
        yield name, {"opt": name, "lr": lr}
    for name in ("step", "cosine", "warmcos", "plateau"):
        yield name, {"schedule": name}
    for key, values in {
        "loss": ["bce", "focal", "oversample", "hard"],
        "dim": [32, 64, 128],
        "kernels": [[3], [5], [7]],
        "dropout": [0.0, 0.1, 0.5],
        "activation": ["relu"],
        "pool": ["max", "mean"],
    }.items():
        for v in values:
            yield f"{key}-{v[0] if isinstance(v, list) else v}", {key: v}
    yield "tiny", {"model": "tiny", "lr": 0.001, "schedule": "warmcos"}


def criterion(z, y, kind, weight):
    raw = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    if kind == "focal":
        return (raw * (1 - torch.exp(-raw)).square()).mean()
    if kind == "hard":
        # Double the loss on the hardest 10% of the batch among negatives.
        return raw.mean() + ((1 - y) * raw).topk(
            max(1, len(y) // 10)
        ).values.sum() / len(y)
    if kind == "weighted":
        return (raw * (1 + y * (weight - 1))).mean()
    return raw.mean()


def optimizer(model, cfg):
    key = cfg.get("opt", "adamw")
    cls = {
        "adamw": torch.optim.AdamW,
        "adam": torch.optim.Adam,
        "sgd": torch.optim.SGD,
        "adagrad": torch.optim.Adagrad,
    }[key]
    return cls(
        model.parameters(),
        lr=cfg.get("lr", 0.002),
        weight_decay=0.01,
        **({"momentum": 0.9} if key == "sgd" else {}),
    )


def schedule(opt, name):
    lr = torch.optim.lr_scheduler
    if name == "plateau":
        return lr.ReduceLROnPlateau(opt, mode="max", patience=0, factor=0.5)
    if name == "cosine":
        return lr.CosineAnnealingLR(opt, EPOCHS)
    if name == "step":
        return lr.StepLR(opt, 2, 0.5)
    if name == "warmcos":
        return lr.LambdaLR(
            opt,
            lambda i: (
                0.25
                if i == 0
                else 0.5 * (1 + math.cos(math.pi * (i - 1) / (EPOCHS - 1)))
            ),
        )
    return None


class Runner:
    def __init__(self):
        train, self.val, self.cal = data()
        self.abc = vocabulary(train)
        ids = {c: i for i, c in enumerate(self.abc, 4)}

        def matrix(texts):
            out = np.zeros((len(texts), 514), dtype=np.int32)
            lengths = []
            for i, t in enumerate(texts):
                a = encode(t, ids)
                out[i, : len(a)] = a
                lengths.append(len(a))
            return torch.from_numpy(out).cuda(), np.array(lengths)

        self.x, self.lengths = matrix([r.text for r in train])
        self.folded, _ = matrix([compact(r.text) for r in train])
        self.target = np.array([r.label for r in train], dtype="float32")
        self.y = torch.from_numpy(self.target).cuda()
        self.weight = math.sqrt((len(train) - self.target.sum()) / self.target.sum())
        self.v, self.vlen = matrix(
            [r.text for r in self.val] + [t for _, t in self.cal]
        )
        self.order = np.argsort(self.vlen)
        self.reverse = torch.tensor(np.argsort(self.order), device="cuda")

    @torch.inference_mode()
    def check(self, model):
        model.eval()
        preds = []
        for i in range(0, len(self.order), BATCH):
            ix = self.order[i : i + BATCH]
            preds.append(
                model(self.v[torch.as_tensor(ix, device="cuda"), : self.vlen[ix].max()])
            )
        return measure(self.val, self.cal, torch.cat(preds)[self.reverse].tolist())

    def run(self, name, cfg, seed):
        stem = RUNS / f"{name}_{seed}"
        path = (
            stem.with_suffix(".json")
            if "." not in stem.name
            else RUNS / (stem.name + ".json")
        )
        if path.exists():
            r = json.loads(path.read_text())
            if r["config"] != cfg:
                raise ValueError("Use a clean run directory for changed configurations")
            return r
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = build(len(self.abc) + 4, cfg).cuda()
        opt = optimizer(model, cfg)
        sched = schedule(opt, cfg.get("schedule"))
        kind = cfg.get("loss", "weighted")
        best = None
        history = []
        start = time.perf_counter()
        for epoch in range(EPOCHS):
            model.train()
            n = len(self.target)
            indices = rng.permutation(n)
            if kind == "oversample":
                p = np.where(self.target == 1, self.weight, 1.0).astype(float)
                indices = rng.choice(n, n, p=p / p.sum())
            # Randomize within length buckets. Keep compact and full views paired.
            seq = self.lengths[indices]
            buckets = np.searchsorted([48, 96, 192, 320], seq)
            ordered = indices[np.argsort(buckets, kind="stable")]
            batches = [ordered[i : i + BATCH] for i in range(0, n, BATCH)]
            rng.shuffle(batches)
            loss_sum = torch.zeros((), device="cuda")
            for i, ix in enumerate(batches):
                length = self.lengths[ix].max()
                idx = torch.as_tensor(ix, device="cuda")
                mask = torch.as_tensor(rng.random((len(ix), 1)) < 0.3, device="cuda")
                inputs = torch.where(
                    mask, self.folded[idx, :length], self.x[idx, :length]
                )
                opt.zero_grad(set_to_none=True)
                logits = model(inputs)
                loss = criterion(logits, self.y[idx], kind, self.weight)
                loss.backward()
                if not i and not all(
                    p.grad is not None and p.grad.is_cuda for p in model.parameters()
                ):
                    raise RuntimeError("Expected CUDA gradients")
                opt.step()
                loss_sum += loss.detach() * len(ix)
            report = self.check(model)
            report.update(
                epoch=epoch + 1, loss=loss_sum.item() / n, lr=opt.param_groups[0]["lr"]
            )
            history.append(report)
            rank = (report["recall"], report["ap"], -report["fp"])
            if best is None or rank > best[0]:
                best = rank, copy.deepcopy(model.state_dict()), report
            if sched is not None:
                if cfg.get("schedule") == "plateau":
                    sched.step(report["recall"])
                else:
                    sched.step()
        _, state, chosen = best
        result = {
            "name": name,
            "seed": seed,
            "config": cfg,
            "epochs": history,
            "best": chosen,
            "seconds": round(time.perf_counter() - start, 3),
            "parameters": sum(p.numel() for p in model.parameters()),
        }
        torch.save(
            {
                "state": {k: v.cpu() for k, v in state.items()},
                "alphabet": self.abc,
                "config": cfg,
                "threshold": chosen["cut"],
            },
            RUNS / (stem.name + ".pt"),
        )
        dump(path, result)
        print(name, seed, chosen["recall"], chosen["fp"], result["seconds"], flush=True)
        return result


def main():
    torch.set_num_threads(2)
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    runner = Runner()
    for seed in SEEDS:
        for name, cfg in variants():
            runner.run(name, cfg, seed)

    def objective(trial):
        cfg = {
            "lr": trial.suggest_float("lr", 0.0005, 0.005, log=True),
            "dim": trial.suggest_categorical("dim", [32, 48, 64, 128]),
            "dropout": trial.suggest_categorical("dropout", [0.0, 0.1, 0.25, 0.5]),
            "schedule": trial.suggest_categorical(
                "schedule", ["constant", "cosine", "warmcos", "step"]
            ),
            "pool": trial.suggest_categorical("pool", ["both", "max", "mean"]),
        }
        r = runner.run("search" + str(trial.number), cfg, SEEDS[0])
        return r["best"]["recall"]

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=2718, n_startup_trials=6),
    )
    study.optimize(objective, n_trials=12)
    best = study.best_trial
    for seed in SEEDS[1:]:
        runner.run("search" + str(best.number), best.params, seed)
    dump(
        OUT / "optuna.json",
        {
            "best": best.number,
            "config": best.params,
            "trials": [
                {"n": t.number, "score": t.value, "params": t.params}
                for t in study.trials
            ],
        },
    )


if __name__ == "__main__":
    main()
