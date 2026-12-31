"""Optimizer controls for V1 embedding weights and CNN learning-rate confounds."""

import random
import time

import torch

from base.model import BaseModel, compact, encode
from base.train import gpu_batch, predict

from .common import SEEDS, data, dump, measure
from .sweep import BATCH, EPOCHS, RUNS, Runner


def train_v1(examples, validation, y, val, cal, seed, mixed):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = BaseModel().cuda()
    net.embedding.sparse = False
    dense = list(net.encoder.parameters()) + list(net.head.parameters())
    opts = [torch.optim.AdamW(dense, lr=0.003)]
    if mixed:
        opts.append(torch.optim.Adagrad(net.embedding.parameters(), lr=0.18))
    else:
        opts[0].add_param_group({"params": list(net.embedding.parameters())})
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=((len(y) - y.sum()) / y.sum()).sqrt()
    )
    rows = list(range(len(y)))
    history = []
    t = time.perf_counter()
    for i in range(EPOCHS):
        net.train()
        rng.shuffle(rows)
        for start in range(0, len(rows), BATCH):
            ids = rows[start : start + BATCH]
            batch = [examples[j][int(rng.random() < 0.3)] for j in ids]
            net.zero_grad(set_to_none=True)
            loss = loss_fn(net(*gpu_batch(net, batch)), y[ids])
            loss.backward()
            for opt in opts:
                opt.step()
        scores = predict(net, validation)
        history.append(dict(epoch=i + 1, **measure(val, cal, scores)))
    name = "v1_mixed" if mixed else "v1_adamw"
    best = max(history, key=lambda a: (a["recall"], a["ap"], -a["fp"]))
    result = {
        "name": name,
        "seed": seed,
        "config": {"mixed": mixed},
        "seconds": time.perf_counter() - t,
        "best": best,
        "epochs": history,
    }
    dump(RUNS / f"{name}_{seed}.json", result)
    print(name, seed, best["recall"], flush=True)


def main():
    torch.set_num_threads(2)
    runner = Runner()
    for seed in SEEDS:
        for opt in ["sgd", "adagrad"]:
            runner.run(opt + "_fixed", {"opt": opt, "lr": 0.002}, seed)
    train, val, cal = data()
    examples = [(encode(r.text), encode(compact(r.text))) for r in train]
    validation = [encode(r.text) for r in val] + [encode(t) for _, t in cal]
    y = torch.tensor([r.label for r in train], dtype=torch.float, device="cuda")
    for seed in SEEDS:
        for mixed in (True, False):
            train_v1(examples, validation, y, val, cal, seed, mixed)


if __name__ == "__main__":
    main()
