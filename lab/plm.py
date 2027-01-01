"""Public-data KoELECTRA classifier. Only --fetch uses the network."""

import argparse
import copy
import math
import os
import time
from hashlib import sha256
from urllib.request import urlopen

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from base.model import compact

from .common import OUT, ROOT, SEEDS, data, dump, measure

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.setdefault("RAYON_NUM_THREADS", "4")
PATH = OUT / "koelectra"
REV = "7488f8db0f208beff4a1f3f9bb3ed04650a89ed7"
MODEL = "monologg/koelectra-small-v3-discriminator"
DIGESTS = {
    "config.json": "f243c4994815a04b20a084cd2ec24cc78326842d56a4923a8c6751ca0ea40c25",
    "tokenizer_config.json": "cd074f01387ed507bc657bebc91c9653874194ba612ceecffe72e6d5c631988c",
    "vocab.txt": "9f50b0a44b0272dcf78bfd7a52a0815588f69918bb87ec60b21ca235c5aa0eb4",
    "pytorch_model.bin": "cb3a73908dd25ea9f5ccac1aafc164b941339f11f3499ea6f1a08a8435bb7522",
}
MAXLEN = 256
BATCH = 128
EPOCHS = 3


def verify(fetch=False):
    PATH.mkdir(exist_ok=True)
    for name, digest in DIGESTS.items():
        path = PATH / name
        if fetch and not path.is_file():
            with urlopen(
                f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}", timeout=90
            ) as resp:
                raw = resp.read(60_000_000)
            if sha256(raw).hexdigest() != digest:
                raise ValueError(f"Invalid download: {name}")
            path.write_bytes(raw)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Wrong source version: {name}")


def tokenizer():
    from transformers import ElectraTokenizerFast

    return ElectraTokenizerFast(
        vocab_file=str(PATH / "vocab.txt"), do_lower_case=False, model_max_length=512
    )


class Teacher(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        from transformers import ElectraConfig, ElectraModel

        cfg = ElectraConfig.from_json_file(str(PATH / "config.json"))
        self.encoder = ElectraModel(cfg)
        if pretrained:
            state = torch.load(
                PATH / "pytorch_model.bin", weights_only=True, map_location="cpu"
            )
            weights = {
                k.removeprefix("electra."): v
                for k, v in state.items()
                if k.startswith("electra.") and k != "electra.embeddings.position_ids"
            }
            self.encoder.load_state_dict(weights, strict=True)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(cfg.hidden_size, 1))

    def features(self, x):
        return self.encoder(
            input_ids=x, attention_mask=x.ne(0).long()
        ).last_hidden_state[:, 0]

    def forward(self, x):
        return self.head(self.features(x)).flatten()


def restore(seed, device="cpu"):
    ck = torch.load(PATH / f"teacher_{seed}.pt", weights_only=True, map_location="cpu")
    if ck["revision"] != REV or ck["maxlen"] != MAXLEN or ck["seed"] != seed:
        raise ValueError("Incompatible teacher checkpoint")
    model = Teacher(False)
    model.load_state_dict(ck["state"])
    return model.eval().to(device), ck["cut"]


class Matrix:
    def __init__(self, texts, tok, device="cuda"):
        rows = tok(
            texts,
            truncation=True,
            max_length=MAXLEN,
            return_token_type_ids=False,
            return_attention_mask=False,
        )["input_ids"]
        self.lengths = np.array([len(r) for r in rows])
        a = np.zeros((len(texts), MAXLEN), dtype=np.int32)
        for i, r in enumerate(rows):
            a[i, : len(r)] = r
        self.ids = torch.from_numpy(a).to(device)

    def batch(self, ix, length=None):
        width = length or self.lengths[ix].max()
        ids = torch.as_tensor(ix, device=self.ids.device)
        return self.ids[ids, : ((int(width) + 7) // 8) * 8]

    @torch.inference_mode()
    def score(self, model, features=False):
        model.eval()
        order = np.argsort(self.lengths)
        batches = []
        for i in range(0, len(order), BATCH):
            x = self.batch(order[i : i + BATCH])
            batches.append(model.features(x) if features else model(x))
        out = torch.cat(batches)[
            torch.as_tensor(np.argsort(order), device=self.ids.device)
        ]
        if not out.isfinite().all():
            raise ValueError("Non-finite outputs")
        return out


def train_encoder(
    seed,
    model,
    full,
    fold,
    y,
    val,
    cal,
    guard,
    soft=None,
    *,
    row_weights=None,
    auxiliary=None,
):
    """Shared schedule, augmentation and validation for all encoder depths."""
    if row_weights is not None and (soft is not None or row_weights.shape != y.shape):
        raise ValueError("Row weights require aligned hard labels")
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 3e-5},
            {"params": model.head.parameters(), "lr": 3e-4},
        ],
        weight_decay=0.01,
    )
    steps = EPOCHS * math.ceil(len(y) / BATCH)
    warm = max(1, steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warm, (steps - i) / (steps - warm))
    )
    weight = ((len(y) - y.sum()) / y.sum()).sqrt()
    best = None
    history = []
    start = time.perf_counter()
    for epoch in range(EPOCHS):
        model.train()
        views = rng.random(len(y)) < 0.30
        lengths = np.where(views, fold.lengths, full.lengths)
        shuffled = rng.permutation(len(y))
        order = shuffled[np.argsort(lengths[shuffled] // 16, kind="stable")]
        batches = [order[i : i + BATCH] for i in range(0, len(y), BATCH)]
        rng.shuffle(batches)
        total = torch.zeros((), device="cuda")
        for i, ix in enumerate(batches):
            width = lengths[ix].max()
            x = torch.where(
                torch.as_tensor(views[ix, None], device="cuda"),
                fold.batch(ix, width),
                full.batch(ix, width),
            )
            target = y[torch.as_tensor(ix, device="cuda")]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model_logits = model(x)
                if soft is None:
                    loss = F.binary_cross_entropy_with_logits(
                        model_logits,
                        target,
                        pos_weight=weight,
                        weight=None
                        if row_weights is None
                        else row_weights[torch.as_tensor(ix, device=y.device)],
                    )
            if soft is not None:
                from .distill import objective

                targets, alpha = soft
                teacher = targets[views[ix].astype(np.int64), ix]
                loss = objective(model_logits.float(), target, weight, teacher, alpha)
            if auxiliary is not None and i % 8 == 0:
                loss = loss + auxiliary(model)
            loss.backward()
            if i == 0 and not all(
                p.grad is not None and p.grad.is_cuda for p in model.parameters()
            ):
                raise RuntimeError("Expected full CUDA fine-tuning")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
            total += loss.detach() * len(ix)
        result = measure(val, cal, guard.score(model).tolist())
        result.update(epoch=epoch + 1, loss=total.item() / len(y))
        history.append(result)
        key = (result["recall"], result["ap"], -result["fp"])
        if best is None or key > best[0]:
            best = key, copy.deepcopy(model.state_dict()), result
        print(seed, epoch + 1, result, flush=True)
    _, state, chosen = best
    model.load_state_dict(state)
    return history, chosen, round(time.perf_counter() - start, 2)


def fit(seed, full, fold, y, val, cal, guard):
    torch.manual_seed(seed)
    model = Teacher().cuda()
    history, chosen, seconds = train_encoder(
        seed, model, full, fold, y, val, cal, guard
    )
    cut = chosen["cut"]
    file = PATH / f"teacher_{seed}.pt"
    torch.save(
        {
            "state": {k: v.cpu() for k, v in model.state_dict().items()},
            "seed": seed,
            "cut": cut,
            "revision": REV,
            "maxlen": MAXLEN,
        },
        file,
    )
    loaded, _ = restore(seed, "cuda")
    assert measure(val, cal, guard.score(loaded).tolist()) == {
        k: v for k, v in chosen.items() if k not in ("epoch", "loss")
    }
    return {
        "seed": seed,
        "validation": history,
        "best": chosen,
        "parameters": sum(p.numel() for p in model.parameters()),
        "bytes": file.stat().st_size,
        "seconds": seconds,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    opts = p.parse_args()
    verify(opts.fetch)
    torch.set_num_threads(3)
    print(torch.cuda.get_device_name(), flush=True)
    train, val, cal = data()
    tok = tokenizer()
    full = Matrix([r.text for r in train], tok)
    fold = Matrix([compact(r.text) for r in train], tok)
    guard = Matrix([r.text for r in val] + [t for _, t in cal], tok)
    y = torch.tensor([r.label for r in train], device="cuda", dtype=torch.float32)
    print("public rows", len(train), len(val), len(cal), flush=True)
    results = []
    for seed in SEEDS:
        row = fit(seed, full, fold, y, val, cal, guard)
        dump(PATH / f"teacher_{seed}.json", row)
        results.append(row)
    dump(
        ROOT / "reports/koelectra.json",
        {
            "source": MODEL,
            "revision": REV,
            "maxlen": MAXLEN,
            "training": len(train),
            "batch": BATCH,
            "runs": results,
        },
    )


if __name__ == "__main__":
    main()
