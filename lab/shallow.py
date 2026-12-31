"""Train matched four-layer KoELECTRA students with public examples only."""

import torch
from torch import nn

from base.model import compact

from .common import ROOT, SEEDS, data, dump, measure
from .distill import ALPHA, TEMP
from .plm import (
    MAXLEN,
    PATH,
    REV,
    Matrix,
    Teacher,
    restore,
    tokenizer,
    train_encoder,
    verify,
)

LAYERS = (0, 4, 7, 11)
FAMILIES = ("hard4", "kd4")


def truncate(model):
    layers = model.encoder.encoder
    layers.layer = nn.ModuleList(layers.layer[i] for i in LAYERS)
    model.encoder.config.num_hidden_layers = len(LAYERS)
    return model


def checkpoint(name, seed):
    if name not in FAMILIES:
        raise ValueError("Unknown student")
    return PATH / f"{name}_{seed}.pt"


def metadata(name, seed):
    return {
        "name": name,
        "seed": seed,
        "layers": LAYERS,
        "revision": REV,
        "maxlen": MAXLEN,
    }


def load(name, seed, device="cpu"):
    ck = torch.load(checkpoint(name, seed), map_location="cpu", weights_only=True)
    if ck["config"] != metadata(name, seed):
        raise ValueError("Student version mismatch")
    model = truncate(Teacher(False))
    model.load_state_dict(ck["state"])
    return model.eval().to(device), ck["cut"]


def run():
    verify()
    torch.set_num_threads(3)
    print(torch.cuda.get_device_name(), flush=True)
    train, val, cal = data()
    tok = tokenizer()
    full = Matrix([r.text for r in train], tok)
    fold = Matrix([compact(r.text) for r in train], tok)
    guard = Matrix([r.text for r in val] + [t for _, t in cal], tok)
    y = torch.tensor([r.label for r in train], device="cuda", dtype=torch.float32)
    results = []
    for seed in SEEDS:
        teacher, _ = restore(seed, "cuda")
        targets = torch.stack([inputs.score(teacher) for inputs in (full, fold)])
        del teacher
        for name in FAMILIES:
            torch.manual_seed(seed)
            model = truncate(Teacher()).cuda()
            soft = (targets, ALPHA) if name == "kd4" else None
            history, chosen, seconds = train_encoder(
                seed, model, full, fold, y, val, cal, guard, soft
            )
            # Serialize rounded weights only. All evaluation runs use FP32 math.
            model.half().float()
            validation = measure(val, cal, guard.score(model).tolist())
            path = checkpoint(name, seed)
            torch.save(
                {
                    "config": metadata(name, seed),
                    "state": model.cpu().half().state_dict(),
                    "cut": validation["cut"],
                },
                path,
            )
            reloaded, cut = load(name, seed, "cuda")
            if (
                measure(val, cal, guard.score(reloaded).tolist()) != validation
                or cut != validation["cut"]
            ):
                raise ValueError("Student round-trip mismatch")
            results.append(
                {
                    "name": name,
                    "seed": seed,
                    "history": history,
                    "best": chosen,
                    "stored": validation,
                    "seconds": seconds,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "bytes": path.stat().st_size,
                }
            )
            print(name, seed, validation, flush=True)
    dump(
        ROOT / "reports/shallow.json",
        {
            "layers": LAYERS,
            "training": len(train),
            "alpha": ALPHA,
            "temperature": TEMP,
            "runs": results,
        },
    )


if __name__ == "__main__":
    run()
