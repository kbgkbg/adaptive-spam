"""Row-wise INT8 storage for the original teacher. Decode once to FP32."""

import torch

from base.model import normalize

from .common import ROOT, SEEDS, data, dump, measure
from .plm import MAXLEN, PATH, REV, Matrix, Teacher, restore, tokenizer, verify
from .plm_eval import evaluate, perturb, public_sets, time_cpu


def encode(tensor):
    if tensor.ndim != 2:
        return tensor
    scale = tensor.abs().amax(dim=1, keepdim=True) / 127.0
    scale = torch.where(scale > 0, scale, 1.0)
    return (torch.round(tensor / scale).clamp(-127, 127).to(torch.int8), scale)


def decode(value):
    if isinstance(value, tuple):
        q, scale = value
        if q.dtype != torch.int8 or scale.shape != (len(q), 1):
            raise ValueError("Invalid row scales")
        return q.float() * scale
    return value


def filename(seed):
    return PATH / f"q12_{seed}.pt"


def load_packed(seed, device="cpu"):
    ck = torch.load(filename(seed), map_location="cpu", weights_only=True)
    if ck["config"] != (REV, MAXLEN, seed):
        raise ValueError("Incompatible packed model")
    model = Teacher(False)
    model.load_state_dict({k: decode(v) for k, v in ck["packed"].items()})
    return model.eval().to(device), ck["cut"]


def run():
    verify()
    torch.set_num_threads(1)
    _, val, cal = data()
    tok = tokenizer()
    guard = Matrix([r.text for r in val] + [t for _, t in cal], tok)
    test, normal, positive = public_sets()
    inputs = [r.text for r in test]
    texts = [normalize(t)[0] for _, t in positive]
    query = Matrix(
        inputs
        + [normalize(t)[0] for _, t in normal]
        + texts
        + [perturb(t) for t in texts],
        tok,
    )
    results = []
    for seed in SEEDS:
        net, old = restore(seed)
        packed = {k: encode(v) for k, v in net.state_dict().items()}
        net.load_state_dict({k: decode(v) for k, v in packed.items()})
        valid = measure(val, cal, guard.score(net.cuda()).tolist())
        torch.save(
            {"config": (REV, MAXLEN, seed), "cut": valid["cut"], "packed": packed},
            filename(seed),
        )
        model, cut = load_packed(seed, "cuda")
        if measure(val, cal, guard.score(model).tolist()) != valid:
            raise ValueError("Packed replay mismatch")
        logits = query.score(model).tolist()
        row = {
            "seed": seed,
            "bytes": filename(seed).stat().st_size,
            "validation": valid,
            "original_cut": evaluate(test, normal, positive, logits, old),
            "recalibrated": evaluate(test, normal, positive, logits, cut),
        }
        if seed == SEEDS[0]:
            row["forward_ms_p50_p95"] = time_cpu(model, inputs, tok)
        results.append(row)
        print(seed, row["bytes"], row["recalibrated"]["smishing_tp"], flush=True)
    dump(
        ROOT / "reports/packed.json",
        {"format": "INT8 per matrix row, FP32 inference", "runs": results},
    )


if __name__ == "__main__":
    run()
