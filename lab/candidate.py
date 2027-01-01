"""Read-only PC check of the frozen V2.1 checkpoint and its fixed-width export."""

from hashlib import sha256
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort
import torch

from base.model import compact, normalize
from base.predict import load_model

from .common import OUT, ROOT, dump, encode
from .ko_auth import FILE, NEW, read, select
from .lora import split_public
from .plm_predict import decide
from .transactions import select as extra


def infer(session, ids, cut, body):
    text, intl = normalize(body)
    scores = []
    views = []
    for t in [text, compact(text)] if intl else [text]:
        tokens = encode(t, ids)
        x = np.zeros((1, 514), dtype=np.int32)
        x[0, : len(tokens)] = tokens
        logit, vector = session.run(["logit", "features"], {"tokens": x})
        scores.append(logit.item())
        views.append((t, logit.item(), vector))
    return decide(scores, cut), views


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    part = split_public()
    groups = {
        "public_test": [r.text for r in part[6]],
        "reference": [t for _, t in part[5]],
        "transactions": [r.text for r in extra(part)[0]],
        "ko_auth": [r.text for r in select(read(FILE)) if r.source in NEW],
    }
    model, cut = load_model("v2.1")
    onnx = OUT / "v21.onnx"
    files = [ROOT / "artifacts/cnn_v21.pt", onnx]
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 1
    settings.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx), settings, providers=["CPUExecutionProvider"]
    )
    ids = model.ids
    for t in groups["public_test"][:100]:
        infer(session, ids, cut, t)
    result = {
        "checkpoint": "v2.1",
        "cut": cut,
        "parameters": sum(p.numel() for p in model.parameters()),
        "artifacts": {
            f.name: {
                "bytes": f.stat().st_size,
                "sha256": sha256(f.read_bytes()).hexdigest(),
            }
            for f in files
        },
        "groups": {},
    }
    for k, bodies in groups.items():
        times = []
        max_vector = max_score = 0.0
        mismatches = views = 0
        for body in bodies:
            start = perf_counter_ns()
            decision, outputs = infer(session, ids, cut, body)
            times.append((perf_counter_ns() - start) / 1e6)
            reference = []
            for t, score, vector in outputs:
                views += 1
                if not np.isfinite(score) or not np.isfinite(vector).all():
                    raise ValueError("Nonfinite output")
                z = model.features(model.encode(t).unsqueeze(0))
                raw = model.head(z).item()
                reference.append(raw)
                max_score = max(max_score, abs(raw - score))
                max_vector = max(max_vector, float(np.max(np.abs(z.numpy() - vector))))
            mismatches += decision != decide(reference, cut)
        if mismatches or max(max_score, max_vector) > 1e-4:
            raise ValueError("Decision or vector mismatch")
        result["groups"][k] = {
            "n": len(bodies),
            "views": views,
            "decision_changes": mismatches,
            "max_logit_error": max_score,
            "max_feature_error": max_vector,
            "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
        }
    return result


if __name__ == "__main__":
    dump(ROOT / "reports/candidate.json", run())
