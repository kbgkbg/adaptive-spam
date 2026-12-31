"""Fold Tiny's unscaled B(A(x)) into Q/V weights in a detached CPU copy."""

import copy
from statistics import median
from time import perf_counter_ns

import torch
from torch import nn

from base.model import normalize
from base.probes import EXAMPLES

from .common import ROOT, SEEDS, dump
from .lora import BUDGETS
from .models import Projection
from .personal import tokens


@torch.no_grad()
def merged_copy(source):
    merged = copy.deepcopy(source).eval()
    count = 0
    for layer in merged.modules():
        if isinstance(layer, Projection) and layer.adapter is not None:
            a, b = layer.adapter
            if any(not isinstance(x, nn.Linear) or x.bias is not None for x in (a, b)):
                raise ValueError("Only bias-free linear LoRA factors are supported")
            layer.weight.add_(b.weight @ a.weight)
            layer.adapter = None
            count += 1
    if count != 4:
        raise ValueError("Expected two Q/V adapter pairs")
    return merged.requires_grad_(False)


@torch.inference_mode()
def compare():
    from .predict import restore

    torch.set_num_threads(1)
    report = []
    examples = [normalize(t)[0] for group in EXAMPLES.values() for t in group]
    examples += ["가", "가" * 512, "한글 test #", "🕊️", "abc"]
    for seed in SEEDS:
        for n in BUDGETS:
            model, ck = restore("tiny", seed, "lora41", n)
            merged = merged_copy(model)
            inputs = [tokens([text], ck["alphabet"], "cpu") for text in examples]
            checks = []
            for x in inputs:
                a, b = model(x), merged(x)
                torch.testing.assert_close(a, b, rtol=0, atol=1e-4)
                assert (a > ck["threshold"]).item() == (b > ck["threshold"]).item()
                checks.append((a - b).abs().item())
            result = {
                "seed": seed,
                "n": n,
                "cases": len(checks),
                "max_error": max(checks),
            }
            if n == 100:
                # Interleave both paths on each sample to reduce ordering effects.
                times = [[], []]
                for i in range(330):
                    x = inputs[i % len(inputs)]
                    for j in (i % 2, 1 - i % 2):
                        engine = (model, merged)[j]
                        start = perf_counter_ns()
                        engine(x)
                        duration = (perf_counter_ns() - start) / 1e6
                        if i >= 30:
                            times[j].append(duration)
                for label, values in zip(("adapter", "merged"), times, strict=True):
                    result[label] = {
                        "p50_ms": median(values),
                        "p95_ms": sorted(values)[284],
                    }
                print(result)
            report.append(result)
    dump(ROOT / "reports/lora_merge.json", report)


if __name__ == "__main__":
    compare()
