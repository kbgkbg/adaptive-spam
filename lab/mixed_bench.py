"""Interleave three ONNX paths on the same pretokenized public messages."""

import argparse
import os
import random
import time

import numpy as np
import torch

from base.data import split

from .branch import Branch, graph, quantize, session
from .branch_bench import profile
from .branch_eval import inputs, paired
from .common import ROOT, SEEDS, dump
from .mixed import mixed_graph
from .mixed_select import POLICY, locked
from .plm import Matrix, tokenizer, verify
from .retain import PRIVATE


def run(private):
    verify()
    torch.set_num_threads(1)
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    keep = locked()
    seed = SEEDS[0]
    examples = random.Random(seed).sample([r.text for r in split()[0]["test"]], 400)
    cases = inputs(Matrix(examples, tokenizer(), "cpu"))
    fp = graph(Branch(paired(seed, private)))
    hybrid = mixed_graph(fp, keep)
    stats = {
        "seed": seed,
        "keep": keep,
        "policy": POLICY,
        "warmup": 100,
        "samples_per_round": 300,
    }
    if not private:
        stats["operators"] = profile(hybrid, cases[0])
    engines = {
        "fp32": session(fp),
        "mixed": session(hybrid),
        "int8": session(quantize(fp)),
    }
    names = list(engines)
    times = {k: [] for k in names}
    for rep in range(3):
        for i, x in enumerate(cases):
            shift = (i + rep) % len(names)
            args = {"tokens": x}
            for k in names[shift:] + names[:shift]:
                start = time.perf_counter_ns()
                output = engines[k].run(None, args)[0]
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if not np.isfinite(output).all():
                    raise ValueError("Non-finite model output")
                if i >= 100:
                    times[k].append(elapsed)
    stats["runs"] = {
        k: {
            "p50_p95_ms": np.percentile(v, [50, 95]).tolist(),
            "round_medians_ms": np.median(np.reshape(v, (3, 300)), axis=1).tolist(),
        }
        for k, v in times.items()
    }
    path = (
        PRIVATE / "mixed_bench.json" if private else ROOT / "reports/mixed_bench.json"
    )
    dump(path, stats)
    print("finished", path.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--personal",
        action="store_true",
        help="Use the existing local adapter on public inputs",
    )
    personal = parser.parse_args().personal
    if personal:
        os.umask(0o077)
    run(personal)
