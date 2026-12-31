"""Single-core, batch-one comparison using public inputs and a public adapter."""

import json
import os
import random
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from base.data import split

from .branch import SharedDecision, graph, quantize, session
from .branch_eval import inputs, paired
from .common import ROOT, SEEDS, dump
from .plm import Matrix, tokenizer, verify


def profile(q, x):
    with tempfile.TemporaryDirectory() as directory:
        engine = session(q, profile_prefix=Path(directory) / "public")
        engine.run(None, {"tokens": x})
        events = json.loads(Path(engine.end_profiling()).read_text())
    operators = Counter(
        e["args"]["op_name"]
        for e in events
        if e.get("cat") == "Node"
        and e.get("args", {}).get("provider") == "CPUExecutionProvider"
    )
    if not any("Integer" in k or "DynamicQuantizeMatMul" in k for k in operators):
        raise ValueError("CPU profile does not show integer matrix multiplication")
    return dict(operators)


@torch.inference_mode()
def run():
    verify()
    torch.set_num_threads(1)
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    examples = random.Random(SEEDS[0]).sample([r.text for r in split()[0]["test"]], 400)
    cases = inputs(Matrix(examples, tokenizer(), "cpu"))
    pair = paired(SEEDS[0], False)
    shared = SharedDecision(pair)
    fp = graph(shared.branch)
    q = quantize(fp)
    ops = profile(q, cases[0])
    f, i = session(fp), session(q)

    def ort(engine, x):
        a, b = engine.run(None, {"tokens": x})[0][0]
        return max(a - pair.old, b - pair.extra)

    times = {k: [] for k in ("serial", "shared", "ort_fp32", "ort_int8_fixed")}
    outputs = {k: [] for k in times}
    for n, x in enumerate(cases):
        t = torch.from_numpy(x)
        order = list(times)
        for k in order[n % 4 :] + order[: n % 4]:
            start = time.perf_counter_ns()
            if k == "serial":
                margin = pair(t).item()
            elif k == "shared":
                margin = shared(t).item()
            else:
                margin = ort(f if k == "ort_fp32" else i, x)
            duration = (time.perf_counter_ns() - start) / 1e6
            outputs[k].append(margin)
            if n >= 100:
                times[k].append(duration)
    rows = {}
    reference = np.array(outputs["serial"])
    for key, durations in times.items():
        values = np.array(outputs[key])
        rows[key] = {
            "p50_p95_ms": np.percentile(durations, [50, 95]).tolist(),
            "flips": int(np.sum((values > 0) != (reference > 0))),
            "max_margin_error": float(np.abs(values - reference).max()),
        }
    if rows["shared"]["flips"]:
        raise ValueError("Shared path diverged")
    print(rows)
    dump(
        ROOT / "reports/branch_bench.json",
        {
            "seed": SEEDS[0],
            "warmup": 100,
            "samples": 300,
            "threads": 1,
            "batch": 1,
            "runs": rows,
            "cpu_int8_operators": ops,
        },
    )


if __name__ == "__main__":
    run()
