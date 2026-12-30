import json

from base.augment import augment
from base.fetch import ROOT
from base.model import normalize
from base.notifications import prepare, replay
from base.train import metrics, threshold
from base.v21 import calibrate

OUT = ROOT / "artifacts/lab"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (2718, 3141, 5772)


def data():
    parts, extra, cal, _, _ = prepare()
    val = parts["validation"]
    return (
        parts["train"] + augment(parts["train"]) + replay(extra),
        val,
        [(k, normalize(t)[0]) for k, t in cal],
    )


def measure(val, cal, scores):
    controls = scores[len(val) :]
    scores = scores[: len(val)]
    cut = float(calibrate(threshold(val, scores), cal, controls))
    report = metrics(val, scores, cut)
    report.update(
        cut=cut,
        alert_fp=sum(int(v > cut) for v in controls),
        auth_fp=sum(int(v > cut and k == "auth") for (k, _), v in zip(cal, controls)),
    )
    return report


def encode(text, ids):
    return [2, *(ids.get(c, 1) for c in text[:512]), 3]


def dump(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)
