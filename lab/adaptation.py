"""Matched, in-memory GPU feedback experiments. No checkpoint writes."""

import copy

import torch
from torch.nn import functional as F

from base.model import compact, normalize
from base.predict import load_model

from .common import measure
from .lora import Recipe, Scorer, configure
from .plm import Matrix, restore, tokenizer
from .plm_adapt import LR, STEPS, WEIGHT, projections, support
from .retain import combine, protected_cut


def knn(z, reference, labels, baseline):
    """Same top-three, 0.7 gate and signed vote as the preview."""
    if not len(reference) or len(reference) != len(labels):
        raise ValueError("Missing or unaligned neighbors")
    sim = F.normalize(z) @ F.normalize(reference).T
    indices = sim.argsort(dim=1, descending=True, stable=True)[:, :3]
    scores = sim.gather(1, indices)
    vote = (scores.clamp_min(0) * (2 * labels[indices] - 1)).mean(dim=1)
    return baseline + torch.where(scores[:, 0] > 0.7, 2 * vote, 0.0)


def actions(margins, folded):
    """An international marker can trigger review only, never a direct hit."""
    return [
        "spam"
        if margins[i] > 0
        else "review"
        if j is not None and margins[j] > 0
        else "allow"
        for i, j in enumerate(folded)
    ]


@torch.no_grad()
def cnn_features(model, texts):
    scorer = Scorer(texts, model.alphabet)
    return torch.cat([model.features(x) for x in scorer.batches])[scorer.inverse]


def cnn_support(model, training, alerts, replay, cut):
    # Same mining rule and counts as KoELECTRA, difficulty depends on the encoder.
    texts = [r.text for r in training] + [normalize(t)[0] for _, t in alerts]
    scores = Scorer(texts, model.alphabet)(model)
    selected = list(replay)
    for label in (0, 1):
        ix = [i for i, r in enumerate(training) if r.label == label]
        ix.sort(key=lambda i: abs(scores[i] - cut))
        selected.extend(("smishing" if label else "normal", texts[i]) for i in ix[:32])
    ids = sorted(range(len(alerts)), key=lambda i: -scores[len(training) + i])
    return selected + [alerts[i] for i in ids[:32]]


class Trial:
    def __init__(self, family, seed, part, rows):
        _, replay, self.val, self.cal, _, _, _, train, alerts = part
        self.seed = seed
        self.matrix = None
        if family == "cnn":
            model, self.cut = load_model("v2.1")
            self.model = model.cuda()
            extra = cnn_support(model, train, alerts, replay, self.cut)
        elif family == "teacher":
            model, self.cut = restore(seed, "cuda")
            self.model = projections(model)
            tok = tokenizer()
            extra = support(self.model, tok, train, alerts, replay, self.cut)
        else:
            raise ValueError("Unknown encoder")
        if len(extra) != 128:
            raise ValueError("Support set changed")
        guard = [r.text for r in self.val] + [normalize(t)[0] for _, t in self.cal]
        self.normal = torch.tensor(
            [not r.label for r in self.val] + [True] * len(self.cal), device="cuda"
        )
        views = [normalize(r["body"]) for r in rows]
        texts = [t for t, _ in views]
        self.folded = []
        for text, intl in views:
            self.folded.append(len(texts) if intl else None)
            if intl:
                texts.append(compact(text))
        self.n = len(texts)
        self.guard = slice(self.n, self.n + len(guard))
        texts += guard + [normalize(t)[0] for _, t in extra]
        self.replay = list(range(self.guard.stop, len(texts)))
        self.extra_y = torch.tensor(
            [float(k == "smishing") for k, _ in extra], device="cuda"
        )
        if family == "cnn":
            self.z = cnn_features(self.model, texts)
        else:
            self.matrix = Matrix(texts, tok)
            self.z = self.matrix.score(self.model, features=True).clone()
        with torch.no_grad():
            self.raw = self.model.head(self.z).flatten()
        self.base = actions((self.raw[: self.n] - self.cut).tolist(), self.folded)

    def start(self, method):
        return Update(self, method)


class Update:
    def __init__(self, trial, method):
        self.trial = trial
        self.method = method
        torch.manual_seed(trial.seed + 62)
        if method == "knn":
            return
        if method == "lora" and trial.matrix is not None:
            self.model = copy.deepcopy(trial.model).eval()
            params = configure(self.model, Recipe(8, LR, True, WEIGHT, True))
        elif method == "head":
            self.model = copy.deepcopy(trial.model.head).eval()
            params = list(self.model.parameters())
        else:
            raise ValueError("Invalid update")
        self.optimizer = torch.optim.AdamW(params, lr=LR)

    def step(self, feedback, steps=STEPS):
        trial = self.trial
        ids = list(feedback)
        if not ids or any(
            i < 0 or i >= len(trial.base) or feedback[i] not in (0, 1) for i in ids
        ):
            raise ValueError("Invalid feedback")
        y = torch.tensor([feedback[i] for i in ids], dtype=torch.float32, device="cuda")
        if self.method == "knn":
            scores = knn(trial.z, trial.z[ids], y, trial.raw)
        else:
            ix = ids + trial.replay
            labels = torch.cat((y, trial.extra_y))
            x = trial.matrix.ids[ix] if self.method == "lora" else trial.z[ix]
            for _ in range(steps):
                self.optimizer.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(
                    self.model(x).flatten(), labels, reduction="none"
                )
                (
                    WEIGHT * loss[: len(ids)].mean()
                    + (1 - WEIGHT) * loss[len(ids) :].mean()
                ).backward()
                if not all(
                    p.grad is not None and p.grad.is_cuda
                    for p in self.model.parameters()
                    if p.requires_grad
                ):
                    raise RuntimeError("Missing GPU gradients")
                self.optimizer.step()
            with torch.no_grad():
                scores = (
                    trial.matrix.score(self.model)
                    if self.method == "lora"
                    else self.model(trial.z).flatten()
                )
        if not scores.isfinite().all():
            raise ValueError("Nonfinite scores")
        guard = scores[trial.guard]
        cut = measure(trial.val, trial.cal, guard.tolist())["cut"]
        limit = protected_cut(
            trial.raw[trial.guard], trial.cut, guard, cut, trial.normal
        )
        joined = combine(trial.raw, trial.cut, scores, limit)
        if not torch.equal(
            (joined[trial.guard] > 0)[trial.normal],
            (trial.raw[trial.guard] > trial.cut)[trial.normal],
        ):
            raise ValueError("Protected validation decisions changed")
        return {
            "alone": actions((scores[: trial.n] - cut).tolist(), trial.folded),
            "combined": actions(joined[: trial.n].tolist(), trial.folded),
        }
