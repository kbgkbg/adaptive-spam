"""Train on public corpora, select on validation, evaluate test only at the end."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from time import perf_counter
from random import Random

import torch
from torch import nn
from sklearn.metrics import average_precision_score

from .augment import augment
from .cnn import CharacterCNN, vocabulary
from .data import SEED, split
from .fetch import ROOT
from .model import BaseModel, compact, encode, pack

OUTPUT = ROOT / 'artifacts'
BATCH = 256
EPOCHS = 8


def threshold(rows, scores):
    negatives = sorted((s for row, s in zip(rows, scores) if not row.label), reverse=True)
    otp = [s for row, s in zip(rows, scores) if row.source == 'otp.csv' and not row.label]
    # Strict >. At most 0.5% false positives and no valid OTP errors on validation.
    return max(negatives[len(negatives) // 200], *otp, 0.0)


def metrics(rows, scores, cut):
    y = [r.label for r in rows]
    tp = sum(label and s > cut for label, s in zip(y, scores))
    fp = sum(not label and s > cut for label, s in zip(y, scores))
    pos = sum(y)
    neg = len(y) - pos
    return dict(normal=neg, positive=pos, tp=tp, fp=fp,
                precision=round(tp / (tp+fp), 5) if tp+fp else None,
                recall=round(tp / pos, 5) if pos else None,
                fpr=round(fp / neg, 5) if neg else None,
                f1=round(2*tp / (pos+tp+fp), 5) if pos else None,
                ap=round(float(average_precision_score(y, scores)), 5) if pos and neg else None)


def gpu_batch(model, samples):
    collate = model.pack if isinstance(model, CharacterCNN) else pack
    return tuple(t.to('cuda') for t in collate(samples))


@torch.inference_mode()
def predict(model, inputs):
    model.eval()
    batches = (inputs[i:i+BATCH] for i in range(0, len(inputs), BATCH))
    return torch.cat([model(*gpu_batch(model, batch)) for batch in batches]).tolist()


def fit(train, val, version='v1'):
    if version == 'v2':
        model = CharacterCNN(vocabulary(train)).to('cuda')
        optimizers = [torch.optim.AdamW(model.parameters(), lr=0.002)]
        tokenize = model.encode
    else:
        model = BaseModel().to('cuda')
        model.embedding.sparse = False
        optimizers = [
            torch.optim.Adagrad(model.embedding.parameters(), lr=0.18),
            torch.optim.AdamW([*model.encoder.parameters(), *model.head.parameters()], lr=0.003),
        ]
        tokenize = encode
    rng = Random(SEED)
    inputs = [(tokenize(r.text), tokenize(compact(r.text))) for r in train]
    validation = [tokenize(r.text) for r in val]
    labels = torch.tensor([r.label for r in train], dtype=torch.float, device='cuda')
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=((len(train)-labels.sum())/labels.sum()).sqrt())
    indices = list(range(len(train)))
    best = None
    for epoch in range(1, EPOCHS+1):
        model.train()
        rng.shuffle(indices)
        for i in range(0, len(indices), BATCH):
            ids = indices[i:i+BATCH]
            batch = [inputs[j][int(rng.random() < 0.3)] for j in ids]
            for optimizer in optimizers:
                optimizer.zero_grad()
            loss = loss_fn(model(*gpu_batch(model, batch)), labels[ids])
            loss.backward()
            if epoch == 1 and i == 0:
                if not loss.is_cuda or not all(p.grad is not None and p.grad.is_cuda for p in model.parameters()):
                    raise RuntimeError('GPU backward pass required')
                print('Forward, loss and gradients on', loss.device, flush=True)
            for optimizer in optimizers:
                optimizer.step()
        scores = predict(model, validation)
        cut = threshold(val, scores)
        report = metrics(val, scores, cut)
        print('validation', epoch, report, flush=True)
        rank = (report['recall'], report['ap'], -report['fp'])
        if best is None or rank > best[0]:
            best = rank, deepcopy(model.state_dict()), epoch, cut, report
    _, state, epoch, cut, report = best
    model.load_state_dict(state)
    return model, epoch, cut, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', choices=('v1', 'v2'), default='v1')
    version = parser.parse_args().version
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required. Check GPU device access and PyTorch build.')
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    parts, cleaning = split()
    print('Prepared', {k: len(v) for k, v in parts.items()}, flush=True)
    extra = augment(parts['train'])
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    model, epoch, cut, val = fit(parts['train'] + extra, parts['validation'], version)
    torch.cuda.synchronize()
    runtime = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                   cuda=torch.version.cuda, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   fit_seconds=round(perf_counter()-start, 2))
    test = parts['test']
    tokenize = model.encode if version == 'v2' else encode
    scores = predict(model, [tokenize(r.text) for r in test])
    by_source = {}
    for source in sorted(set(r.source for r in test)):
        rows, values = zip(*[(r, s) for r, s in zip(test, scores) if r.source == source])
        by_source[source] = metrics(rows, values, cut)
    counts = {k: dict(Counter(f'{r.source}:{r.label}' for r in rows)) for k, rows in parts.items()}
    report = dict(runtime=runtime, train_augmentation=len(extra), seed=SEED, epochs=EPOCHS, selected=epoch, threshold_logit=cut,
                  parameters=sum(p.numel() for p in model.parameters()), cleaning=cleaning,
                  sizes={k: len(v) for k, v in parts.items()}, counts=counts,
                  validation=val, test=metrics(test, scores, cut), test_by_source=by_source)
    OUTPUT.mkdir(exist_ok=True)
    checkpoint = dict(state=model.cpu().state_dict(), threshold=cut, format=1)
    if version == 'v2':
        checkpoint.update(format=2, alphabet=model.alphabet)
        report.update(architecture='CharacterCNN', alphabet_size=len(model.alphabet))
    stem, filename = ('cnn', 'metrics_v2') if version == 'v2' else ('base', 'metrics')
    torch.save(checkpoint, OUTPUT / f'{stem}.pt')
    (OUTPUT / f'{filename}.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Test', report['test'])


if __name__ == '__main__':
    main()
