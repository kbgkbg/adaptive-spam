"""GPU training and validation only. No access to personal messages."""
from collections import Counter
import json
from time import perf_counter

import torch

from .augment import augment
from .data import SEED
from .model import normalize, compact
from .notifications import prepare, replay
from .predict import load_model
from .train import OUTPUT, fit, metrics


@torch.inference_mode()
def score(model, body):
    """Unrounded CPU logit, matching the deployed one- or two-view batch."""
    text, international = normalize(body)
    views = [text, compact(text)] if international else [text]
    return model(*model.pack([model.encode(t) for t in views]))[0].item()


def calibrate(base_cut, examples, logits):
    if not examples or len(examples) != len(logits):
        raise ValueError('Expected aligned, nonempty calibration samples')
    auth = [v for (kind, _), v in zip(examples, logits) if kind == 'auth']
    if not auth:
        raise ValueError('No authentication samples')
    # Strict > comparison. Up to 5% on this small external validation set,
    # zero false positives on auth, and never lower the original threshold.
    bound = sorted(logits, reverse=True)[len(examples)//20]
    return max(base_cut, bound, max(auth))


def validation(model, base_cut, cases, public):
    logits = [score(model, body) for _, body in cases]
    cut = calibrate(base_cut, cases, logits)
    scores = [score(model, r.text) for r in public]
    result = {}
    for key, value in [('original', base_cut), ('calibrated', cut)]:
        result[key] = dict(
            cut=value, public=metrics(public, scores, value),
            notification_fp=sum(v > value for v in logits),
            auth_fp=sum(v > value for (k, _), v in zip(cases, logits) if k == 'auth'))
    return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    parts, train, calibration, _, _ = prepare()
    additions = replay(train)
    rows = parts['train'] + augment(parts['train']) + additions
    print('GPU', torch.cuda.get_device_name(), 'training rows', len(rows), flush=True)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    cnn, epoch, cut, _ = fit(rows, parts['validation'], 'v2')
    torch.cuda.synchronize()
    runtime = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                   cuda=torch.version.cuda, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   fit_seconds=round(perf_counter()-start, 2))
    old, old_cut = load_model('v2')
    cnn = cnn.cpu().eval()
    results = {k: validation(model, t, calibration, parts['validation'])
               for k, model, t in [('v2', old, old_cut), ('v2.1', cnn, cut)]}
    report = dict(runtime=runtime, seed=SEED, selected_epoch=epoch, n_train=len(rows),
                  parameters=sum(p.numel() for p in cnn.parameters()), replay_rows=len(additions),
                  train_counts=Counter(k for k, _ in train), calibration_counts=Counter(k for k, _ in calibration),
                  validation=results)
    print(json.dumps(report, indent=2))
    OUTPUT.mkdir(exist_ok=True)
    torch.save(dict(state=cnn.state_dict(), format=21, alphabet=cnn.alphabet,
                    threshold=results['v2.1']['calibrated']['cut']), OUTPUT / 'cnn_v21.pt')
    (OUTPUT / 'validation_v21.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
