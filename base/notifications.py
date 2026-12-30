"""V2.1 split. Preserve original held-out groups before subdividing development data."""
from collections import Counter, defaultdict
from random import Random

from .data import SEED, Sample
from .model import normalize
from .normal import flatten, grouped_partition, sources, template


def subdivide(groups):
    strata = defaultdict(list)
    for group in groups:
        kind, body = group[0]
        strata[kind, normalize(body)[1]].append(group)
    rng = Random(SEED + 1)
    training, calibration = [], []
    for bucket in strata.values():
        rng.shuffle(bucket)
        n = round(len(bucket) / 3)
        calibration.extend(bucket[:n])
        training.extend(bucket[n:])
    return flatten(training), flatten(calibration)


def prepare():
    candidates, _, parts, previous, fixtures = sources()
    development, heldout = grouped_partition(candidates, previous)
    train, calibration = subdivide(development)
    test = flatten(heldout)
    if len(train) + len(calibration) != 240 or len(test) != 118:
        raise ValueError('Historical external split changed')
    keys = [template(body) for _, body in train + calibration + test]
    if len(keys) != len(set(keys)):
        raise ValueError('Repeated normalized template')
    return parts, train, calibration, test, list(fixtures.values())


def replay(samples):
    # Fixed exposure weights for the underrepresented classes, training data only.
    repeat = dict(auth=6, delivery=2, payment=8, booking=6, bank=8)
    result = []
    for kind, body in samples:
        result.extend([Sample('notification', normalize(body)[0], 0)] * repeat[kind])
    return result


if __name__ == '__main__':
    _, train, calibration, test, _ = prepare()
    for group in (train, calibration, test):
        print(len(group), Counter(k for k, _ in group))
    print('additional training rows', len(replay(train)))
