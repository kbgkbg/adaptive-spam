"""External negative diagnostics. Read data as text only, emit aggregate counts only."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from random import Random
import re
from urllib.request import urlopen

import torch

from .augment import augment
from .data import SEED, Sample, clusters, split
from .fetch import ROOT
from .model import normalize, compact
from .predict import classify, load_model

DIR = ROOT / 'data' / 'diagnostics'
FILES = {
    'kor.csv': (
        'https://huggingface.co/datasets/jmjmjm3/kor-smishing-message/resolve/'
        '895a168a3b57fef86dae0fd3140e76873afd1946/smishing.csv',
        'e33c76044be3b9a0b177b5d0d2d3886e1d376057dc676da2cc457b0d7aa77a5f'),
    'card.rb': (
        'https://raw.githubusercontent.com/kakao/credit-card-sms-parser/'
        'b510a7eebcfaafbeddb78644962b116014628f67/test/test_credit_card_sms_parser.rb',
        '53ad24585196d330aa36f8f3b0c66aa7ca639647a54a79dc38a521d37692811a'),
}

AD = re.compile(r'광고|수신거부|무료거부|마케팅|프로모션|할인|쿠폰|특가|이벤트|경품|당첨|혜택|홍보|신규가입|대출')
AUTH = re.compile(r'인증번호|인증코드|본인확인번호|일회용비밀번호|인증숫자|verification|passcode|'
                  r'onetime|otp|securitycode|yourcode|logincode|인증을|인증문자|인증#|#인증|코드')
MONEY = re.compile(r'#원|원승인|krw|usd|#달러')
CLASSES = ('auth', 'payment', 'bank', 'delivery', 'booking')


def read(name, fetch):
    path = DIR / name
    url, digest = FILES[name]
    if fetch and not path.exists():
        DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        with urlopen(url, timeout=60) as response:
            raw = response.read(20_000_000)
        if sha256(raw).hexdigest() != digest:
            raise ValueError('Unexpected download')
        with path.open('xb', opener=lambda p, flags: os.open(p, flags, 0o600)) as out:
            out.write(raw)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError('Unexpected diagnostic file')
    return raw.decode('utf-8-sig')


def category(raw):
    # Heuristics for sampling only. Never used in the prediction path.
    text = compact(normalize(raw)[0])
    if AD.search(text):
        return None
    if AUTH.search(text) and re.search(r'(?<!\d)\d{4,8}(?!\d)', raw):
        return 'auth'
    if MONEY.search(text):
        if re.search(r'입금|출금|이체', text):
            return 'bank'
        if re.search(r'승인|결제|일시불|할부', text):
            return 'payment'
    if re.search(r'배송|배달|택배', text) and re.search(
            r'완료|예정|출발|도착|집화|발송|수령|전달|운송장|송장번호|보관', text):
        return 'delivery'
    if re.search(r'예약|예매', text) and re.search(
            r'확인|완료|안내|확정|취소|방문|내원|일시|예정|#시|#월', text):
        return 'booking'
    return None


def template(raw):
    return compact(normalize(raw)[0])


def select(rows):
    blocked = {template(body) for body, label in rows if label != '정상'}
    selected = {}
    counts = Counter()
    for body, label in rows:
        if label != '정상':
            continue
        counts['source_normal'] += 1
        kind = category(body)
        if not kind:
            continue
        counts['candidate'] += 1
        key = template(body)
        if key in blocked:
            counts['conflict'] += 1
        elif key in selected:
            counts['repeated'] += 1
        else:
            selected[key] = (kind, body)
    return list(selected.values()), counts


def grouped_partition(candidates, previous):
    # Build connected components jointly so no detected cluster overlaps old sources.
    external = [Sample('external', normalize(body)[0], 0) for _, body in candidates]
    ids = clusters(previous + external)
    occupied = set(ids[:len(previous)])
    known = {compact(row.text) for row in previous}
    groups = defaultdict(list)
    for group, pair in zip(ids[len(previous):], candidates):
        if group not in occupied and template(pair[1]) not in known:
            groups[group].append(pair)
    strata = defaultdict(list)
    for group in groups.values():
        kind, body = group[0]
        strata[kind, normalize(body)[1]].append(group)
    development, heldout = [], []
    rng = Random(SEED)
    for bucket in strata.values():
        rng.shuffle(bucket)
        n = len(bucket) // 3
        heldout.extend(bucket[:n])
        development.extend(bucket[n:])
    return development, heldout


def flatten(groups):
    return [pair for group in groups for pair in group]


def partition(candidates, previous):
    development, heldout = grouped_partition(candidates, previous)
    return flatten(development), Counter(kind for kind, _ in flatten(heldout))


@torch.inference_mode()
def evaluate(samples, models):
    groups = defaultdict(list)
    for kind, body in samples:
        groups['all'].append(body)
        groups[kind].append(body)
        if kind == 'auth' and normalize(body)[1]:
            groups['international_auth'].append(body)
    report = {}
    for group, bodies in sorted(groups.items()):
        output = report[group] = {'n': len(bodies)}
        for name, (model, cut) in models.items():
            actions = Counter(classify(model, cut, body)['action'] for body in bodies)
            output[name] = dict(spam=actions['spam'], review=actions['review'],
                                allow=actions['allow'], spam_rate=round(actions['spam']/len(bodies), 5))
    return report


WEB = re.compile(r'\[\s*web\s*발신\s*\]', re.I)


def web_diagnostic(dev, train, models):
    """Counterfactual views on the development set only; never used for inference."""
    tagged = [body for _, body in dev if WEB.search(body)]
    result = {'tagged_development': len(tagged)}
    for label, group in [(0, 'normal'), (1, 'positive')]:
        rows = [r for r in train if r.label == label]
        result[group] = dict(train=len(rows), tagged=sum(bool(WEB.search(r.text)) for r in rows))
    for version, (model, cut) in models.items():
        transitions = Counter()
        for body in tagged:
            before = classify(model, cut, body)['action']
            after = classify(model, cut, WEB.sub(' ', body))['action']
            transitions[before + '_to_' + after] += 1
        result[version] = dict(transitions)
    return result


def confirmed(path):
    # Explicit normal labels only; never assume a file of unknown messages is benign.
    rows = json.loads(path.read_text(encoding='utf-8-sig'))['messages']
    if not rows or not all(isinstance(r, dict) and r.get('confirmed') is True
                           and r.get('label') == 'normal' and r.get('category') in CLASSES
                           and isinstance(r.get('body'), str) and template(r['body']) for r in rows):
        raise ValueError('Expected confirmed normal samples with category and body')
    return [(r['category'], r['body']) for r in rows]


def sources(fetch=False):
    reader = csv.reader(io.StringIO(read('kor.csv', fetch), newline=''))
    if next(reader)[:2] != ['content', 'label']:
        raise ValueError('Unexpected schema')
    candidates, counts = select([(row[0], row[1]) for row in reader])
    parts, _ = split()
    previous = sum(parts.values(), []) + augment(parts['train'])
    # Extract test literals as plain strings. Do not execute or import the Ruby file.
    cards = re.findall(r'<<-eos\n(.*?)\n\s*eos', read('card.rb', fetch), re.S)
    fixtures = {template(body): ('payment', body) for body in cards}
    previous += [Sample('fixture', normalize(body)[0], 0) for _, body in fixtures.values()]
    return candidates, counts, parts, previous, fixtures


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--fetch', action='store_true')
    group.add_argument('--confirmed', type=Path)
    cli.add_argument('--include-v21', action='store_true', help='Compare V2.1 on confirmed samples')
    args = cli.parse_args()
    if args.include_v21 and not args.confirmed:
        cli.error('--include-v21 requires --confirmed to avoid evaluating on training rows')
    torch.set_num_threads(1)
    models = {version: load_model(version) for version in ('v1', 'v2')}
    if args.confirmed:
        if args.include_v21:
            models["v2.1"] = load_model("v2.1")
        print(json.dumps(evaluate(confirmed(args.confirmed), models), indent=2))
        return
    candidates, counts, parts, previous, fixtures = sources(args.fetch)
    dev, reserved = partition(candidates, previous)
    counts['excluded_overlap'] = len(candidates) - len(dev) - sum(reserved.values())
    result = dict(sampling=counts, reserved_unscored=reserved,
                  external_development=evaluate(dev, models),
                  web_diagnostic=web_diagnostic(dev, parts['train'], models),
                  card_parser_fixtures=evaluate(list(fixtures.values()), models))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
