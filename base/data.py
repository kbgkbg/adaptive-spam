"""Only four checksum-verified public resources may enter this pipeline."""
import csv
import io
from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random
from zipfile import ZipFile
from zlib import crc32

from .fetch import RAW, verify
from .model import normalize, compact

SEED = 2718
PARTS = ('train', 'validation', 'test')


def read(name, member=None):
    content = verify(name, (RAW / name).read_bytes())
    if member:
        with ZipFile(io.BytesIO(content)) as archive:
            content = archive.read(member)
    return io.StringIO(content.decode('utf-8-sig'))


@dataclass(frozen=True)
class Sample:
    source: str
    text: str
    label: int


def records(stats):
    for name, member, labels in (
        ('korean.csv', None, {'1': 0, '2': 1}),
        ('phishing.zip', 'KOR_phishing_data_raw.csv', {'0': 0, '1': 1}),
    ):
        for row in csv.DictReader(read(name, member)):
            if row['class'] not in labels:
                stats['undocumented_label'] += 1
                continue
            yield Sample(name, normalize(row['content'])[0], labels[row['class']])
    for line in read('sms.zip', 'SMSSpamCollection'):
        label, text = line.split('\t', 1)
        yield Sample('sms.zip', normalize(text)[0], {'ham': 0, 'spam': 1}[label])
    # Validity includes delivery failures. Keep valid OTP examples and only
    # unambiguously negative templates, never infer spam from delivery status.
    templates = defaultdict(Counter)
    for row in csv.DictReader(read('otp.csv')):
        templates[normalize(row['sms_text'])[0]][row['label']] += 1
    for text, counts in templates.items():
        if counts['valid']:
            stats['otp_ambiguous_negative_removed'] += counts['not valid']
            label = 0
        else:
            label = 1
        stats['otp_repetitions_removed'] += counts['not valid' if label else 'valid'] - 1
        yield Sample('otp.csv', text, label)


def unique(stats):
    seen = {}
    conflicts = set()
    for row in records(stats):
        key = compact(row.text)
        if not key:
            stats['empty'] += 1
        elif key not in seen:
            seen[key] = row
        elif seen[key].label != row.label:
            conflicts.add(key)
            stats['conflicting_rows'] += 1
        else:
            stats['duplicates'] += 1
    for key in conflicts:
        del seen[key]
    stats['conflicting_rows'] += len(conflicts)
    return list(seen.values())


def clusters(rows):
    """Approximate near-duplicate grouping via shared rare anchors and Jaccard."""
    grams = []
    counts = Counter()
    for row in rows:
        t = compact(row.text)
        g = {crc32(t[i:i+4].encode()) for i in range(max(1, len(t)-3))}
        grams.append(g)
        counts.update(g)
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    buckets = defaultdict(list)
    for i, g in enumerate(grams):
        anchors = sorted(g, key=lambda k: (counts[k], k))[:6] + sorted(g)[:4]
        candidates = set()
        for anchor in set(anchors):
            if counts[anchor] <= 400:
                candidates.update(buckets[anchor])
                buckets[anchor].append(i)
        for j in candidates:
            h = grams[j]
            if min(len(g), len(h)) >= 0.75 * max(len(g), len(h)):
                if len(g & h) >= 0.75 * len(g | h):
                    parent[root(i)] = root(j)
    return [root(i) for i in range(len(rows))]


def split():
    stats = Counter()
    rows = unique(stats)
    groups = defaultdict(list)
    for group, row in zip(clusters(rows), rows):
        groups[group].append(row)
    # Stratification units are whole clusters, not individual messages.
    strata = defaultdict(list)
    for group in groups.values():
        strata[group[0].source, group[0].label].append(group)
    rng = Random(SEED)
    parts = {key: [] for key in PARTS}
    for group_list in strata.values():
        rng.shuffle(group_list)
        n = max(1, round(len(group_list) * 0.1))
        for i, group in enumerate(group_list):
            key = 'test' if i < n else 'validation' if i < 2*n else 'train'
            parts[key].extend(group)
    stats['groups'] = len(groups)
    return parts, dict(stats)
