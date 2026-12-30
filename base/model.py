"""Small trainable character n-gram encoder. No message vocabulary on disk."""
import re
import unicodedata
from zlib import crc32

import torch
from torch import nn

BUCKETS = 32768
ORIGIN = re.compile(r'[\[【(]\s*국\s*제\s*발\s*신\s*[\]】)]')


def normalize(raw):
    text = unicodedata.normalize('NFKC', raw).casefold()
    text = ''.join(c for c in text if unicodedata.category(c) != 'Cf')
    international = bool(ORIGIN.search(text))
    text = ORIGIN.sub(' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' <url> ', text)
    text = re.sub(r'\d+', '#', text)
    return ' '.join(text.split())[:512], international


def compact(text):
    return re.sub(r'[^\w#]+', '', text)


def encode(text):
    text = '^' + text + '$'
    return [crc32(text[i:i+n].encode()) % BUCKETS
            for n in (2, 3, 4) for i in range(len(text)-n+1)]


def pack(samples):
    offsets, indices = [], []
    for sample in samples:
        offsets.append(len(indices))
        indices.extend(sample)
    return torch.tensor(indices, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)


class BaseModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.EmbeddingBag(BUCKETS, 48, mode='mean', sparse=True)
        self.encoder = nn.Sequential(nn.Linear(48, 128), nn.LayerNorm(128), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(128, 1))

    def forward(self, tokens, offsets):
        hidden = self.encoder(self.embedding(tokens, offsets))
        return self.head(hidden).squeeze(-1)
