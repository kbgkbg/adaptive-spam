"""V2. A character CNN with pooling over real positions only."""
from collections import Counter

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

PAD, UNK, BOS, EOS = range(4)
WIDTHS = (3, 5, 7)
CHANNELS = 64


def vocabulary(train):
    counts = Counter(c for row in train for c in row.text)
    return ''.join(sorted(c for c, count in counts.items() if count >= 2))


class CharacterCNN(nn.Module):
    def __init__(self, alphabet):
        super().__init__()
        self.alphabet = alphabet
        self.ids = {c: i for i, c in enumerate(alphabet, start=4)}
        self.embedding = nn.Embedding(len(alphabet) + 4, 48, padding_idx=PAD)
        self.dropout = nn.Dropout(0.15)
        self.convs = nn.ModuleList(
            nn.Conv1d(48, CHANNELS, width, padding=width // 2) for width in WIDTHS
        )
        self.encoder = nn.Sequential(
            nn.Linear(2 * len(WIDTHS) * CHANNELS, 128), nn.LayerNorm(128), nn.GELU()
        )
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(128, 1))

    def encode(self, text):
        return torch.tensor([BOS, *(self.ids.get(c, UNK) for c in text), EOS], dtype=torch.long)

    @staticmethod
    def pack(samples):
        return (pad_sequence(samples, batch_first=True, padding_value=PAD),)

    def features(self, tokens):
        mask = (tokens != PAD).unsqueeze(1)
        x = self.dropout(self.embedding(tokens)).transpose(1, 2)
        conv = torch.cat([layer(x) for layer in self.convs], dim=1)
        # ReLU makes zero a valid lower bound for masked max pooling.
        active = torch.relu(conv) * mask
        peak = active.amax(dim=2)
        mean = active.sum(dim=2) / mask.sum(dim=2).clamp_min(1)
        return self.encoder(torch.cat([peak, mean], dim=1))

    def forward(self, tokens):
        return self.head(self.features(tokens)).squeeze(-1)
