import torch
from torch import nn
from torch.nn import functional as F


class CNN(nn.Module):
    def __init__(
        self,
        size,
        dim=48,
        kernels=(3, 5, 7),
        dropout=0.25,
        activation="gelu",
        pool="both",
    ):
        super().__init__()
        self.pool = pool
        self.embed = nn.Sequential(
            nn.Embedding(size, dim, padding_idx=0), nn.Dropout(0.15)
        )
        self.convs = nn.ModuleList(
            nn.Conv1d(dim, 64, k, padding=k // 2) for k in kernels
        )
        width = 64 * len(kernels) * (2 if pool == "both" else 1)
        self.encoder = nn.Sequential(
            nn.Linear(width, 128),
            nn.LayerNorm(128),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, 1))

    def features(self, x):
        mask = x.ne(0).unsqueeze(1)
        h = self.embed(x).transpose(1, 2)
        h = F.relu(torch.cat([layer(h) for layer in self.convs], 1)) * mask
        stats = []
        if self.pool != "mean":
            stats.append(h.amax(-1))
        if self.pool != "max":
            stats.append(h.sum(-1) / mask.sum(-1).clamp_min(1))
        return self.encoder(torch.cat(stats, 1))

    def forward(self, x):
        return self.head(self.features(x)).flatten()


class Projection(nn.Linear):
    def __init__(self, dim, out_dim=None):
        super().__init__(dim, dim if out_dim is None else out_dim)
        self.adapter = None

    def attach(self, rank):
        self.adapter = nn.Sequential(
            nn.Linear(self.in_features, rank, bias=False),
            nn.Linear(rank, self.out_features, bias=False),
        ).to(self.weight.device)
        nn.init.zeros_(self.adapter[1].weight)

    def forward(self, x):
        base = super().forward(x)
        return base if self.adapter is None else base + self.adapter(x)


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.q, self.v = Projection(d), Projection(d)
        self.k, self.out = nn.Linear(d, d), nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(2 * d, d),
        )

    def forward(self, x, mask):
        b, l, d = x.shape
        norm = self.norm(x)
        q, k, v = [
            proj(norm).view(b, l, 4, d // 4).transpose(1, 2)
            for proj in (self.q, self.k, self.v)
        ]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        x = x + self.out(a.transpose(1, 2).reshape(b, l, d))
        return x + self.ff(x)


class Tiny(nn.Module):
    def __init__(self, size, d=96):
        super().__init__()
        self.embed = nn.Embedding(size, d, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, 514, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d) for _ in range(2)])
        self.encoder = nn.Sequential(
            nn.LayerNorm(2 * d), nn.Linear(2 * d, 128), nn.GELU()
        )
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(128, 1))

    def features(self, x):
        mask = x.ne(0)
        h = self.embed(x) + self.pos[:, : x.size(1)]
        for layer in self.blocks:
            h = layer(h, mask)
        mean = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        peak = h.masked_fill(~mask.unsqueeze(-1), -1e4).amax(1)
        return self.encoder(torch.cat((mean, peak), 1))

    def forward(self, x):
        return self.head(self.features(x)).flatten()


def build(n, cfg):
    if cfg.get("model") == "tiny":
        return Tiny(n)
    return CNN(
        n,
        **{
            k: v
            for k, v in cfg.items()
            if k in ["dim", "pool", "kernels", "dropout", "activation"]
        },
    )
