"""Sequence model: a small CNN encodes each pair of neighbouring frames, a transformer looks along the sweep.

Why this one: on val most of the CNN's global error is slow bias (a tiny error per step that adds up over
~500 frames), not frame-to-frame noise. The 4-frame CNN only ever sees 3 steps. Here the transformer sees
L - 1 steps at once (31 by default), so it can use the context of the whole stretch of sweep, and the
combined-step loss in train() then scores the drift over 31 steps instead of 3.

Same interface as the CNN in deep.py: net(frames (B, L, h, w), protocol (B, P)) -> (B, L - 1, 6).
"""

from __future__ import annotations


def build_seq_model(L: int = 32, width: int = 32, n_proto: int = 4, d_model: int = 256, layers: int = 4,
                    heads: int = 8, dropout: float = 0.1):
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.b1 = nn.BatchNorm2d(cout)
            self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.b2 = nn.BatchNorm2d(cout)
            self.sk = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
                       if (cin != cout or stride != 1) else nn.Identity())

        def forward(self, x):
            return torch.relu(self.b2(self.c2(torch.relu(self.b1(self.c1(x))))) + self.sk(x))

    class SeqNet(nn.Module):
        def __init__(self):
            super().__init__()
            w = width
            # one pair = (frame i, frame i+1, their difference) -> 3 channels
            self.encoder = nn.Sequential(
                nn.Conv2d(3, w, 5, 2, 2, bias=False), nn.BatchNorm2d(w), nn.ReLU(),
                Block(w, w, 1), Block(w, 2 * w, 2), Block(2 * w, 4 * w, 2), Block(4 * w, 8 * w, 2),
                Block(8 * w, 8 * w, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8 * w, d_model))
            self.proto = nn.Linear(n_proto, d_model)
            self.pos = nn.Parameter(torch.zeros(1, L - 1, d_model))
            nn.init.normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout, batch_first=True, norm_first=True)
            self.temporal = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 6))

        def forward(self, x, proto):
            b, n, h, w_ = x.shape
            a, c = x[:, :-1], x[:, 1:]
            pairs = torch.stack([a, c, c - a], 2).reshape(b * (n - 1), 3, h, w_)
            tok = self.encoder(pairs).view(b, n - 1, -1)
            tok = tok + self.pos[:, : n - 1] + self.proto(proto)[:, None]
            return self.out(self.temporal(tok))

    return SeqNet()
