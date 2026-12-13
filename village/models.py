"""Villager network architectures (shared by training, analysis and the arena)."""
import math
import torch, torch.nn as nn, torch.nn.functional as F


class MLP(nn.Module):
    def __init__(s): super().__init__(); s.n = nn.Sequential(nn.Flatten(), nn.Linear(896, 768), nn.ReLU(), nn.Linear(768, 768), nn.ReLU(), nn.Linear(768, 4096))
    def forward(s, x, h): return s.n(x)


VAL = torch.tensor([1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6], dtype=torch.float32)


class Grid(nn.Module):  # Tarrin's idea: one signed number per square
    def __init__(s): super().__init__(); s.n = nn.Sequential(nn.Linear(66, 768), nn.ReLU(), nn.Linear(768, 768), nn.ReLU(), nn.Linear(768, 4096))
    def forward(s, x, h):
        g = (x[:, :12, :] * VAL.view(1, 12, 1)).sum(1)
        return s.n(torch.cat([g, x[:, 12:14, 0]], 1))


class Res(nn.Module):
    def __init__(s, c):
        super().__init__(); s.a = nn.Conv2d(c, c, 3, padding=1); s.b = nn.Conv2d(c, c, 3, padding=1); s.na = nn.BatchNorm2d(c); s.nb = nn.BatchNorm2d(c)
    def forward(s, x): return F.relu(x + s.nb(s.b(F.relu(s.na(s.a(x))))))


class CNN(nn.Module):  # Maia-style residual tower, policy as [from][to]
    def __init__(s, c=64, n=6):
        super().__init__()
        s.i = nn.Sequential(nn.Conv2d(14, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU())
        s.t = nn.Sequential(*[Res(c) for _ in range(n)]); s.p = nn.Conv2d(c, 64, 1)
    def forward(s, x, h):
        z = s.p(s.t(s.i(x.view(-1, 14, 8, 8))))
        return z.view(-1, 64, 64).transpose(1, 2).reshape(-1, 4096)


class Former(nn.Module):  # Chessformer-style: squares as tokens + attention policy head
    def __init__(s, d=128, L=4, hist=False):
        super().__init__(); s.d, s.hist = d, hist
        s.e = nn.Linear(14, d); s.pos = nn.Parameter(torch.randn(64, d) * .02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, batch_first=True, norm_first=True), L, enable_nested_tensor=False)
        s.q, s.k = nn.Linear(d, d), nn.Linear(d, d)
        if hist: s.me = nn.Embedding(4097, d); s.gru = nn.GRU(d, d, batch_first=True)  # Allie-style move memory
    def forward(s, x, h):
        t = s.e(x.transpose(1, 2)) + s.pos
        if s.hist: _, g = s.gru(s.me(h.flip(1))); t = t + g[-1].unsqueeze(1)
        z = s.enc(t)
        return (s.q(z) @ s.k(z).transpose(1, 2) / math.sqrt(s.d)).reshape(-1, 4096)


class NCA(nn.Module):  # neural cellular automaton: one tiny local rule applied again and again across the board
    def __init__(s, c=48, steps=10):
        super().__init__(); s.steps = steps; s.i = nn.Conv2d(14, c, 1)
        s.u = nn.Sequential(nn.Conv2d(c, 96, 3, padding=1), nn.ReLU(), nn.Conv2d(96, c, 1)); s.n = nn.GroupNorm(1, c); s.p = nn.Conv2d(c, 64, 1)
    def forward(s, x, h):
        z = s.i(x.view(-1, 14, 8, 8))
        for _ in range(s.steps): z = z + 0.5 * s.u(s.n(z))
        return s.p(z).view(-1, 64, 64).transpose(1, 2).reshape(-1, 4096)


class Outcome(CNN):  # "good-day / bad-day": the same tower, told whether this game was won, drawn or lost
    def __init__(s, c=96, n=8):
        super().__init__(c, n); s.emb = nn.Embedding(3, c); s.cond = None
    def forward(s, x, h):
        z = s.i(x.view(-1, 14, 8, 8)) + s.emb(s.cond).view(-1, s.emb.embedding_dim, 1, 1)
        z = s.p(s.t(z)); return z.view(-1, 64, 64).transpose(1, 2).reshape(-1, 4096)


MODELS = {"mlp": MLP, "grid": Grid, "cnn": lambda: CNN(64, 6), "cnn_big": lambda: CNN(128, 10),
          "former": lambda: Former(128, 4), "former_hist": lambda: Former(128, 4, hist=True), "nca": NCA, "goodday": Outcome}
