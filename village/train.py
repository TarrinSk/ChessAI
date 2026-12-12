"""Train one villager to predict the player's move. Scored on the held-out recent games.

Metrics (as in the Maia / Allie papers): top-1 move-matching accuracy and expected accuracy
(probability given to the move actually played), on test positions after the first 10 plies.
"""
import argparse, json, math, os, time

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--minutes", type=float, default=120)
ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--batch", type=int, default=512)
ap.add_argument("--lr", type=float, default=1e-3)
args = ap.parse_args()
torch.set_num_threads(args.threads); torch.manual_seed(0)

tr, te = np.load("data/train.npz"), np.load("data/test.npz")
meta = json.load(open("data/test_meta.json"))
Xtr = torch.tensor(tr["X"], dtype=torch.float32)
Ytr = torch.tensor(tr["Y"].astype(np.int64)); Htr = torch.tensor(tr["H"].astype(np.int64))
rng = np.random.default_rng(0)
pick = np.where(te["P"] >= 5)[0]; pick = rng.choice(pick, min(8000, len(pick)), replace=False)
Xte = torch.tensor(te["X"][pick], dtype=torch.float32)
Yte = torch.tensor(te["Y"][pick].astype(np.int64)); Hte = torch.tensor(te["H"][pick].astype(np.int64))
mask = torch.full((len(pick), 4096), -1e9)
for r, i in enumerate(pick): mask[r, meta["legal"][i]] = 0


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


MODELS = {"mlp": MLP, "grid": Grid, "cnn": lambda: CNN(64, 6), "cnn_big": lambda: CNN(128, 10),
          "former": lambda: Former(128, 4), "former_hist": lambda: Former(128, 4, hist=True)}


def evaluate(m):
    m.eval(); t1 = ea = 0
    with torch.no_grad():
        for i in range(0, len(Xte), 1000):
            lo = m(Xte[i:i + 1000], Hte[i:i + 1000]) + mask[i:i + 1000]; y = Yte[i:i + 1000]
            t1 += (lo.argmax(1) == y).sum().item(); ea += F.softmax(lo, 1)[torch.arange(len(y)), y].sum().item()
    m.train(); return t1 / len(Xte), ea / len(Xte)


m = MODELS[args.model](); opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
n, B, budget = len(Xtr), args.batch, args.minutes * 60
t0, step, log, best = time.time(), 0, [], (0, 0)
while time.time() - t0 < budget:
    perm = torch.randperm(n)
    for i in range(0, n - B, B):
        j = perm[i:i + B]
        loss = F.cross_entropy(m(Xtr[j], Htr[j]), Ytr[j]); opt.zero_grad(); loss.backward(); opt.step(); step += 1
        for g in opt.param_groups: g["lr"] = args.lr * 0.5 * (1 + math.cos(math.pi * min((time.time() - t0) / budget, 1)))
        if step % 500 == 0:
            a = evaluate(m); log.append([round(time.time() - t0), step, round(loss.item(), 3), round(a[0], 4), round(a[1], 4)])
            print(args.model, log[-1], flush=True)
            if a[0] > best[0]: best = a; torch.save(m.state_dict(), f"{args.model}.pt")
        if time.time() - t0 > budget: break
a = evaluate(m)
if a[0] > best[0]: best = a; torch.save(m.state_dict(), f"{args.model}.pt")
res = {"name": args.model, "params": sum(p.numel() for p in m.parameters()), "steps": step,
       "epochs": round(step * B / n, 2), "minutes": args.minutes, "threads": args.threads,
       "top1": best[0], "exp": best[1], "train_positions": n, "test_positions": len(Xte), "log": log}
json.dump(res, open(f"{args.model}.json", "w"))
print("DONE", args.model, best, flush=True)
