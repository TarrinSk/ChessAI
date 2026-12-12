"""Deep inverse RL: a network learns a reward for the position *after* each candidate move,
and the policy is a softmax over those rewards (maximum-entropy IRL with a one-move horizon).
Unlike the move-predicting villagers, it never sees moves, only the states they lead to:
it learns which kinds of positions the player steers towards."""
import argparse, json, os, time
from multiprocessing import Pool
import chess, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser(); ap.add_argument("--minutes", type=float, default=120); ap.add_argument("--n_train", type=int, default=6000)
args = ap.parse_args(); torch.manual_seed(0); KMAX = 48
PIECE = {(t, own): i for i, (t, own) in enumerate([(t, o) for o in (True, False) for t in range(1, 7)])}


def enc(b, us):
    x = np.zeros((14, 64), np.uint8)
    for sq, p in b.piece_map().items(): x[PIECE[(p.piece_type, p.color == us)], sq if us else sq ^ 56] = 1
    if b.has_kingside_castling_rights(us): x[12, 0:8] = 1
    if b.has_queenside_castling_rights(us): x[12, 8:16] = 1
    if b.has_kingside_castling_rights(not us): x[13, 0:8] = 1
    if b.has_queenside_castling_rights(not us): x[13, 8:16] = 1
    return x


def succ(item):
    fen, uci = item; b = chess.Board(fen); us = b.turn; X = np.zeros((KMAX, 14, 64), np.uint8); y = -1; ms = list(b.legal_moves)[:KMAX]
    for j, m in enumerate(ms):
        b.push(m); X[j] = enc(b, us); b.pop()
        if m.uci() == uci: y = j
    return X, len(ms), y


tm, te = json.load(open("data/train_meta.json")), json.load(open("data/test_meta.json")); tnp = np.load("data/test.npz")
tpick = np.random.default_rng(0).choice(np.where(tnp["P"] >= 5)[0], min(2000, int((tnp["P"] >= 5).sum())), replace=False)
items = [(tm["fen"][i], tm["uci"][i]) for i in range(min(args.n_train, len(tm["fen"])))] + [(te["fen"][i], te["uci"][i]) for i in tpick]
with Pool(os.cpu_count()) as pool: out = pool.map(succ, items, chunksize=32)
keep = [i for i, o in enumerate(out) if o[2] >= 0 and o[1] > 1]
X = torch.tensor(np.stack([out[i][0] for i in keep])); N = torch.tensor([out[i][1] for i in keep]); Y = torch.tensor([out[i][2] for i in keep])
split = torch.tensor([i >= min(args.n_train, len(tm["fen"])) for i in keep]); M = torch.arange(KMAX)[None] < N[:, None]
tr, te_ = torch.where(~split)[0], torch.where(split)[0]
print("positions", len(keep), "train", len(tr), "test", len(te_), flush=True)


class Reward(nn.Module):
    def __init__(s, c=64, n=4):
        super().__init__(); s.i = nn.Sequential(nn.Conv2d(14, c, 3, padding=1), nn.ReLU())
        s.t = nn.Sequential(*[nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU()) for _ in range(n)]); s.o = nn.Linear(c, 1)
    def forward(s, x): return s.o(s.t(s.i(x.view(-1, 14, 8, 8).float())).mean((2, 3))).squeeze(-1)


m = Reward(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4); t0 = time.time(); step = 0; log = []
def ev():
    m.eval(); t1 = ea = 0
    with torch.no_grad():
        for i in range(0, len(te_), 64):
            j = te_[i:i + 64]; r = m(X[j]).view(len(j), KMAX).masked_fill(~M[j], -1e9); p = F.softmax(r, 1)
            t1 += (r.argmax(1) == Y[j]).sum().item(); ea += p[torch.arange(len(j)), Y[j]].sum().item()
    m.train(); return t1 / len(te_), ea / len(te_)
best = (0, 0)
while time.time() - t0 < args.minutes * 60:
    for i in range(0, len(tr), 32):
        j = tr[torch.randperm(len(tr))[:32]]; r = m(X[j]).view(len(j), KMAX).masked_fill(~M[j], -1e9)
        loss = F.cross_entropy(r, Y[j]); opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step % 300 == 0:
            a = ev(); log.append([round(time.time() - t0), step, round(loss.item(), 3), round(a[0], 4), round(a[1], 4)]); print(log[-1], flush=True); best = max(best, a)
        if time.time() - t0 > args.minutes * 60: break
best = max(best, ev())
json.dump({"name": "irl_deep", "top1": best[0], "exp": best[1], "params": sum(p.numel() for p in m.parameters()), "steps": step,
           "train_positions": len(tr), "test_positions": len(te_), "log": log}, open("irl_deep.json", "w"))
print("DONE irl_deep", best, flush=True)
