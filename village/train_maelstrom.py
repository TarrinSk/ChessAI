"""Train the transformer on the maelstrom (the player plus hundreds of rating neighbours), then fine-tune on the player.

Every position carries a player id, and each player gets a learned style vector added to every square token.
  --stage pre   all players; afterwards, situate the player: style-vector map plus "style twins"
                (whose vector best predicts the player's own recent moves)
  --stage fine  warm-start from pre, train on the player only; also writes weights folded into the plain
                Former layout (style vector merged into the positional table) for the browser port
"""
import argparse, json, math, os, time

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

from models import Former

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["pre", "fine"], required=True)
ap.add_argument("--minutes", type=float, default=300)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--batch", type=int, default=512)
ap.add_argument("--init", default="")
args = ap.parse_args()
torch.set_num_threads(os.cpu_count()); torch.manual_seed(0)

players = json.load(open("data/players.json"))


class FormerP(Former):
    def __init__(s, n_players, d=128, L=4):
        super().__init__(d, L); s.pe = nn.Embedding(n_players, d); nn.init.normal_(s.pe.weight, std=0.02); s.pid = None
    def forward(s, x, h=None):
        t = s.e(x.transpose(1, 2)) + s.pos + s.pe(s.pid).unsqueeze(1)
        z = s.enc(t)
        return (s.q(z) @ s.k(z).transpose(1, 2) / math.sqrt(s.d)).reshape(-1, 4096)


# --- the player's held-out test set (same protocol as train.py)
te = np.load("data/test.npz"); meta = json.load(open("data/test_meta.json"))
rng = np.random.default_rng(0)
pick = np.where(te["P"] >= 5)[0]; pick = rng.choice(pick, min(8000, len(pick)), replace=False)
Xte = torch.tensor(te["X"][pick], dtype=torch.float32); Yte = torch.tensor(te["Y"][pick].astype(np.int64))
mask = torch.full((len(pick), 4096), -1e9)
for r, i in enumerate(pick): mask[r, meta["legal"][i]] = 0


def evaluate(m, pid=0, n=None):
    m.eval(); t1 = ea = 0; N = n or len(Xte)
    with torch.no_grad():
        for i in range(0, N, 1000):
            x = Xte[i:min(i + 1000, N)]; m.pid = torch.full((len(x),), pid)
            lo = m(x) + mask[i:i + len(x)]; y = Yte[i:i + len(x)]
            t1 += (lo.argmax(1) == y).sum().item(); ea += F.softmax(lo, 1)[torch.arange(len(y)), y].sum().item()
    m.train(); return t1 / N, ea / N


# --- training data
if args.stage == "pre":
    c = np.load("data/corpus.npz"); Xp, Y, I = c["Xp"], torch.tensor(c["Y"].astype(np.int64)), torch.tensor(c["I"].astype(np.int64))
    batch_x = lambda j: torch.from_numpy(np.unpackbits(Xp[j.numpy()], axis=1).reshape(-1, 14, 64).astype(np.float32))
else:
    tr = np.load("data/train.npz"); Xme = torch.tensor(tr["X"], dtype=torch.float32)
    Y = torch.tensor(tr["Y"].astype(np.int64)); I = torch.zeros(len(Y), dtype=torch.long)
    batch_x = lambda j: Xme[j]
n, B, budget = len(Y), args.batch, args.minutes * 60
print(args.stage, n, "positions,", len(players), "players", flush=True)

m = FormerP(len(players))
if args.init:
    m.load_state_dict(torch.load(args.init))
start = evaluate(m) if args.init else None
if start: print("warm start", start, flush=True)
opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
OUT = f"maelstrom_{args.stage}"
t0, step, log, best = time.time(), 0, [], (start or (0, 0))
if start: torch.save(m.state_dict(), f"{OUT}.pt")
while time.time() - t0 < budget:
    perm = torch.randperm(n)
    for i in range(0, n - B, B):
        j = perm[i:i + B]; m.pid = I[j]
        loss = F.cross_entropy(m(batch_x(j)), Y[j]); opt.zero_grad(); loss.backward(); opt.step(); step += 1
        for g in opt.param_groups: g["lr"] = args.lr * 0.5 * (1 + math.cos(math.pi * min((time.time() - t0) / budget, 1)))
        if step % 500 == 0:
            a = evaluate(m); log.append([round(time.time() - t0), step, round(loss.item(), 3), round(a[0], 4), round(a[1], 4)])
            print(OUT, log[-1], flush=True)
            if a[0] > best[0]: best = a; torch.save(m.state_dict(), f"{OUT}.pt")
        if time.time() - t0 > budget: break
a = evaluate(m)
if a[0] > best[0]: best = a; torch.save(m.state_dict(), f"{OUT}.pt")
m.load_state_dict(torch.load(f"{OUT}.pt"))
res = {"name": OUT, "stage": args.stage, "params": sum(p.numel() for p in m.parameters()), "steps": step,
       "epochs": round(step * B / n, 2), "minutes": args.minutes, "train_positions": n, "players": len(players),
       "warm_start": start, "top1": best[0], "exp": best[1], "test_positions": len(Xte), "log": log}

if args.stage == "pre":
    # Situate the player: whose style vector predicts the player's own moves best?
    t = time.time(); twins = []
    for p in players:
        a1, e1 = evaluate(m, p["pid"], n=2000); twins.append({"pid": p["pid"], "top1": round(a1, 4), "exp": round(e1, 4)})
    print("twins scored in", round(time.time() - t), "s", flush=True)
    E = m.pe.weight.detach().numpy(); Ec = E - E.mean(0)
    U, S, Vt = np.linalg.svd(Ec, full_matrices=False); xy = Ec @ Vt[:2].T
    nrm = E / np.linalg.norm(E, axis=1, keepdims=True); cos = nrm @ nrm[0]
    for p, tw, (x, y), cs in zip(players, twins, xy, cos):
        p.update({"x": round(float(x), 4), "y": round(float(y), 4), "cos_me": round(float(cs), 4), "predicts_me": tw["top1"], "predicts_me_exp": tw["exp"]})
    res["players"] = players; res["pca_var"] = [round(float(v), 4) for v in (S[:5] ** 2 / (S ** 2).sum())]
else:
    # Fold the player's style vector into the positional table: a plain Former the browser port can run
    f = Former(128, 4); sd = {k: v for k, v in m.state_dict().items() if k != "pe.weight"}
    sd["pos"] = sd["pos"] + m.pe.weight[0].detach()
    f.load_state_dict(sd); torch.save(f.state_dict(), "maelstrom_former.pt")
json.dump(res, open(f"{OUT}.json", "w"))
print("DONE", OUT, best, flush=True)
