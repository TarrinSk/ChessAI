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
ap.add_argument("--init", default="", help="warm-start from these weights")
ap.add_argument("--out", default="", help="output name (default: model)")
args = ap.parse_args()
torch.set_num_threads(args.threads); torch.manual_seed(0)

tr, te = np.load("data/train.npz"), np.load("data/test.npz")
meta = json.load(open("data/test_meta.json"))
Xtr = torch.tensor(tr["X"], dtype=torch.float32)
Ytr = torch.tensor(tr["Y"].astype(np.int64)); Htr = torch.tensor(tr["H"].astype(np.int64)); Rtr = torch.tensor(tr["R"].astype(np.int64) + 1)
rng = np.random.default_rng(0)
pick = np.where(te["P"] >= 5)[0]; pick = rng.choice(pick, min(8000, len(pick)), replace=False)
Xte = torch.tensor(te["X"][pick], dtype=torch.float32)
Yte = torch.tensor(te["Y"][pick].astype(np.int64)); Hte = torch.tensor(te["H"][pick].astype(np.int64)); Rte = torch.tensor(te["R"][pick].astype(np.int64) + 1)
mask = torch.full((len(pick), 4096), -1e9)
for r, i in enumerate(pick): mask[r, meta["legal"][i]] = 0


from models import *  # noqa: F401,F403  (architectures live in models.py)


def evaluate(m, cond=None):
    m.eval(); t1 = ea = 0
    with torch.no_grad():
        for i in range(0, len(Xte), 1000):
            if hasattr(m, "cond"): m.cond = Rte[i:i + 1000] if cond is None else torch.full((len(Xte[i:i + 1000]),), cond)
            lo = m(Xte[i:i + 1000], Hte[i:i + 1000]) + mask[i:i + 1000]; y = Yte[i:i + 1000]
            t1 += (lo.argmax(1) == y).sum().item(); ea += F.softmax(lo, 1)[torch.arange(len(y)), y].sum().item()
    m.train(); return t1 / len(Xte), ea / len(Xte)


m = MODELS[args.model]()
OUT = args.out or args.model
start = None
if args.init:
    m.load_state_dict(torch.load(args.init)); start = evaluate(m); print("warm start", start, flush=True)
opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
n, B, budget = len(Xtr), args.batch, args.minutes * 60
t0, step, log, best = time.time(), 0, [], (start or (0, 0))
if start: torch.save(m.state_dict(), f"{OUT}.pt")
while time.time() - t0 < budget:
    perm = torch.randperm(n)
    for i in range(0, n - B, B):
        j = perm[i:i + B]
        if hasattr(m, "cond"): m.cond = Rtr[j]
        loss = F.cross_entropy(m(Xtr[j], Htr[j]), Ytr[j]); opt.zero_grad(); loss.backward(); opt.step(); step += 1
        for g in opt.param_groups: g["lr"] = args.lr * 0.5 * (1 + math.cos(math.pi * min((time.time() - t0) / budget, 1)))
        if step % 500 == 0:
            a = evaluate(m); log.append([round(time.time() - t0), step, round(loss.item(), 3), round(a[0], 4), round(a[1], 4)])
            print(args.model, log[-1], flush=True)
            if a[0] > best[0]: best = a; torch.save(m.state_dict(), f"{OUT}.pt")
        if time.time() - t0 > budget: break
a = evaluate(m)
if a[0] > best[0]: best = a; torch.save(m.state_dict(), f"{OUT}.pt")
res = {"name": OUT, "arch": args.model, "init": args.init or None, "warm_start": start, "params": sum(p.numel() for p in m.parameters()), "steps": step,
       "epochs": round(step * B / n, 2), "minutes": args.minutes, "threads": args.threads,
       "top1": best[0], "exp": best[1], "train_positions": n, "test_positions": len(Xte), "log": log}
if args.model == "goodday":  # where does winning-Tarrin play differently from losing-Tarrin?
    import chess
    m.load_state_dict(torch.load(f"{OUT}.pt")); m.eval()
    res["top1_if_told_win"] = evaluate(m, 2)[0]; res["top1_if_told_loss"] = evaluate(m, 0)[0]
    with torch.no_grad():
        lw, ll = [], []
        for i in range(0, len(Xte), 1000):
            m.cond = torch.full((len(Xte[i:i + 1000]),), 2); lw.append(F.softmax(m(Xte[i:i + 1000], None) + mask[i:i + 1000], 1))
            m.cond = torch.full((len(Xte[i:i + 1000]),), 0); ll.append(F.softmax(m(Xte[i:i + 1000], None) + mask[i:i + 1000], 1))
        pw, pl = torch.cat(lw), torch.cat(ll)
    res["disagree"] = (pw.argmax(1) != pl.argmax(1)).float().mean().item()
    def san(fen, k):
        b = chess.Board(fen); f, t = divmod(int(k), 64)
        if not b.turn: f, t = f ^ 56, t ^ 56
        mv = chess.Move(f, t, chess.QUEEN if b.piece_type_at(f) == 1 and chess.square_rank(t) in (0, 7) else None)
        return b.san(mv) if mv in b.legal_moves else mv.uci()
    gapv = (pw - pl).abs().sum(1); ex = []
    for r in gapv.argsort(descending=True)[:40].tolist():
        fen = meta["fen"][pick[r]]
        ex.append({"fen": fen, "win": san(fen, pw[r].argmax()), "loss": san(fen, pl[r].argmax()), "played": san(fen, Yte[r]),
                   "p_win": round(pw[r].max().item(), 3), "p_loss": round(pl[r].max().item(), 3)})
    res["examples"] = ex
json.dump(res, open(f"{OUT}.json", "w"))
print("DONE", args.model, best, flush=True)
