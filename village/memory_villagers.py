"""Villagers with no training at all, only memory.

  hopfield  Modern Hopfield network: attention over a memory bank of positions; the move is the
            attention-weighted vote of what the player did in the most similar stored positions.
  hdc       Hyperdimensional computing: each position becomes a 4,096-dimension bipolar hypervector
            (random projection + sign); recall by similarity, vote over the nearest memories.
"""
import argparse, json, time
import numpy as np, torch, torch.nn.functional as F

ap = argparse.ArgumentParser(); ap.add_argument("--algo", required=True); ap.add_argument("--memory", type=int, default=200000)
args = ap.parse_args(); torch.manual_seed(0); rng = np.random.default_rng(0)
tr, te = np.load("data/train.npz"), np.load("data/test.npz"); meta = json.load(open("data/test_meta.json"))
mem_idx = rng.choice(len(tr["Y"]), min(args.memory + 3000, len(tr["Y"])), replace=False)
val_idx, mem_idx = mem_idx[:3000], mem_idx[3000:]
K = torch.tensor(tr["X"][mem_idx].reshape(len(mem_idx), -1), dtype=torch.float32); KY = torch.tensor(tr["Y"][mem_idx].astype(np.int64))
pick = np.where(te["P"] >= 5)[0]; pick = np.random.default_rng(0).choice(pick, min(8000, len(pick)), replace=False)
Q = torch.tensor(te["X"][pick].reshape(len(pick), -1), dtype=torch.float32); QY = torch.tensor(te["Y"][pick].astype(np.int64))
mask = torch.full((len(pick), 4096), -1e9)
for r, i in enumerate(pick): mask[r, meta["legal"][i]] = 0
VQ = torch.tensor(tr["X"][val_idx].reshape(len(val_idx), -1), dtype=torch.float32); VY = torch.tensor(tr["Y"][val_idx].astype(np.int64))
if args.algo == "hdc":
    R = torch.randint(0, 2, (K.shape[1], 4096)).float() * 2 - 1
    enc = lambda x: torch.sign(x @ R + 1e-3)
    K, Q, VQ = enc(K), enc(Q), enc(VQ)
    scale = 4096
else:
    scale = 1.0


def predict(q, beta, topk=128, legal=None):
    out = torch.zeros(len(q), 4096)
    for i in range(0, len(q), 256):
        s = (q[i:i + 256] @ K.T) / scale
        v, j = s.topk(topk, 1); a = F.softmax(beta * v, 1)
        out[i:i + 256].scatter_add_(1, KY[j], a)
    if legal is not None: out = out.masked_fill(legal < 0, 0)
    return out


t0 = time.time(); best = (None, -1)
for beta in ([0.25, 0.5, 1, 2, 4] if args.algo == "hopfield" else [5, 10, 20, 40, 80]):
    p = predict(VQ, beta); acc = (p.argmax(1) == VY).float().mean().item()
    if acc > best[1]: best = (beta, acc)
p = predict(Q, best[0], legal=mask); p = p / p.sum(1, keepdim=True).clamp_min(1e-9)
top1 = (p.argmax(1) == QY).float().mean().item(); exp = p[torch.arange(len(QY)), QY].mean().item()
json.dump({"name": args.algo, "top1": top1, "exp": exp, "params": 0, "memory": len(mem_idx), "beta": best[0], "seconds": round(time.time() - t0),
           "test_positions": len(pick)}, open(f"{args.algo}.json", "w"))
print("DONE", args.algo, round(top1, 4), round(exp, 4), "beta", best[0], flush=True)
