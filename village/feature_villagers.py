"""Villagers that choose among candidate moves using features (see features.py).

  irl         Maximum-entropy inverse RL: learns a reward over the position *after* each move
              (material, mobility, hanging pieces, king danger...) = the player's values. No engine.
  irl_engine  The same reward plus the engine's opinion of each move.
  kan_add     Kolmogorov-Arnold network, additive: one learnable curve per feature (readable).
  kan_deep    Two-layer KAN (features -> 8 -> 1).
  pso         Particle swarm over a policy with non-differentiable knobs (window, slip rate).
  ga          Genetic algorithm over the same policy.
  es          Evolution strategies (OpenAI-ES style) over the same policy.
"""
import argparse, json, math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser(); ap.add_argument("--algo", required=True); ap.add_argument("--iters", type=int, default=300)
args = ap.parse_args(); torch.manual_seed(0); rng = np.random.default_rng(0)
d = np.load("data/features.npz"); meta = json.load(open("data/features_meta.json")); names = meta["names"]
X, Mk, Y, S = d["F"], d["M"], d["Y"], d["S"]
tr, te = S == 0, S == 1
mu = (X[tr][Mk[tr]]).mean(0); sd = (X[tr][Mk[tr]]).std(0) + 1e-6
Z = (X - mu) / sd; Z[~Mk] = 0
gap = X[..., 0]
cols = list(range(len(names)))
if args.algo == "irl": cols = [names.index("check")] + list(range(meta["state_from"], len(names)))
Zt = torch.tensor(Z[..., cols]); Mt = torch.tensor(Mk); Yt = torch.tensor(Y)


def metrics(logits, idx):
    lo = logits.masked_fill(~Mt[idx], -1e9); p = F.softmax(lo, 1); y = Yt[idx]
    return (lo.argmax(1) == y).float().mean().item(), p[torch.arange(len(y)), y].mean().item()


res = {"name": args.algo, "params": None, "train_positions": int(tr.sum()), "test_positions": int(te.sum())}
t0 = time.time()
if args.algo in ("irl", "irl_engine", "kan_add", "kan_deep"):
    nf = len(cols)
    if args.algo.startswith("irl"):
        model = nn.Linear(nf, 1, bias=False)
    else:
        class KAN(nn.Module):  # radial-basis KAN layer: every edge is its own learnable 1-D function
            def __init__(s, i, o, G=10):
                super().__init__(); s.c = nn.Parameter(torch.linspace(-2.5, 2.5, G), requires_grad=False); s.h = 5 / G
                s.a = nn.Parameter(torch.randn(i, o, G) * .05); s.lin = nn.Parameter(torch.randn(i, o) * .05)
            def forward(s, x):  # x [..., i] -> [..., o]
                phi = torch.exp(-((x.unsqueeze(-1) - s.c) / s.h) ** 2)  # [..., i, G]
                return torch.einsum("...ig,iog->...o", phi, s.a) + x @ s.lin
            def curve(s, i, xs): return (torch.exp(-((xs.unsqueeze(-1) - s.c) / s.h) ** 2) @ s.a[i, 0] + xs * s.lin[i, 0]).tolist()
        model = KAN(nf, 1) if args.algo == "kan_add" else nn.Sequential(KAN(nf, 8), nn.SiLU(), KAN(8, 1))
    opt = torch.optim.Adam(model.parameters(), lr=0.02 if args.algo.startswith("irl") else 0.01)
    trI, teI = torch.tensor(np.where(tr)[0]), torch.tensor(np.where(te)[0])
    for it in range(args.iters * 3):
        lo = model(Zt[trI]).squeeze(-1).masked_fill(~Mt[trI], -1e9)
        loss = F.cross_entropy(lo, Yt[trI]) + (1e-4 * sum((p ** 2).sum() for p in model.parameters()))
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        res["top1"], res["exp"] = metrics(model(Zt[teI]).squeeze(-1), teI)
        res["params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        res["policy"] = {"kind": "linear" if args.algo.startswith("irl") else args.algo, "cols": cols, "mu": mu[cols].tolist(), "sd": sd[cols].tolist(),
                         "state": {k: v.tolist() for k, v in model.state_dict().items()}}
        if args.algo.startswith("irl"):  # reward weight per standard deviation of each feature = the player's values
            w = model.weight[0].tolist(); res["values"] = sorted(([names[c], round(v, 3)] for c, v in zip(cols, w)), key=lambda t: -abs(t[1]))
        if args.algo == "kan_add":
            xs = torch.linspace(-2.5, 2.5, 41); res["curves"] = {names[c]: {"x": (xs.numpy() * sd[c] + mu[c]).round(3).tolist(), "y": [round(v, 4) for v in model.curve(i, xs)]} for i, c in enumerate(cols)}
else:  # population methods over a policy with a hard window and a slip mixture (not differentiable)
    nf = len(cols); D = nf + 2; idx_tr = np.where(tr)[0][:4000]; idx_te = np.where(te)[0]
    def policy(th, idx):
        z = Z[idx][..., cols] @ th[:nf]; c = math.exp(th[nf]); eps = 1 / (1 + math.exp(-th[nf + 1]))
        m = Mk[idx]; inside = m & (gap[idx] <= c); outside = m & ~inside
        def sm(mask):
            zz = np.where(mask, z, -1e9); zz = zz - zz.max(1, keepdims=True); e = np.exp(zz) * mask; s = e.sum(1, keepdims=True)
            return np.where(s > 0, e / np.maximum(s, 1e-12), 0), s[:, 0] > 0
        pin, hin = sm(inside); pout, hout = sm(outside)
        a = np.where(hout, eps, 0.0)[:, None]; a = np.where(hin[:, None], a, 1.0)
        return (1 - a) * pin + a * pout
    def fit(th, idx=idx_tr):
        p = policy(th, idx)[np.arange(len(idx)), Y[idx]]; return np.log(p + 1e-9).mean()
    init = lambda n: np.concatenate([rng.normal(0, .3, (n, nf)), rng.normal(math.log(1.5), .3, (n, 1)), rng.normal(-2.5, .5, (n, 1))], 1)
    best, bestf, hist = None, -1e9, []
    if args.algo == "pso":
        P = init(40); V = np.zeros_like(P); pb = P.copy(); pbf = np.array([fit(p) for p in P]); g = pb[pbf.argmax()].copy(); gf = pbf.max()
        for it in range(args.iters):
            r1, r2 = rng.random(P.shape), rng.random(P.shape)
            V = 0.72 * V + 1.49 * r1 * (pb - P) + 1.49 * r2 * (g - P); P = P + V
            f = np.array([fit(p) for p in P]); up = f > pbf; pb[up], pbf[up] = P[up], f[up]
            if pbf.max() > gf: gf = pbf.max(); g = pb[pbf.argmax()].copy()
            hist.append(round(float(gf), 4))
        best = g
    elif args.algo == "ga":
        pop = init(60); f = np.array([fit(p) for p in pop])
        for it in range(args.iters):
            kids = []
            for _ in range(len(pop)):
                a, b = [pop[max(rng.choice(len(pop), 3), key=lambda k: f[k])] for _ in range(2)]  # tournament selection
                w = rng.random(D); child = w * a + (1 - w) * b  # blend crossover
                child += rng.normal(0, .08, D) * (rng.random(D) < .2)  # mutation
                kids.append(child)
            kids = np.array(kids); kf = np.array([fit(k) for k in kids])
            allp, allf = np.concatenate([pop, kids]), np.concatenate([f, kf]); keep = np.argsort(-allf)[:len(pop)]  # elitism
            pop, f = allp[keep], allf[keep]; hist.append(round(float(f[0]), 4))
        best = pop[0]
    elif args.algo == "es":
        th = init(1)[0]; sigma, lr, n = .1, .05, 40
        for it in range(args.iters):
            eps = rng.normal(0, 1, (n, D)); f = np.array([fit(th + sigma * e) for e in eps]); f = (f - f.mean()) / (f.std() + 1e-9)
            th = th + lr / (n * sigma) * eps.T @ f; hist.append(round(float(fit(th)), 4))
        best = th
    p = policy(best, idx_te); res["top1"] = float((p.argmax(1) == Y[idx_te]).mean()); res["exp"] = float(p[np.arange(len(idx_te)), Y[idx_te]].mean())
    res["policy"] = {"kind": "swarm", "cols": cols, "mu": mu[cols].tolist(), "sd": sd[cols].tolist(), "theta": [float(v) for v in best]}
    res["params"] = int(D); res["log"] = hist[::max(1, len(hist) // 50)]
    res["knobs"] = {"window_pawns": round(math.exp(best[nf]), 3), "slip_rate": round(1 / (1 + math.exp(-best[nf + 1])), 4),
                    "weights": {names[c]: round(float(v), 3) for c, v in zip(cols, best[:nf])}}
res["seconds"] = round(time.time() - t0)
json.dump(res, open(f"{args.algo}.json", "w")); print("DONE", args.algo, round(res["top1"], 4), round(res["exp"], 4), flush=True)
