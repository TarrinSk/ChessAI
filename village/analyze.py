"""Deep dive on every network villager + ensembles, for the dashboard.

For each villager: accuracy by game phase and by piece moved, calibration (how often it is right
when it is X% sure), and saliency maps (which squares moved its prediction) on six fixed positions.
Ensembles: average of probabilities, and a majority vote of top picks.
Also exports the best transformer's weights for the browser (models/former.bin + .json)."""
import json, os, sys
import chess, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from models import MODELS

torch.set_num_threads(os.cpu_count())
te = np.load("data/test.npz"); meta = json.load(open("data/test_meta.json"))
pick = np.where(te["P"] >= 5)[0]
X = torch.tensor(te["X"][pick], dtype=torch.float32); Y = torch.tensor(te["Y"][pick].astype(np.int64)); H = torch.tensor(te["H"][pick].astype(np.int64))
R = torch.tensor(te["R"][pick].astype(np.int64) + 1); mask = torch.full((len(pick), 4096), -1e9)
for r, i in enumerate(pick): mask[r, meta["legal"][i]] = 0
VAL = torch.tensor([0, 3, 3, 5, 9, 0], dtype=torch.float32)
mat = (X[:, :12].view(-1, 2, 6, 64).sum(-1) * VAL).sum((1, 2))
phase = np.where(te["P"][pick] < 12, "opening", np.where(mat.numpy() <= 26, "endgame", "middlegame"))
frm = Y // 64; piece = X[torch.arange(len(Y)), :6, frm].argmax(1).numpy(); PN = ["pawn", "knight", "bishop", "rook", "queen", "king"]
arch = {"former_330min": "former", "cnn_big_330min": "cnn_big"}
SAL = [int(i) for i in np.random.default_rng(3).choice(len(pick), 6, replace=False)]


def san(fen, k):
    b = chess.Board(fen); f, t = divmod(int(k), 64)
    if not b.turn: f, t = f ^ 56, t ^ 56
    mv = chess.Move(f, t, chess.QUEEN if b.piece_type_at(f) == 1 and chess.square_rank(t) in (0, 7) else None)
    return b.san(mv) if mv in b.legal_moves else mv.uci()


out, probs = {}, {}
for f in sorted(os.listdir("weights")):
    if not f.endswith(".pt"): continue
    name = f[:-3]; m = MODELS[arch.get(name, name)](); m.load_state_dict(torch.load("weights/" + f, map_location="cpu")); m.eval()
    P = []
    with torch.no_grad():
        for i in range(0, len(X), 1000):
            if hasattr(m, "cond"): m.cond = R[i:i + 1000]
            P.append(F.softmax(m(X[i:i + 1000], H[i:i + 1000]) + mask[i:i + 1000], 1))
    P = torch.cat(P); probs[name] = P; hit = (P.argmax(1) == Y).numpy(); conf = P.max(1).values.numpy()
    d = {"top1": float(hit.mean()), "exp": float(P[torch.arange(len(Y)), Y].mean()),
         "phase": {p: float(hit[phase == p].mean()) for p in ["opening", "middlegame", "endgame"]},
         "piece": {PN[k]: float(hit[piece == k].mean()) for k in range(6) if (piece == k).any()},
         "calibration": [[round(lo, 1), float(hit[(conf >= lo) & (conf < lo + .1)].mean()) if ((conf >= lo) & (conf < lo + .1)).any() else None, int(((conf >= lo) & (conf < lo + .1)).sum())] for lo in np.arange(0, 1, .1)]}
    sal = []
    for r in SAL:  # gradient x input: which squares pushed the played move's probability up or down
        x = X[r:r + 1].clone().requires_grad_(True)
        if hasattr(m, "cond"): m.cond = R[r:r + 1]
        lo = m(x, H[r:r + 1]) + mask[r:r + 1]; torch.log_softmax(lo, 1)[0, Y[r]].backward()
        g = (x.grad * x).detach()[0, :12].sum(0)  # 64 squares (mover's frame)
        fen = meta["fen"][pick[r]]; top = lo[0].topk(3)
        sal.append({"fen": fen, "played": san(fen, Y[r]), "top": [[san(fen, k), round(float(F.softmax(lo[0], 0)[k]), 3)] for k in top.indices], "map": [round(float(v), 4) for v in g]})
    d["saliency"] = sal; out[name] = d; print(name, round(d["top1"], 4), d["phase"], flush=True)

# ensembles over the network villagers
names = list(probs); stack = torch.stack([probs[n] for n in names])
ens = {}
mean = stack.mean(0); ens["mean_all"] = float((mean.argmax(1) == Y).float().mean())
votes = torch.zeros_like(mean); votes.scatter_add_(1, stack.argmax(2).T, torch.ones(len(Y), len(names)))
votes = votes + mean * 1e-3; ens["vote_all"] = float((votes.argmax(1) == Y).float().mean())
best = [n for n in names if out[n]["top1"] >= 0.39]
if best:
    mb = torch.stack([probs[n] for n in best]).mean(0); ens["mean_best"] = float((mb.argmax(1) == Y).float().mean()); ens["best_members"] = best
ens["exp_mean_all"] = float(mean[torch.arange(len(Y)), Y].mean())
ens["agreement"] = {a: {b: float((probs[a].argmax(1) == probs[b].argmax(1)).float().mean()) for b in names} for a in names}
json.dump({"villagers": out, "ensemble": ens, "test_positions": len(pick), "phase_counts": {p: int((phase == p).sum()) for p in ["opening", "middlegame", "endgame"]}},
          open("results/analysis.json", "w"))
print("ensemble", {k: v for k, v in ens.items() if k != "agreement"}, flush=True)

# export the transformer for the browser
if os.path.exists("weights/former_330min.pt"):
    sd = torch.load("weights/former_330min.pt", map_location="cpu"); os.makedirs("models", exist_ok=True); off = 0; man = []
    with open("models/former.bin", "wb") as fh:
        for k, v in sd.items():
            a = v.float().numpy().astype("<f4"); fh.write(a.tobytes()); man.append({"name": k, "shape": list(a.shape), "offset": off}); off += a.size
    json.dump({"arch": "former", "d": 128, "layers": 4, "heads": 4, "tensors": man}, open("models/former.json", "w"))
