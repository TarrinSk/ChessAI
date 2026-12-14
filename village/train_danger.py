"""The danger meter: predict, before he moves, whether MrTazz16 is about to blunder.

  danger_full   transformer over the board + clock, rating gap, move number, material, time control
  danger_board  the same transformer, board only (what the position itself warns of)
  danger_clock  logistic regression on the non-board numbers only (is it just time pressure?)
Metrics on the held-out recent games: AUC, and how many real blunders sit in the top 10% of risk.
Then: the riskiest positions become puzzles, each with what the transformer villager thinks he plays."""
import argparse, json, math, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--minutes", type=float, default=60); args = ap.parse_args()
torch.set_num_threads(os.cpu_count()); torch.manual_seed(0)
d = np.load("data/danger.npz"); meta = json.load(open("data/danger_meta.json"))
X = torch.tensor(d["X"], dtype=torch.float32); S = torch.tensor(d["S"]); Y = torch.tensor(d["Y"].astype(np.float32)); T = torch.tensor(d["T"])
tr, te = torch.where(~T)[0], torch.where(T)[0]
pw = torch.tensor((1 - Y[tr].mean()) / Y[tr].mean())


class Danger(nn.Module):
    def __init__(s, d=128, L=4, scalars=True):
        super().__init__(); s.sc = scalars; s.e = nn.Linear(14, d); s.pos = nn.Parameter(torch.randn(64, d) * .02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True, norm_first=True), L, enable_nested_tensor=False)
        s.head = nn.Sequential(nn.Linear(d + (9 if scalars else 0), 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x, sc):
        z = s.enc(s.e(x.transpose(1, 2)) + s.pos).mean(1)
        return s.head(torch.cat([z, sc], 1) if s.sc else z).squeeze(-1)


def auc(p, y):
    o = np.argsort(p); y = y[o]; n1 = y.sum(); n0 = len(y) - n1; r = np.arange(1, len(y) + 1)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)) if n0 and n1 else float("nan")


def report(name, p, extra={}):
    y = Y[te].numpy(); k = max(1, len(p) // 10); top = np.argsort(-p)[:k]
    return {"name": name, "auc": auc(p, y), "base_rate": float(y.mean()), "precision_top10": float(y[top].mean()), "recall_top10": float(y[top].sum() / max(1, y.sum())), **extra}


def train(m, minutes):
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-4); t0 = time.time(); step = 0; log = []
    while time.time() - t0 < minutes * 60:
        for i in range(0, len(tr), 256):
            j = tr[torch.randperm(len(tr))[:256]]
            loss = F.binary_cross_entropy_with_logits(m(X[j], S[j]), Y[j], pos_weight=pw); opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if step % 400 == 0:
                p = predict(m); log.append([round(time.time() - t0), step, auc(p, Y[te].numpy())]); print(log[-1], flush=True)
            if time.time() - t0 > minutes * 60: break
    return log


def predict(m, idx=None):
    idx = te if idx is None else idx; m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 1024): out.append(torch.sigmoid(m(X[idx[i:i + 1024]], S[idx[i:i + 1024]])))
    m.train(); return torch.cat(out).numpy()


res = {}
lr = nn.Linear(9, 1); opt = torch.optim.Adam(lr.parameters(), lr=0.05)
for _ in range(500):
    loss = F.binary_cross_entropy_with_logits(lr(S[tr]).squeeze(-1), Y[tr], pos_weight=pw); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad(): pc = torch.sigmoid(lr(S[te]).squeeze(-1)).numpy()
names = ["clock_fraction", "clock_seconds", "increment", "rating_gap", "move_number", "material", "bullet", "blitz", "rapid"]
res["danger_clock"] = report("danger_clock", pc, {"weights": dict(zip(names, [round(float(v), 3) for v in lr.weight[0]]))})
mb = Danger(scalars=False); lb = train(mb, args.minutes * .4); res["danger_board"] = report("danger_board", predict(mb), {"log": lb})
mf = Danger(scalars=True); lf = train(mf, args.minutes * .6); pf = predict(mf); res["danger_full"] = report("danger_full", pf, {"log": lf})
torch.save(mf.state_dict(), "danger_full.pt")
# how risk relates to the clock and to the phase of the game, for the dashboard
cl = d["S"][te.numpy(), 1] * 300; yt = Y[te].numpy()
res["by_clock"] = [[lo, hi, float(yt[(cl >= lo) & (cl < hi)].mean()) if ((cl >= lo) & (cl < hi)).any() else None, int(((cl >= lo) & (cl < hi)).sum())] for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 60), (60, 120), (120, 600)]]
dec = np.argsort(pf); res["by_risk_decile"] = [float(yt[dec[int(i * len(dec) / 10):int((i + 1) * len(dec) / 10)]].mean()) for i in range(10)]
# puzzles: the riskiest test positions, mostly ones where he really did blunder, plus a few he survived
order = np.argsort(-pf); te_np = te.numpy(); puz = []
for r in order:
    mm = meta[te_np[r]]
    if mm["best"] and (mm["loss"] >= 200 and mm["best_cp"] > -300 and sum(p["blundered"] for p in puz) < 60 or mm["loss"] < 30 and sum(not p["blundered"] for p in puz) < 20):
        puz.append({"fen": mm["fen"], "played": mm["move"], "best": mm["best"], "loss": mm["loss"], "eval": mm["best_cp"], "risk": round(float(pf[r]), 3),
                    "blundered": mm["loss"] >= 200, "clock": mm["clock"], "tc": mm["tc"], "url": mm["url"]})
    if len(puz) >= 80: break
# what the transformer villager thinks he plays there
if os.path.exists("weights/former_330min.pt"):
    import chess
    from models import Former
    from prep import enc, idx as midx
    fm = Former(128, 4); fm.load_state_dict(torch.load("weights/former_330min.pt", map_location="cpu")); fm.eval()
    for p in puz:
        b = chess.Board(p["fen"]); ms = list(b.legal_moves)
        with torch.no_grad(): lo = fm(torch.tensor(enc(b), dtype=torch.float32)[None], None)[0]
        pr = F.softmax(torch.stack([lo[midx(m, b.turn)] for m in ms]), 0)
        top = pr.topk(min(3, len(ms)))
        p["tazz"] = [[b.san(ms[i]), round(float(v), 3)] for v, i in zip(top.values, top.indices)]
        p["tazz_on_played"] = round(float(pr[[b.san(m) for m in ms].index(p["played"])]), 3) if p["played"] in [b.san(m) for m in ms] else None
os.makedirs("puzzles", exist_ok=True); json.dump(puz, open("puzzles/danger_puzzles.json", "w"))
for k in ("danger_clock", "danger_board", "danger_full"): res[k]["top1"] = res[k]["auc"]  # leaderboard-compatible field
json.dump(res, open("results/danger.json", "w"), indent=1)
print({k: {kk: vv for kk, vv in v.items() if kk not in ("log", "weights")} for k, v in res.items() if isinstance(v, dict)}, flush=True)
