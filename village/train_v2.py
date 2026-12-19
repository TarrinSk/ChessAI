"""Village v2: more data (the crowd, labelled by Stockfish) and a new input (the engine's view).

Danger variants (predict a blunder: loss >= 200 cp, position not already lost):
  danger_board   the player's own moves, board + clock/situation (the old recipe, on the new labels)
  danger_eval    + the engine evaluation as an input
  danger_crowd   + pre-trained on the whole crowd first, then fine-tuned on the player
Move variants (predict his move), warm-started from the long-run transformer so step 0 is the old model exactly:
  move_hint      two extra planes marking the engine's best move (from / to squares)
  move_hint_crowd  same, pre-trained on the crowd with hints, then fine-tuned on the player
All scored on the player's moves from the last TEST_DAYS days.
"""
import argparse, glob, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from models import Former

ap = argparse.ArgumentParser(); ap.add_argument("--variant", required=True); ap.add_argument("--minutes", type=float, default=320)
ap.add_argument("--pre_frac", type=float, default=0.6); ap.add_argument("--init", default="weights/former.pt"); ap.add_argument("--out", default="")
a = ap.parse_args(); OUT = a.out or a.variant; torch.set_num_threads(os.cpu_count()); torch.manual_seed(0); rng = np.random.default_rng(0)
TEST_FROM = time.time() - int(os.environ.get("TEST_DAYS", "28")) * 86400

def load(files):
    parts = [np.load(f) for f in files]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files if k not in ("LGI", "LGM")}
me = load(["data/label_me.npz"]); crowd_files = sorted(f for f in glob.glob("data/label_*.npz") if not f.endswith("_me.npz"))
mine = me["M"]; test = mine & (me["T"] >= TEST_FROM); train_me = mine & (me["T"] < TEST_FROM)
unpack = lambda Xp: torch.from_numpy(np.unpackbits(Xp, axis=1).reshape(-1, 14, 64).astype(np.float32))
def sq_planes(B):  # engine best move -> two 64-square planes in the mover's frame
    z = np.zeros((len(B), 2, 64), np.float32); f, t = B // 64, B % 64; r = np.arange(len(B)); z[r, 0, f] = 1; z[r, 1, t] = 1; return torch.from_numpy(z)
res = {"variant": a.variant, "minutes": a.minutes, "test_positions": int(test.sum()), "train_positions_me": int(train_me.sum())}
t0 = time.time()

if a.variant.startswith("danger"):
    use_eval = a.variant != "danger_board"; ns = 10 if use_eval else 9
    class Danger(nn.Module):
        def __init__(s, d=128, L=4):
            super().__init__(); s.e = nn.Linear(14, d); s.pos = nn.Parameter(torch.randn(64, d) * .02)
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True, norm_first=True), L, enable_nested_tensor=False)
            s.head = nn.Sequential(nn.Linear(d + ns, 64), nn.ReLU(), nn.Linear(64, 1))
        def forward(s, x, sc): return s.head(torch.cat([s.enc(s.e(x.transpose(1, 2)) + s.pos).mean(1), sc], 1)).squeeze(-1)
    def subset(D, m):
        keep = m & (D["E"] > -300)
        return D["X"][keep], torch.tensor(D["S"][keep][:, :ns].astype(np.float32)), torch.tensor((D["L"][keep] >= 200).astype(np.float32))
    Xt, St, Yt = subset(me, test); Xm, Sm, Ym = subset(me, train_me)
    def auc(p, y):
        o = np.argsort(p); y = y[o]; n1 = y.sum(); n0 = len(y) - n1; r = np.arange(1, len(y) + 1)
        return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))
    def evaluate(m):
        m.eval(); ps = []
        with torch.no_grad():
            for i in range(0, len(Yt), 2048): ps.append(torch.sigmoid(m(unpack(Xt[i:i + 2048]), St[i:i + 2048])).numpy())
        m.train(); p = np.concatenate(ps); y = Yt.numpy(); k = max(1, len(p) // 10); top = np.argsort(-p)[:k]
        dec = [float(y[np.argsort(p)[int(len(p) * q / 10):int(len(p) * (q + 1) / 10)]].mean()) for q in range(10)]
        return {"auc": round(auc(p, y), 4), "p10": round(float(y[top].mean()), 4), "base": round(float(y.mean()), 4), "deciles": [round(d, 4) for d in dec]}
    m = Danger(); log = []
    if os.environ.get("DANGER_INIT"): m.load_state_dict(torch.load(os.environ["DANGER_INIT"], map_location="cpu")); res["warm_start"] = evaluate(m); print("warm start", res["warm_start"], flush=True)
    def train(X, S, Y, minutes, lr):
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4); pw = torch.tensor((1 - Y.mean()) / Y.mean()).clamp(max=12)
        end = time.time() + minutes * 60; step = 0; r0 = evaluate(m)["auc"]; best = (r0, {k: v.clone() for k, v in m.state_dict().items()})
        while time.time() < end:
            for j in torch.randperm(len(Y)).split(512):
                if len(j) < 64: continue
                loss = F.binary_cross_entropy_with_logits(m(unpack(X[j.numpy()]), S[j]), Y[j], pos_weight=pw)
                opt.zero_grad(); loss.backward(); opt.step(); step += 1
                frac = 1 - (end - time.time()) / (minutes * 60)
                for g in opt.param_groups: g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * min(1, frac)))
                if step % 1000 == 0:
                    r = evaluate(m); log.append([round(time.time() - t0), step, r["auc"]]); print(a.variant, log[-1], flush=True)
                    if r["auc"] > best[0]: best = (r["auc"], {k: v.clone() for k, v in m.state_dict().items()})
                if time.time() > end: break
        if best[1] is not None and evaluate(m)["auc"] < best[0]: m.load_state_dict(best[1])
    if a.variant == "danger_crowd":
        C = load(crowd_files); notme = ~me["M"]
        Xc = np.concatenate([C["X"][C["E"] > -300], me["X"][notme & (me["E"] > -300)]]); Sc = torch.tensor(np.concatenate([C["S"][C["E"] > -300], me["S"][notme & (me["E"] > -300)]])[:, :ns].astype(np.float32))
        Yc = torch.tensor(np.concatenate([C["L"][C["E"] > -300], me["L"][notme & (me["E"] > -300)]]) >= 200).float(); del C
        res["train_positions_crowd"] = int(len(Yc)); print("crowd", len(Yc), flush=True)
        train(Xc, Sc, Yc, a.minutes * a.pre_frac, 1e-3); res["after_pretrain"] = evaluate(m); print("pretrained", res["after_pretrain"], flush=True)
        del Xc, Sc, Yc
        train(Xm, Sm, Ym, a.minutes * (1 - a.pre_frac), 3e-4)
    else:
        train(Xm, Sm, Ym, a.minutes, 1e-3)
    res.update(evaluate(m)); res["log"] = log; torch.save(m.state_dict(), f"{OUT}.pt")

else:  # move models with the engine hint
    m = Former(128, 4); sd = torch.load(a.init, map_location="cpu"); w = sd["e.weight"]
    m.e = nn.Linear(16, 128)
    if w.shape[1] == 14: sd["e.weight"] = torch.cat([w, torch.zeros(w.shape[0], 2)], 1)  # 14-plane model: add the two hint planes
    m.load_state_dict(sd)
    def feats(X, B): return torch.cat([unpack(X), sq_planes(B)], 1)
    raw = np.load("data/label_me.npz"); lgm = np.zeros((len(me["Y"]), 512), np.uint8); lgm[raw["LGI"]] = raw["LGM"]
    test = test & (lgm.sum(1) > 0); res["test_positions"] = int(test.sum())
    tx, tb, ty = me["X"][test], me["B"][test], torch.tensor(me["Y"][test].astype(np.int64))
    tmask = torch.from_numpy(np.unpackbits(lgm[test], axis=1).astype(bool))
    def evaluate(m):
        m.eval(); hit = 0; hit_sf = 0
        with torch.no_grad():
            for i in range(0, len(ty), 2048):
                x = feats(tx[i:i + 2048], tb[i:i + 2048]); lo = m(x, None)
                lo = lo.masked_fill(~tmask[i:i + 2048], -1e9)
                hit += (lo.argmax(1) == ty[i:i + 2048]).sum().item()
        m.train(); return round(hit / len(ty), 4)
    res["warm_start"] = evaluate(m); res["engine_top1"] = round(float((me["B"][test] == me["Y"][test]).mean()), 4); print("warm start", res["warm_start"], "engine", res["engine_top1"], flush=True)
    log = []
    def train(X, B, Y, minutes, lr):
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4); end = time.time() + minutes * 60; step = 0; best = (evaluate(m), {k: v.clone() for k, v in m.state_dict().items()})
        Yt_ = torch.tensor(Y.astype(np.int64))
        while time.time() < end:
            for j in torch.randperm(len(Y)).split(512):
                jn = j.numpy(); loss = F.cross_entropy(m(feats(X[jn], B[jn]), None), Yt_[j])
                opt.zero_grad(); loss.backward(); opt.step(); step += 1
                frac = 1 - (end - time.time()) / (minutes * 60)
                for g in opt.param_groups: g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * min(1, frac)))
                if step % 1000 == 0:
                    r = evaluate(m); log.append([round(time.time() - t0), step, round(loss.item(), 3), r]); print(a.variant, log[-1], flush=True)
                    if r > best[0]: best = (r, {k: v.clone() for k, v in m.state_dict().items()})
                if time.time() > end: break
        if best[1] is not None and evaluate(m) < best[0]: m.load_state_dict(best[1])
    if a.variant == "move_hint_crowd":
        C = load(crowd_files); notme = ~me["M"]
        Xc = np.concatenate([C["X"], me["X"][notme]]); Bc = np.concatenate([C["B"], me["B"][notme]]); Yc = np.concatenate([C["Y"], me["Y"][notme]]); del C
        res["train_positions_crowd"] = int(len(Yc)); train(Xc, Bc, Yc, a.minutes * a.pre_frac, 5e-4); res["after_pretrain"] = evaluate(m); del Xc, Bc, Yc
        train(me["X"][train_me], me["B"][train_me], me["Y"][train_me], a.minutes * (1 - a.pre_frac), 2e-4)
    else:
        train(me["X"][train_me], me["B"][train_me], me["Y"][train_me], a.minutes, 3e-4)
    res["top1"] = evaluate(m); res["log"] = log; torch.save(m.state_dict(), f"{OUT}.pt")

res["name"] = OUT; json.dump(res, open(f"{OUT}.json", "w")); print("DONE", {k: v for k, v in res.items() if k != "log"}, flush=True)
