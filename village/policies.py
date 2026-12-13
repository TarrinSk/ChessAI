"""Every villager as a player: given a board, a probability for each legal move."""
import json, math, os, sys
import chess, chess.engine, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from models import MODELS
from prep import enc, idx
import features as FT


class Net:
    def __init__(s, name, arch, path, cond=None):
        s.name, s.cond = name, cond; s.m = MODELS[arch](); s.m.load_state_dict(torch.load(path, map_location="cpu")); s.m.eval()
    def probs(s, b, hist):
        us = b.turn; x = torch.tensor(enc(b), dtype=torch.float32)[None]
        h = [idx(mm, us if j % 2 == 0 else not us) for j, mm in enumerate(reversed(hist[-8:]))]
        h = torch.tensor([(h + [4096] * 8)[:8]])
        if hasattr(s.m, "cond"): s.m.cond = torch.tensor([s.cond])
        with torch.no_grad(): lo = s.m(x, h)[0]
        ms = list(b.legal_moves); z = torch.stack([lo[idx(m, us)] for m in ms]); p = F.softmax(z, 0).numpy()
        return ms, p


class KAN(nn.Module):
    def __init__(s, i, o, G=10):
        super().__init__(); s.c = nn.Parameter(torch.linspace(-2.5, 2.5, G), requires_grad=False); s.h = 5 / G
        s.a = nn.Parameter(torch.zeros(i, o, G)); s.lin = nn.Parameter(torch.zeros(i, o))
    def forward(s, x):
        phi = torch.exp(-((x.unsqueeze(-1) - s.c) / s.h) ** 2); return torch.einsum("...ig,iog->...o", phi, s.a) + x @ s.lin


class FeaturePolicy:
    """irl / irl_engine / kan_add / kan_deep / pso / ga / es, rebuilt from their saved policy."""
    def __init__(s, name, res, engine):
        s.name, s.P = name, res["policy"]; s.eng = engine
        s.cols, s.mu, s.sd = s.P["cols"], np.array(s.P["mu"]), np.array(s.P["sd"])
        st = {k: torch.tensor(v) for k, v in s.P.get("state", {}).items()}
        if s.P["kind"] == "linear": s.f = nn.Linear(len(s.cols), 1, bias=False)
        elif s.P["kind"] == "kan_add": s.f = KAN(len(s.cols), 1)
        elif s.P["kind"] == "kan_deep": s.f = nn.Sequential(KAN(len(s.cols), 8), nn.SiLU(), KAN(8, 1))
        else: s.f = None
        if s.f is not None: s.f.load_state_dict(st); s.f.eval()
    def probs(s, b, hist):
        FT.work.eng = s.eng
        out = FT.work((b.fen(), "", hist[-1].uci() if hist else ""))
        ms = list(b.legal_moves)[:FT.KMAX]
        if out is None: return ms, np.ones(len(ms)) / len(ms)
        X = np.array(out[0]); Z = (X[:, s.cols] - s.mu) / s.sd
        if s.f is not None:
            with torch.no_grad(): z = s.f(torch.tensor(Z, dtype=torch.float32)).squeeze(-1).numpy()
            p = np.exp(z - z.max()); return ms, p / p.sum()
        th = np.array(s.P["theta"]); n = len(s.cols); z = Z @ th[:n]; c = math.exp(th[n]); eps = 1 / (1 + math.exp(-th[n + 1]))
        inside = X[:, 0] <= c
        def sm(mask):
            if not mask.any(): return None
            e = np.where(mask, np.exp(z - z[mask].max()), 0); return e / e.sum()
        pin, pout = sm(inside), sm(~inside)
        if pin is None: return ms, pout
        if pout is None: return ms, pin
        return ms, (1 - eps) * pin + eps * pout


class Engine:
    def __init__(s, name, eng, depth): s.name, s.eng, s.depth = name, eng, depth
    def probs(s, b, hist):
        mv = s.eng.play(b, chess.engine.Limit(depth=s.depth)).move; ms = list(b.legal_moves)
        return ms, np.array([1.0 if m == mv else 0.0 for m in ms])


def roster(weights_dir, results_dir, engine):
    """All available villagers. Network weights come from weights/<name>.pt (+ .json with its architecture)."""
    players = []
    arch = {"former_330min": "former", "cnn_big_330min": "cnn_big"}
    for f in sorted(os.listdir(weights_dir)):
        if not f.endswith(".pt"): continue
        name = f[:-3]; a = arch.get(name, name)
        if a == "goodday":
            players += [Net("goodday_win", a, os.path.join(weights_dir, f), cond=2), Net("goodday_loss", a, os.path.join(weights_dir, f), cond=0)]
        elif a in MODELS: players.append(Net(name, a, os.path.join(weights_dir, f)))
    for a in ["irl", "irl_engine", "kan_add", "kan_deep", "pso", "ga", "es"]:
        p = os.path.join(results_dir, a + ".json")
        if os.path.exists(p) and "policy" in json.load(open(p)): players.append(FeaturePolicy(a, json.load(open(p)), engine))
    players += [Engine("stockfish_d1", engine, 1), Engine("stockfish_d4", engine, 4)]
    return players
