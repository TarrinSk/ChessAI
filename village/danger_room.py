"""Danger Room v2: puzzles from the player's riskiest moments, one per game, each with an explanation.

1. Score every position the player faced in recent games with the danger model (board + clock + situation).
2. Check each game's riskiest few with Stockfish and keep ONE puzzle per game: a real blunder if there was one,
   otherwise (for some games) a high-risk position he survived.
3. Deep analysis of each puzzle: a loss for every legal move, the best line, the line that punishes the move he
   played, the opponent's threat before he moved, simple tactical motifs, and a plain-language explanation.
Writes puzzles/danger_room.json.
"""
import io, json, math, os, sys, time
from multiprocessing import Pool

import chess, chess.engine, chess.pgn, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from prep import enc, idx as midx
from models import Former

USER = os.environ.get("PLAYER", "mrtazz16").lower(); ENGINE = sys.argv[1] if len(sys.argv) > 1 else "stockfish"
DAYS = int(os.environ.get("DAYS", "180")); MAX = int(os.environ.get("MAX", "240")); CAND = int(os.environ.get("CAND", "5"))
TC = {"bullet": 0, "blitz": 1, "rapid": 2}
VAL = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
NAME = {1: "pawn", 2: "knight", 3: "bishop", 4: "rook", 5: "queen", 6: "king"}


class Danger(nn.Module):  # train_danger.py (9 scalars) or train_v2.py danger_eval (10: + engine eval)
    def __init__(s, d=128, L=4, scalars=True, ns=9):
        super().__init__(); s.sc = scalars; s.e = nn.Linear(14, d); s.pos = nn.Parameter(torch.randn(64, d) * .02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True, norm_first=True), L, enable_nested_tensor=False)
        s.head = nn.Sequential(nn.Linear(d + (ns if scalars else 0), 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x, sc):
        z = s.enc(s.e(x.transpose(1, 2)) + s.pos).mean(1)
        return s.head(torch.cat([z, sc], 1) if s.sc else z).squeeze(-1)


# ---------- pass 1: every position, no engine
def positions(g):
    if g.get("rules") != "chess" or g.get("time_class") not in TC: return []
    white = g["white"]["username"].lower() == USER; me = chess.WHITE if white else chess.BLACK
    mine, his = (g["white"], g["black"]) if white else (g["black"], g["white"])
    base, _, inc = g["time_control"].partition("+"); base = float(base); inc = float(inc or 0)
    pg = chess.pgn.read_game(io.StringIO(g["pgn"])); out, clock, node, ply = [], base, pg, 0
    while node.variations:
        nxt = node.variations[0]; b = node.board(); m = nxt.move
        if b.turn == me:
            if ply >= 10:
                mat = sum((1 if p.color == me else -1) * VAL[p.piece_type] for p in b.piece_map().values())
                out.append({"x": enc(b), "s": [clock / base, min(clock, 600) / 300, inc / 5, (his["rating"] - mine["rating"]) / 400, ply / 100, mat / 10] + [1.0 if TC[g["time_class"]] == k else 0.0 for k in range(3)],
                            "fen": b.fen(), "move": m.uci(), "ply": ply, "clock": round(clock), "url": g["url"], "end": g["end_time"],
                            "opp": his["username"], "opp_rating": his["rating"], "my_rating": mine["rating"], "tc": g["time_control"], "white": white})
            c = nxt.clock()
            if c is not None: clock = c
        node = nxt; ply += 1
    return out


def init():
    global E; E = chess.engine.SimpleEngine.popen_uci(ENGINE); E.configure({"Threads": 1, "Hash": 64})


def cp(sc, me): return sc.pov(me).score(mate_score=3000)


# ---------- pass 2: quick loss check on candidates
def evalrow(p):
    """Engine eval (depth 8, mover's view) for the eval-aware danger meter; flags missed forced mates."""
    b = chess.Board(p["fen"]); me = b.turn; i = E.analyse(b, chess.engine.Limit(depth=8)); s = i["score"].pov(me)
    e = max(-1500, min(1500, s.score(mate_score=1500))); mate = None
    if s.is_mate() and s.mate() > 0:
        a = b.copy(); a.push(chess.Move.from_uci(p["move"]))
        if not a.is_checkmate():
            sa = E.analyse(a, chess.engine.Limit(depth=8))["score"].pov(me)
            if not (sa.is_mate() and sa.mate() > 0): mate = s.mate()
    return e, mate


def quick(p):
    b = chess.Board(p["fen"]); me = b.turn; m = chess.Move.from_uci(p["move"]); L = chess.engine.Limit(depth=11)
    i = E.analyse(b, L); best = cp(i["score"], me); bm = i["pv"][0]
    if bm == m: after = best
    else: b.push(m); after = cp(E.analyse(b, L)["score"], me)
    p["loss"] = max(0, min(999, best - after)); p["best_cp"] = best; return p


# ---------- pass 3: deep analysis + explanation
def attacked_valuable(b, sq, color):
    """Pieces of `color` attacked by the piece on sq that are worth taking (undefended or worth more than the attacker)."""
    att = b.piece_at(sq); hits = []
    for t in b.attacks(sq):
        q = b.piece_at(t)
        if q and q.color == color and (q.piece_type == chess.KING or not b.attackers(color, t) or VAL[q.piece_type] > VAL[att.piece_type]):
            hits.append((t, q))
    return hits


def motif(b, m, mover):
    """Describe what move m does for `mover` on board b (before the move). Returns (tag, phrase)."""
    victim = b.piece_at(m.to_square) if not b.is_en_passant(m) else chess.Piece(chess.PAWN, not mover)
    defended = victim is not None and bool(b.attackers(not mover, m.to_square))
    san = b.san(m); a = b.copy(); a.push(m)
    if a.is_checkmate(): return "mate", "checkmate"
    if m.promotion: return "promotion", f"promotes to a {NAME[m.promotion]}"
    hits = [h for h in attacked_valuable(a, m.to_square, not mover) if h[1].piece_type != chess.KING or a.is_check()]
    big = [h for h in hits if h[1].piece_type == chess.KING or VAL[h[1].piece_type] >= 3]
    if len(big) >= 2:
        hits = big
        types = sorted({h[1].piece_type for h in hits}, key=lambda t: -(100 if t == chess.KING else VAL[t]))
        return "fork", ("forks your " + " and ".join(NAME[t] for t in types[:2])) if len(types) > 1 else f"attacks two {NAME[types[0]]}s at once"
    # discovered attack: another piece of the mover now attacks something valuable or gives check
    disc = [s for s in a.checkers() if s != m.to_square]
    if disc: return "discovered", "uncovers a check from the " + NAME[a.piece_at(disc[0]).piece_type]
    if victim is not None:
        if not defended: return "hanging", f"takes the undefended {NAME[victim.piece_type]} on {chess.square_name(m.to_square)}"
        if VAL[victim.piece_type] > VAL[b.piece_at(m.from_square).piece_type]: return "trade-up", f"wins the {NAME[victim.piece_type]} for a {NAME[b.piece_at(m.from_square).piece_type]}"
        return "capture", f"captures on {chess.square_name(m.to_square)}"
    if a.is_check(): return "check", "gives check"
    if len(hits) == 1 and hits[0][1].piece_type != chess.KING: return "threat", f"attacks the {NAME[hits[0][1].piece_type]} on {chess.square_name(hits[0][0])}"
    return "quiet", "is a quiet move"


def line_san(b, pv, n=6):
    b = b.copy(); out = []
    for m in pv[:n]:
        if m not in b.legal_moves: break
        out.append([m.uci(), b.san(m)]); b.push(m)
    return out


def deep(p):
    b = chess.Board(p["fen"]); me = b.turn; L = chess.engine.Limit(depth=14)
    infos = E.analyse(b, L, multipv=min(40, b.legal_moves.count()))
    sc = {x["pv"][0].uci(): cp(x["score"], me) for x in infos}
    top = max(sc.values()); bm = infos[0]["pv"][0]
    loss = {u: min(999, max(0, top - v)) for u, v in sc.items()}
    played = chess.Move.from_uci(p["move"])
    if played.uci() not in loss:  # outside the 40 lines: score it on its own
        a = b.copy(); a.push(played); loss[played.uci()] = min(999, max(0, top - cp(E.analyse(a, L)["score"], me)))
    # the line that punishes his move
    a = b.copy(); a.push(played); ref = E.analyse(a, L); refl = line_san(a, ref.get("pv", []))
    reply = ref["pv"][0] if ref.get("pv") else None
    # what the opponent was threatening before he moved (pass the move to them)
    threat = None
    if not b.is_check():
        n = b.copy(); n.push(chess.Move.null())
        try:
            ti = E.analyse(n, chess.engine.Limit(depth=12)); tm = ti["pv"][0]
            gain = cp(E.analyse(b, chess.engine.Limit(depth=12))["score"], me) - cp(ti["score"], me)
            if gain >= 150: threat = {"uci": tm.uci(), "san": n.san(tm), "gain": int(gain), "motif": motif(n, tm, not me)}
        except Exception:
            pass
    side = "White" if not me else "Black"  # the opponent
    bt, bphrase = motif(b, bm, me)
    pl_loss = loss[played.uci()]; rt = None; text = []
    best_mate = infos[0]["score"].pov(me).mate()
    ref_sc = ref["score"].pov(me)
    def material(bb): return sum((1 if q.color == me else -1) * VAL[q.piece_type] for q in bb.piece_map().values())
    def worth(n): return {1: "a pawn", 2: "two pawns", 3: "a minor piece", 4: "a piece and a pawn", 5: "a rook", 6: "a rook and a pawn"}.get(n, "a queen's worth" if n >= 8 else f"{n} points of material")
    if best_mate and best_mate > 0 and pl_loss >= 120:
        text.append(f"You had mate in {best_mate}, starting with {b.san(bm)}." if best_mate > 1 else f"You had mate in one: {b.san(bm)}.")
    if best_mate and best_mate > 0 and pl_loss >= 120:
        rt = motif(a, reply, not me)[0] if reply is not None else None
        if ref_sc.is_mate() and ref_sc.mate() < 0: text.append(f"Instead {b.san(played)} walks into mate yourself.")
        else: text.append(f"{b.san(played)} lets it slip. When you have a check, look for the mate first.")
    elif pl_loss >= 120 and reply is not None:
        rt, rphrase = motif(a, reply, not me)
        if ref_sc.is_mate() and ref_sc.mate() < 0:
            text.append(f"{b.san(played)} walks into mate: {side} starts with {a.san(reply)}.")
        elif rt in ("fork", "hanging", "trade-up", "discovered", "mate", "promotion"):
            text.append(f"{b.san(played)} lets {side} play {a.san(reply)}, which {rphrase}.")
        else:
            end = a.copy()
            for u, _ in refl:
                end.push(chess.Move.from_uci(u))
            drop = material(a) - material(end)
            line = " ".join(x[1] for x in refl[:4])
            if drop >= 1: text.append(f"{b.san(played)} loses {worth(drop)}: the punishing line runs {line}.")
            elif pl_loss >= 900: text.append(f"{b.san(played)} throws away a winning position: after {line}, it's gone.")
            else: text.append(f"{b.san(played)} lets {side} take over with {a.san(reply)}; the engine swings {pl_loss / 100:.1f} pawns their way.")
        if threat and threat["san"] != a.san(reply) and not (best_mate and best_mate > 0):
            tp = threat["motif"]
            text.append(f"The warning sign was already there: {side} threatened {threat['san']}" + (f", which {tp[1]}." if tp[0] != "quiet" else "."))
        elif threat and threat["san"] == a.san(reply):
            text.append("That was the threat on the board before you moved: a blunder check would have caught it.")
    elif pl_loss < 60:
        text.append(f"Then-you found {b.san(played)}, which holds.")
    else:
        text.append(f"{b.san(played)} costs about {pl_loss / 100:.1f} pawns, but nothing collapses at once.")
    if not (best_mate and best_mate > 0):
        text.append(f"Stockfish prefers {b.san(bm)}, which {bphrase}" + ("." if bt != "quiet" else ", keeping everything covered."))
    p.update(loss=loss, best=bm.uci(), bestSan=b.san(bm), bestLine=line_san(b, infos[0]["pv"]), refLine=refl,
             thenLoss=pl_loss, eval=round(top / 100, 1) if abs(top) < 2000 else ("M" if top > 0 else "-M"),
             threat=threat, bestMotif=bt, refMotif=rt, bestMate=best_mate if best_mate and best_mate > 0 else None, explain=" ".join(text), good=sorted(u for u, l in loss.items() if l <= 60))
    return p


if __name__ == "__main__":
    t0 = time.time()
    games = [g for g in json.load(open("data/games.json")) if g.get("end_time", 0) >= time.time() - DAYS * 86400]
    with Pool(os.cpu_count()) as pool: rows = [r for rs in pool.map(positions, games, chunksize=8) for r in rs]
    print(len(games), "games", len(rows), "positions", round(time.time() - t0), "s", flush=True)
    use_eval = os.path.exists("weights/danger_eval.pt")
    if use_eval:
        with Pool(os.cpu_count(), initializer=init) as pool: ev = pool.map(evalrow, rows, chunksize=64)
        for r, (e, mate) in zip(rows, ev): r["s"] = r["s"] + [e / 1000]; r["missed_mate"] = mate
        dm = Danger(ns=10); dm.load_state_dict(torch.load("weights/danger_eval.pt", map_location="cpu"))
        print("evals done;", sum(1 for r in rows if r["missed_mate"]), "missed mates", round(time.time() - t0), "s", flush=True)
    else:
        dm = Danger(); dm.load_state_dict(torch.load("weights/danger_full.pt", map_location="cpu"))
    dm.eval()
    X = torch.tensor(np.array([r["x"] for r in rows]), dtype=torch.float32); S = torch.tensor([r["s"] for r in rows], dtype=torch.float32)
    with torch.no_grad(): risk = torch.cat([torch.sigmoid(dm(X[i:i + 2048], S[i:i + 2048])) for i in range(0, len(rows), 2048)]).numpy()
    by = {}
    for r, k in zip(rows, risk): r["risk"] = round(float(k), 3); r.pop("x"); r.pop("s"); by.setdefault(r["url"], []).append(r)
    cands = [p for g in by.values() for p in sorted(g, key=lambda r: -r["risk"])[:CAND]]
    print(len(cands), "candidates", round(time.time() - t0), "s", flush=True)
    with Pool(os.cpu_count(), initializer=init) as pool: cands = pool.map(quick, cands, chunksize=4)
    blunders, survived = [], []
    for url in by:
        g = [c for c in cands if c["url"] == url]
        bl = [c for c in g if c["loss"] >= 150 and c["best_cp"] > -300]
        if bl: blunders.append(max(bl, key=lambda c: c["risk"]))
        else:
            sv = [c for c in g if c["loss"] < 30 and abs(c["best_cp"]) < 600]
            if sv: survived.append(max(sv, key=lambda c: c["risk"]))
    blunders.sort(key=lambda c: -c["risk"]); survived.sort(key=lambda c: -c["risk"])
    pick = blunders[:int(MAX * .75)] + survived[:MAX - min(len(blunders), int(MAX * .75))]
    have = {p["fen"] for p in pick}
    mates = sorted((r for g in by.values() for r in g if r.get("missed_mate") and r["fen"] not in have), key=lambda r: -r["end"])[:int(os.environ.get("MATES", "60"))]
    pick += mates
    print(len(blunders), "games with a blunder,", len(survived), "survived,", len(mates), "missed mates;", len(pick), "puzzles", round(time.time() - t0), "s", flush=True)
    with Pool(os.cpu_count(), initializer=init) as pool: pick = pool.map(deep, pick, chunksize=2)
    # what the transformer villager expects him to play
    sd = torch.load("weights/former.pt", map_location="cpu"); hinted = sd["e.weight"].shape[1] == 16
    fm = Former(128, 4)
    if hinted: fm.e = nn.Linear(16, 128)
    fm.load_state_dict(sd); fm.eval()
    for i, p in enumerate(pick):
        b = chess.Board(p["fen"]); ms = list(b.legal_moves); x = torch.tensor(enc(b), dtype=torch.float32)
        if hinted:  # the engine-hint planes, from Stockfish's best move
            h = torch.zeros(2, 64); bi = midx(chess.Move.from_uci(p["best"]), b.turn); h[0, bi // 64] = 1; h[1, bi % 64] = 1; x = torch.cat([x, h])
        with torch.no_grad(): lo = fm(x[None], None)[0]
        pr = F.softmax(torch.stack([lo[midx(m, b.turn)] for m in ms]), 0); top = pr.topk(min(3, len(ms)))
        p["tazz"] = [[ms[j].uci(), b.san(ms[j]), round(float(v), 3)] for v, j in zip(top.values, top.indices)]
        p["tazzOnPlayed"] = round(float(pr[ms.index(chess.Move.from_uci(p["move"]))]), 3)
        p.update(id=i, side="w" if b.turn else "b", played=p["move"], playedSan=b.san(chess.Move.from_uci(p["move"])), blundered=p["thenLoss"] >= 150,
                 moveNo=p["ply"] // 2 + 1, date=time.strftime("%Y-%m-%d", time.gmtime(p["end"])))
    os.makedirs("puzzles", exist_ok=True)
    json.dump(pick, open("puzzles/danger_room.json", "w"), separators=(",", ":"))
    print("done", len(pick), round(time.time() - t0), "s", flush=True)
