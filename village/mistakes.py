"""Mistake fingerprints: where, why and how the player errs, next to his style twins and ordinary peers.

1. Fetch the newest blitz games of the player and of each comparison player.
2. Quick pass: Stockfish (depth 9) on every position; a move's loss = eval before minus eval after, for the mover.
3. Every move losing >= 100 cp (position not already decided) gets a deep look (depth 12): the punishing line,
   the best line, the opponent's threat before the move, and is classified:
     mate_missed      he had a forced mate and played something else
     into_mate        his move allowed a forced mate
     tactical_loss    the punishing line wins material from him (sub-motif: hanging, fork, discovered, trade-up, other)
     missed_tactic    the best line won material or mated; his move lost nothing, it just missed it
     positional       none of the above: the evaluation slid without material changing hands
   plus flags: threat_ignored (the opponent's threat was on the board and the move didn't meet it), phase, clock, eval state.
Writes results/mistakes.json.
"""
import io, json, os, sys, time, urllib.error, urllib.request
from multiprocessing import Pool
import chess, chess.engine, chess.pgn

sys.path.insert(0, os.path.dirname(__file__))
from danger_room import motif, VAL

ENGINE = sys.argv[1]; GAMES = int(os.environ.get("GAMES", "60")); ME = "mrtazz16"
UA = {"User-Agent": "ChessAI village (github.com/TarrinSk/ChessAI; mistake fingerprints)"}


def get(url):
    for a in range(4):
        try: return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read())
        except urllib.error.HTTPError as e:
            if e.code in (404, 410): return None
            time.sleep(3 + 4 * a)
        except Exception: time.sleep(2 + 3 * a)


def fetch(user):
    arch = (get(f"https://api.chess.com/pub/player/{user.lower()}/games/archives") or {}).get("archives", [])
    out = []
    for url in reversed(arch[-8:]):
        d = get(url) or {}; time.sleep(0.2)
        out += [g for g in d.get("games", []) if g.get("rules") == "chess" and g.get("time_class") == "blitz" and "pgn" in g]
        if len(out) >= GAMES: break
    return sorted(out, key=lambda g: -g["end_time"])[:GAMES]


def init():
    global E; E = chess.engine.SimpleEngine.popen_uci(ENGINE); E.configure({"Threads": 1, "Hash": 32})


def cp(s, me): return s.pov(me).score(mate_score=3000)


def material(b, me): return sum((1 if q.color == me else -1) * VAL[q.piece_type] for q in b.piece_map().values())


def after_line(b, pv, n=6):
    b = b.copy()
    for m in pv[:n]:
        if m not in b.legal_moves: break
        b.push(m)
    return b


def classify(b, played, me):
    L = chess.engine.Limit(depth=11)
    bi = E.analyse(b, L); best = bi["pv"][0]; sb = bi["score"].pov(me)
    a = b.copy(); a.push(played); ai = E.analyse(a, L); sa = ai["score"].pov(me)
    m0 = material(b, me)
    best_gain = material(after_line(b, bi["pv"]), me) - m0
    move_line = material(after_line(a, ai.get("pv", [])), me) - material(a, me) + (material(a, me) - m0)
    reply = ai["pv"][0] if ai.get("pv") else None
    sub = motif(a, reply, not me)[0] if reply is not None else None
    threat = None
    if not b.is_check():
        n = b.copy(); n.push(chess.Move.null())
        try:
            ti = E.analyse(n, chess.engine.Limit(depth=9)); gain = cp(bi["score"], me) - cp(ti["score"], me)
            if gain >= 150: threat = ti["pv"][0]
        except Exception: pass
    if sb.is_mate() and sb.mate() > 0 and not (sa.is_mate() and sa.mate() > 0): kind = "mate_missed"
    elif sa.is_mate() and sa.mate() < 0: kind = "into_mate"
    elif move_line <= -2: kind = "tactical_loss"
    elif best_gain >= 2: kind = "missed_tactic"
    else: kind = "positional"
    return {"kind": kind, "sub": sub if kind == "tactical_loss" else motif(b, best, me)[0], "threat_ignored": bool(threat is not None and reply is not None and reply == threat),
            "threat_present": threat is not None, "piece": b.piece_at(played.from_square).piece_type}


def game(args):
    user, g = args
    try:
        white = g["white"]["username"].lower() == user.lower(); me = chess.WHITE if white else chess.BLACK
        pg = chess.pgn.read_game(io.StringIO(g["pgn"])); b = pg.board(); node = pg; ply = 0; out = []; moves = 0
        L = chess.engine.Limit(depth=9); prev = cp(E.analyse(b, L)["score"], chess.WHITE); clock = None
        while node.variations:
            nxt = node.variations[0]; m = nxt.move; mover = b.turn
            before = prev; nb = b.copy(); nb.push(m)
            prev = cp(E.analyse(nb, L)["score"], chess.WHITE) if not nb.is_game_over() else (3000 if nb.is_checkmate() and mover == chess.WHITE else -3000 if nb.is_checkmate() else 0)
            if mover == me and ply >= 8:
                moves += 1
                e0 = before if me == chess.WHITE else -before; e1 = prev if me == chess.WHITE else -prev
                loss = e0 - e1
                if loss >= 100 and -400 < e0 < 600:
                    c = classify(b, m, me)
                    c.update(loss=int(min(loss, 1000)), eval=int(e0), clock=clock, ply=ply, pieces=len(b.piece_map()))
                    out.append(c)
            c_ = nxt.clock()
            if mover == me and c_ is not None: clock = round(c_)
            b = nb; node = nxt; ply += 1
        return user, moves, out
    except Exception as e:
        return user, 0, []


if __name__ == "__main__":
    pl = json.load(open("results/maelstrom/maelstrom_pre.json"))["players"]
    me_r = 1120
    others = [p for p in pl[1:]]
    twins = sorted(others, key=lambda p: -p["predicts_me"])[:20]
    tn = {p["name"] for p in twins}
    peers = [p for p in others if p["name"] not in tn and abs(p.get("rating", 0) - me_r) <= 60]
    peers = sorted(peers, key=lambda p: p["name"].lower())[:: max(1, len(peers) // 20)][:20]
    groups = {ME: "me", **{p["name"]: "twin" for p in twins}, **{p["name"]: "peer" for p in peers}}
    jobs = []; t0 = time.time()
    for u in groups:
        gs = fetch(u); jobs += [(u, g) for g in gs]
        print(u, groups[u], len(gs), "games", round(time.time() - t0), flush=True)
    with Pool(os.cpu_count(), initializer=init) as pool:
        res = pool.map(game, jobs, chunksize=2)
    agg = {}
    for u, n, errs in res:
        a = agg.setdefault(u, {"group": groups[u], "moves": 0, "errors": []}); a["moves"] += n; a["errors"] += errs
    meta = {p["name"]: {"rating": p.get("rating"), "predicts_me": p.get("predicts_me")} for p in pl}
    for u, a in agg.items(): a.update(meta.get(u, {}))
    os.makedirs("results", exist_ok=True)
    json.dump(agg, open("results/mistakes.json", "w"), separators=(",", ":"))
    print("done", len(jobs), "games", round(time.time() - t0), "s", flush=True)
