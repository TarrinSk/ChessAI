"""Label every sampled position by whether the player blundered there, using Stockfish.

For a position where MrTazz16 is to move: evaluate it (best line), then the position after his
actual move. loss = how many centipawns his move gave away. blunder = loss >= 200 while the
game was not already lost. Also records the clock, increment, rating gap and time control,
because time pressure is the obvious suspect and we want to measure it, not assume it."""
import io, json, os, random, sys, time
from multiprocessing import Pool
import chess, chess.engine, chess.pgn, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from prep import enc

USER = "mrtazz16"; ENGINE = sys.argv[1] if len(sys.argv) > 1 else "stockfish"
DEPTH = int(os.environ.get("SF_DEPTH", "9")); RATE = float(os.environ.get("SAMPLE", "0.22"))
TEST_FROM = int(time.time()) - int(os.environ.get("TEST_DAYS", "30")) * 86400
TC = {"bullet": 0, "blitz": 1, "rapid": 2}


def init():
    global E; E = chess.engine.SimpleEngine.popen_uci(ENGINE); E.configure({"Threads": 1, "Hash": 32})


def score(b, me):
    i = E.analyse(b, chess.engine.Limit(depth=DEPTH)); return i["score"].pov(me).score(mate_score=1500), (i.get("pv") or [None])[0]


def game(g):
    try:
        if g.get("rules") != "chess" or g.get("time_class") not in TC: return []
        white = g["white"]["username"].lower() == USER; me = chess.WHITE if white else chess.BLACK
        mine, his = (g["white"], g["black"]) if white else (g["black"], g["white"])
        base, _, inc = g["time_control"].partition("+"); base = float(base); inc = float(inc or 0)
        pg = chess.pgn.read_game(io.StringIO(g["pgn"])); rng = random.Random(g["end_time"])
        out, clock, node, ply = [], base, pg, 0
        while node.variations:
            nxt = node.variations[0]; b = node.board(); m = nxt.move
            if b.turn == me:
                if ply >= 10 and rng.random() < RATE:
                    best, bm = score(b, me)
                    if bm == m: after = best
                    else:
                        b.push(m); after = -E.analyse(b, chess.engine.Limit(depth=DEPTH))["score"].pov(not me).score(mate_score=1500); b.pop()
                    loss = max(0, min(1000, best - after)) if best is not None and after is not None else 0
                    mat = sum((1 if p.color == me else -1) * {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}[p.piece_type] for p in b.piece_map().values())
                    out.append({"x": enc(b).tolist(), "s": [clock / base, min(clock, 600) / 300, inc / 5, (his["rating"] - mine["rating"]) / 400, ply / 100, mat / 10] + [1.0 if TC[g["time_class"]] == k else 0.0 for k in range(3)],
                                "y": int(loss >= 200 and best > -300), "loss": int(loss), "best_cp": int(best), "fen": b.fen(), "move": b.san(m), "best": b.san(bm) if bm else "",
                                "test": g["end_time"] >= TEST_FROM, "url": g["url"], "clock": round(clock, 1), "tc": g["time_class"]})
                c = nxt.clock()
                if c is not None: clock = c
            node = nxt; ply += 1
        return out
    except Exception:
        return []


if __name__ == "__main__":
    games = [g for g in json.load(open("data/games.json")) if g.get("end_time", 0) >= int(os.environ.get("SINCE", "1672531200"))]  # 2023+
    t0 = time.time(); rows = []
    with Pool(os.cpu_count(), initializer=init) as pool:
        for i, r in enumerate(pool.imap_unordered(game, games, chunksize=4)):
            rows += r
            if i % 500 == 0: print(i, len(games), len(rows), round(time.time() - t0), "s", flush=True)
    X = np.array([r["x"] for r in rows], np.uint8); S = np.array([r["s"] for r in rows], np.float32); Y = np.array([r["y"] for r in rows], np.int8)
    T = np.array([r["test"] for r in rows]); np.savez_compressed("data/danger.npz", X=X, S=S, Y=Y, T=T, L=np.array([r["loss"] for r in rows], np.int16))
    json.dump([{k: r[k] for k in ("fen", "move", "best", "loss", "best_cp", "url", "clock", "tc", "test")} for r in rows], open("data/danger_meta.json", "w"))
    print("positions", len(rows), "blunder rate", round(float(Y.mean()), 4), "test", int(T.sum()), flush=True)
