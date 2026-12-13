"""Round-robin arena: every villager plays every other, both colours. Moves are *sampled* from each
villager's probabilities, so they play like people (including the mistakes). Unfinished games are
adjudicated by Stockfish. Ratings come from a Bradley-Terry fit, anchored so the average is 1000."""
import argparse, io, itertools, json, os, random, sys, time
from multiprocessing import Pool
import chess, chess.engine, chess.pgn, numpy as np
sys.path.insert(0, os.path.dirname(__file__))

ap = argparse.ArgumentParser(); ap.add_argument("--games", type=int, default=2, help="games per pairing per colour")
ap.add_argument("--max_plies", type=int, default=160); ap.add_argument("--engine", default="stockfish")
args = ap.parse_args()
P = None


def init():
    global P, ENG
    import torch; torch.set_num_threads(1)
    from policies import roster
    ENG = chess.engine.SimpleEngine.popen_uci(args.engine); ENG.configure({"Threads": 1})
    P = {p.name: p for p in roster("weights", "results", ENG)}


def play(job):
    w, b, seed = job; rng = np.random.default_rng(seed); board = chess.Board(); hist = []
    while not board.is_game_over(claim_draw=True) and len(hist) < args.max_plies:
        ms, p = P[w if board.turn else b].probs(board, hist)
        m = ms[rng.choice(len(ms), p=p / p.sum())]; board.push(m); hist.append(m)
    if board.is_game_over(claim_draw=True): res = board.result(claim_draw=True); how = "rules"
    else:
        sc = ENG.analyse(board, chess.engine.Limit(depth=12))["score"].white().score(mate_score=3000)
        res = "1-0" if sc > 300 else "0-1" if sc < -300 else "1/2-1/2"; how = f"adjudicated {sc:+d}"
    g = chess.pgn.Game.from_board(board); g.headers.update({"Event": "Village arena", "White": w, "Black": b, "Result": res, "Termination": how})
    return w, b, res, str(g)


if __name__ == "__main__":
    init(); names = list(P); print("players", names, flush=True)
    jobs = [(a, b, 1000 * i + k) for i, (a, b) in enumerate(itertools.permutations(names, 2)) for k in range(args.games)]
    random.Random(0).shuffle(jobs); t0 = time.time()
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(os.cpu_count(), initializer=init) as pool:
        out = []
        for n, r in enumerate(pool.imap_unordered(play, jobs, chunksize=2)):
            out.append(r)
            if n % 50 == 0: print(n, "/", len(jobs), round(time.time() - t0), "s", flush=True)
    os.makedirs("arena", exist_ok=True)
    open("arena/games.pgn", "w").write("\n\n".join(o[3] for o in out) + "\n")
    # Bradley-Terry ratings (draw = half a win each), anchored at mean 1000
    idx = {n: i for i, n in enumerate(names)}; W = np.zeros((len(names), len(names)))
    for w, b, res, _ in out:
        s = {"1-0": 1, "0-1": 0, "1/2-1/2": .5}[res]; W[idx[w], idx[b]] += s; W[idx[b], idx[w]] += 1 - s
    r = np.ones(len(names))
    for _ in range(2000):
        N = W + W.T; num = W.sum(1) + .5; den = (N / (r[:, None] + r[None, :])).sum(1) + 1 / (r + 1); r = num / den; r /= np.exp(np.log(r).mean())
    elo = 400 * np.log10(r); elo = elo - elo.mean() + 1000
    table = sorted(({"name": n, "elo": round(float(elo[idx[n]])), "score": float(W[idx[n]].sum()), "games": float((W + W.T)[idx[n]].sum())} for n in names), key=lambda t: -t["elo"])
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "games": len(out), "table": table,
               "pairs": [[w, b, res] for w, b, res, _ in out]}, open("arena/ratings.json", "w"), indent=1)
    for t in table: print(t, flush=True)
    try: ENG.quit()
    except Exception: pass
    os._exit(0)
