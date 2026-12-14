"""The maelstrom: gather the games of the people the player actually meets, and encode their moves.

Picks recent opponents who were close to the player's own rating at the time, fetches each one's newest
games from Chess.com, and encodes every position where *that* opponent was to move (same encoding as prep.py),
tagged with a player id. The player's own training positions join the mix as player 0.

Writes data/corpus.npz  (Xp packed bits, Y, P=ply index, I=player id) and data/players.json.
"""
import io, json, os, sys, time, urllib.error, urllib.request
from multiprocessing import Pool

import chess, chess.pgn, numpy as np

from prep import enc, idx

ME = (sys.argv[1] if len(sys.argv) > 1 else "MrTazz16").lower()
N_OPP = int(os.environ.get("N_OPP", "700"))
PER = int(os.environ.get("PER", "250"))           # games per opponent
MONTHS = int(os.environ.get("MONTHS", "4"))       # newest archive months to read per opponent
BAND = int(os.environ.get("BAND", "120"))         # opponent within this many points of the player at the time
SINCE_DAYS = int(os.environ.get("SINCE_DAYS", "365"))
TEST_DAYS = int(os.environ.get("TEST_DAYS", "28"))
UA = {"User-Agent": "ChessAI village (github.com/TarrinSk/ChessAI; opponent corpus)"}


def get(url):
    last = None
    for attempt in range(4):
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read())
        except urllib.error.HTTPError as err:
            if err.code in (404, 410): return None
            last = err; time.sleep(3 + attempt * 5)
        except Exception as err:
            last = err; time.sleep(2 + attempt * 3)
    print("giving up on", url, last, flush=True); return None


def pick_opponents(games):
    now = time.time(); seen = {}
    for g in sorted(games, key=lambda g: -g["end_time"]):
        if g["end_time"] < now - SINCE_DAYS * 86400 or g.get("rules") != "chess": continue
        w = g["white"]["username"].lower() == ME
        me, op = (g["white"], g["black"]) if w else (g["black"], g["white"])
        name = op["username"].lower()
        if abs(op["rating"] - me["rating"]) <= BAND and name not in seen and name != ME:
            seen[name] = {"name": op["username"], "rating_vs_me": op["rating"], "met": g["end_time"]}
        if len(seen) >= N_OPP: break
    return list(seen.values())


def encode(job):
    pid, who, pgn = job
    try:
        pg = chess.pgn.read_game(io.StringIO(pgn)); b = pg.board()
        white = pg.headers.get("White", "").lower() == who
        X, Y, P = [], [], []; k = 0
        for i, m in enumerate(pg.mainline_moves()):
            if (b.turn == chess.WHITE) == white and i >= 2:
                X.append(np.packbits(enc(b))); Y.append(idx(m, b.turn)); P.append(k); k += 1
            b.push(m)
        return pid, X, Y, P
    except Exception:
        return pid, [], [], []


if __name__ == "__main__":
    mine = json.load(open("data/games.json"))
    opps = pick_opponents(mine)
    print(len(opps), "opponents picked", flush=True)
    jobs, players, t0 = [], [{"pid": 0, "name": ME, "me": True}], time.time()
    for n, o in enumerate(opps, 1):
        arch = get(f"https://api.chess.com/pub/player/{o['name'].lower()}/games/archives")
        if not arch or not arch.get("archives"): continue
        got = []
        for url in reversed(arch["archives"][-MONTHS:]):
            d = get(url); time.sleep(0.2)
            got += [g for g in (d or {}).get("games", []) if g.get("rules") == "chess" and g.get("time_class") in ("blitz", "bullet", "rapid") and "pgn" in g]
            if len(got) >= PER: break
        got = sorted(got, key=lambda g: -g["end_time"])[:PER]
        if len(got) < 20: continue
        pid = len(players); who = o["name"].lower()
        ratings = [g["white" if g["white"]["username"].lower() == who else "black"]["rating"] for g in got]
        tcs = [g["time_class"] for g in got]
        players.append({"pid": pid, "name": o["name"], "rating_vs_me": o["rating_vs_me"], "rating": int(np.median(ratings)),
                        "games": len(got), "blitz": tcs.count("blitz"), "bullet": tcs.count("bullet"), "rapid": tcs.count("rapid"),
                        "wins": sum(g["white" if g["white"]["username"].lower() == who else "black"]["result"] == "win" for g in got)})
        jobs += [(pid, who, g["pgn"]) for g in got]
        if n % 25 == 0: print(f"{n}/{len(opps)} opponents, {len(players) - 1} kept, {len(jobs)} games, {time.time() - t0:.0f}s", flush=True)
    print(len(players) - 1, "opponents,", len(jobs), "games", flush=True)
    with Pool(os.cpu_count()) as pool:
        rows = pool.map(encode, jobs, chunksize=40)
    X = [x for r in rows for x in r[1]]; Y = [y for r in rows for y in r[2]]; P = [p for r in rows for p in r[3]]
    I = [r[0] for r in rows for _ in r[1]]
    cnt = np.bincount(I, minlength=len(players))
    for p in players[1:]: p["positions"] = int(cnt[p["pid"]])
    # the player's own training positions (prep.py output) join as player 0
    tr = np.load("data/train.npz")
    Xme = np.packbits(tr["X"].reshape(len(tr["X"]), -1), axis=1)
    players[0]["positions"] = int(len(Xme))
    np.savez("data/corpus.npz", Xp=np.concatenate([np.array(X, np.uint8), Xme]), Y=np.concatenate([np.array(Y, np.int16), tr["Y"]]),
             P=np.concatenate([np.array(P, np.int16), tr["P"].astype(np.int16)]), I=np.concatenate([np.array(I, np.int16), np.zeros(len(Xme), np.int16)]))
    json.dump(players, open("data/players.json", "w"))
    print("corpus", len(X) + len(Xme), "positions;", len(X), "from opponents,", len(Xme), "mine", flush=True)
