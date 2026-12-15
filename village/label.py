"""Label a shard of games with Stockfish: every position gets an evaluation and a best move, every move a loss.

Shards: "me" = MrTazz16's own games (from data/games.json); "0".."N-1" = slices of the maelstrom crowd, re-fetched
from Chess.com. Both players' moves are kept (crowd games are all around the same rating).
Per position (in the mover's frame, as prep.py): packed board, move played, engine best move, eval before (mover's
view, cp, clipped), loss of the move played, scalars (clock, increment, rating gap, ply, material, time class, eval),
mover id, game end time, whether the mover is the player.
Writes data/label_<shard>.npz.
"""
import io, json, os, sys, time, urllib.error, urllib.request, zlib
from multiprocessing import Pool
import chess, chess.engine, chess.pgn, numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from prep import enc, idx

ENGINE = sys.argv[1]; SHARD = sys.argv[2]; NSH = int(os.environ.get("NSHARDS", "10"))
DEPTH = int(os.environ.get("DEPTH", "8")); PER = int(os.environ.get("PER", "250")); ME = "mrtazz16"
UA = {"User-Agent": "ChessAI village (github.com/TarrinSk/ChessAI; labelling)"}
VAL = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}; TC = {"bullet": 0, "blitz": 1, "rapid": 2}; CLIP = 1500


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
    for url in reversed(arch[-4:]):
        d = get(url) or {}; time.sleep(0.2)
        out += [g for g in d.get("games", []) if g.get("rules") == "chess" and g.get("time_class") in TC and "pgn" in g]
        if len(out) >= PER: break
    return sorted(out, key=lambda g: -g["end_time"])[:PER]


def init():
    global E; E = chess.engine.SimpleEngine.popen_uci(ENGINE); E.configure({"Threads": 1, "Hash": 16})


def ev(b):
    """(eval for side to move, best move) at DEPTH."""
    if b.is_checkmate(): return -CLIP, None
    if b.is_game_over(): return 0, None
    i = E.analyse(b, chess.engine.Limit(depth=DEPTH)); s = i["score"].pov(b.turn).score(mate_score=CLIP)
    return max(-CLIP, min(CLIP, s)), (i["pv"][0] if i.get("pv") else None)


def game(g):
    try:
        base, _, inc = g["time_control"].partition("+"); base = float(base.split("/")[-1]); inc = float(inc or 0)
        pg = chess.pgn.read_game(io.StringIO(g["pgn"])); nodes = list(pg.mainline())
        b = pg.board(); clock = {True: base, False: base}; rating = {True: g["white"]["rating"], False: g["black"]["rating"]}
        name = {True: g["white"]["username"].lower(), False: g["black"]["username"].lower()}
        e_now, best_now = ev(b); rows = []
        for k, nd in enumerate(nodes):
            m = nd.move; us = b.turn
            nb = b.copy(); nb.push(m); e_next, best_next = ev(nb)
            if k >= 6 and best_now is not None:
                mat = sum((1 if p.color == us else -1) * VAL[p.piece_type] for p in b.piece_map().values())
                loss = e_now + e_next  # mover's eval before minus mover's eval after (= -e_next)
                sc = [clock[us] / base, min(clock[us], 600) / 300, inc / 5, (rating[not us] - rating[us]) / 400, k / 100, mat / 10] + [1.0 if TC[g["time_class"]] == j else 0.0 for j in range(3)] + [e_now / 1000]
                lg = None
                if name[us] == ME and g["end_time"] >= time.time() - 40 * 86400:
                    z = np.zeros(4096, np.uint8); z[[idx(x, us) for x in b.legal_moves]] = 1; lg = np.packbits(z)
                rows.append((np.packbits(enc(b)), idx(m, us), idx(best_now, us), e_now, max(0, min(CLIP, loss)), sc,
                             zlib.crc32(name[us].encode()) & 0x7fffffff, g["end_time"], name[us] == ME, lg))
            c = nd.clock()
            if c is not None: clock[us] = c
            b, e_now, best_now = nb, e_next, best_next
        return rows
    except Exception:
        return []


if __name__ == "__main__":
    t0 = time.time()
    if SHARD == "me":
        games = [g for g in json.load(open("data/games.json")) if g.get("rules") == "chess" and g.get("time_class") in TC and "pgn" in g]
        games = sorted(games, key=lambda g: -g["end_time"])[:int(os.environ.get("MY_GAMES", "9000"))]
    else:
        pl = [p["name"] for p in json.load(open("results/maelstrom/players_raw.json"))[1:]]
        mine = pl[int(SHARD)::NSH]; games = []
        for i, u in enumerate(mine):
            games += fetch(u)
        seen = set(); games = [g for g in games if not (g["url"] in seen or seen.add(g["url"]))]
    print(SHARD, len(games), "games fetched", round(time.time() - t0), "s", flush=True)
    with Pool(os.cpu_count(), initializer=init) as pool:
        rows = [r for rs in pool.imap_unordered(game, games, chunksize=4) for r in rs]
    X, Y, B, Ev, L, S, P, T, M, LG = zip(*rows)
    LGI = np.array([i for i, l in enumerate(LG) if l is not None], np.int64)
    LGM = np.array([LG[i] for i in LGI], np.uint8).reshape(len(LGI), 512)
    os.makedirs("data", exist_ok=True)
    np.savez_compressed(f"data/label_{SHARD}.npz", X=np.array(X, np.uint8), Y=np.array(Y, np.int16), B=np.array(B, np.int16), E=np.array(Ev, np.int16),
                        L=np.array(L, np.int16), S=np.array(S, np.float16), P=np.array(P, np.int64), T=np.array(T, np.int64), M=np.array(M, bool), LGI=LGI, LGM=LGM)
    print(SHARD, len(rows), "positions", round(time.time() - t0), "s", flush=True)
