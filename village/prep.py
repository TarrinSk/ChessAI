"""Turn games into training tensors: every position where the player was to move.

Encoding (from the mover's point of view, board flipped when Black):
  14 x 64 planes: 6 own piece types, 6 opponent piece types, own castling, opponent castling.
Label: from_square*64 + to_square (also in the mover's frame).
History: the last 8 moves as tokens (4096 = padding), for the sequence models.
Split: games from the last TEST_DAYS days are the test set; everything earlier trains.
"""
import io, json, os, sys, time
from multiprocessing import Pool

import chess, chess.pgn, numpy as np

USER = (sys.argv[1] if len(sys.argv) > 1 else "MrTazz16").lower()
TEST_DAYS = int(os.environ.get("TEST_DAYS", "28"))
TEST_FROM = int(time.time()) - TEST_DAYS * 86400
MAX_TRAIN_POS = int(os.environ.get("MAX_TRAIN_POS", "0"))   # keep only the newest games up to this many positions
MAX_TEST_POS = int(os.environ.get("MAX_TEST_POS", "0"))
PIECE = {(t, own): i for i, (t, own) in enumerate([(t, o) for o in (True, False) for t in range(1, 7)])}


def enc(b):
    x = np.zeros((14, 64), np.uint8)
    us = b.turn
    for sq, p in b.piece_map().items():
        x[PIECE[(p.piece_type, p.color == us)], sq if us else sq ^ 56] = 1
    if b.has_kingside_castling_rights(us): x[12, 0:8] = 1
    if b.has_queenside_castling_rights(us): x[12, 8:16] = 1
    if b.has_kingside_castling_rights(not us): x[13, 0:8] = 1
    if b.has_queenside_castling_rights(not us): x[13, 8:16] = 1
    return x


def idx(m, us):
    f, t = (m.from_square, m.to_square) if us else (m.from_square ^ 56, m.to_square ^ 56)
    return f * 64 + t


def game(g):
    try:
        if g.get("rules") != "chess" or g.get("time_class") not in ("blitz", "bullet", "rapid"):
            return None
        white = g["white"]["username"].lower() == USER
        test = g["end_time"] >= TEST_FROM
        pg = chess.pgn.read_game(io.StringIO(g["pgn"]))
        b = pg.board()
        res = g["white" if white else "black"]["result"]
        R = 1 if res == "win" else (0 if res in ("agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient") else -1)
        X, Y, H, P, L, F, U, Q = [], [], [], [], [], [], [], []
        hist, k = [], 0
        for i, m in enumerate(pg.mainline_moves()):
            if (b.turn == chess.WHITE) == white and i >= 2:
                us = b.turn
                X.append(enc(b)); Y.append(idx(m, us)); P.append(k); k += 1
                h = [idx(mm, us if j % 2 == 0 else not us) for j, mm in enumerate(reversed(hist[-8:]))]
                H.append((h + [4096] * 8)[:8])
                F.append(b.fen()); U.append(m.uci()); Q.append(hist[-1].uci() if hist else "")
                if test:
                    L.append([idx(mm, us) for mm in b.legal_moves])
            hist.append(m); b.push(m)
        return test, X, Y, H, P, L, F, U, Q, R, g["end_time"]
    except Exception:
        return None


if __name__ == "__main__":
    games = json.load(open("data/games.json"))
    if MAX_TRAIN_POS:  # pre-trim to the newest games so huge histories fit in memory (exact cap applied below)
        games.sort(key=lambda g: -g.get("end_time", 0))
        test_g = [g for g in games if g.get("end_time", 0) >= TEST_FROM]
        games = test_g + [g for g in games if g.get("end_time", 0) < TEST_FROM][:MAX_TRAIN_POS // 12]
        print("pre-trimmed to", len(games), "games", flush=True)
    with Pool(os.cpu_count()) as pool:
        rows = [r for r in pool.map(game, games, chunksize=50) if r and r[1]]
    for test in (False, True):
        rs = sorted((r for r in rows if r[0] == test), key=lambda r: -r[10])
        cap = MAX_TEST_POS if test else MAX_TRAIN_POS
        if cap:
            keep, tot = [], 0
            for r in rs:
                if tot >= cap: break
                keep.append(r); tot += len(r[1])
            rs = keep
        print("test" if test else "train", len(rs), "games", sum(len(r[1]) for r in rs), "positions", flush=True)
        name = "test" if test else "train"
        np.savez_compressed(f"data/{name}.npz",
                            X=np.concatenate([np.array(r[1]) for r in rs]),
                            Y=np.concatenate([np.array(r[2]) for r in rs]).astype(np.int16),
                            H=np.concatenate([np.array(r[3]) for r in rs]).astype(np.int16),
                            P=np.concatenate([np.array(r[4]) for r in rs]),
                            R=np.concatenate([np.full(len(r[1]), r[9], np.int8) for r in rs]))
        fen = [f for r in rs for f in r[6]]; uci = [u for r in rs for u in r[7]]; last = [q for r in rs for q in r[8]]
        if test:
            json.dump({"legal": [l for r in rs for l in r[5]], "fen": fen, "uci": uci, "last": last}, open("data/test_meta.json", "w"))
        else:  # a sample of training positions with their FENs, for the feature-based villagers
            P = np.concatenate([np.array(r[4]) for r in rs]); rng = np.random.default_rng(1)
            pick = rng.choice(np.where(P >= 5)[0], min(12000, int((P >= 5).sum())), replace=False).tolist()
            json.dump({"idx": pick, "fen": [fen[i] for i in pick], "uci": [uci[i] for i in pick], "last": [last[i] for i in pick]}, open("data/train_meta.json", "w"))
        print(name, sum(len(r[1]) for r in rs), "positions from", len(rs), "games")
