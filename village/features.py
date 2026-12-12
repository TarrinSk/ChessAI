"""Candidate-move features for the feature-based villagers (IRL, KAN, swarms, evolution).

For a sample of positions: every legal move, its Stockfish score (MultiPV), move-type
features, and 'state' features of the position after the move (what inverse RL treats as
the player's values). Saved as data/features.npz with a padded candidate axis.
"""
import json, os, sys
from multiprocessing import Pool
import chess, chess.engine, numpy as np

ENGINE = sys.argv[1] if len(sys.argv) > 1 else "stockfish"
N_TRAIN, N_TEST = int(os.environ.get("N_TRAIN", "8000")), int(os.environ.get("N_TEST", "2000"))
KMAX, DEPTH = 48, int(os.environ.get("SF_DEPTH", "7"))
VAL = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
CENTER = [chess.D4, chess.E4, chess.D5, chess.E5]
NAMES = ["gap", "capture", "recapture", "check", "pawn", "knight", "bishop", "rook", "queen", "king", "castle",
         "toward_king", "retreat",
         "material", "mobility", "own_hanging", "opp_hanging", "own_king_danger", "opp_king_pressure",
         "center", "pawn_advance", "promotion", "keeps_castling"]
STATE = NAMES.index("material")  # features from here on describe the position after the move


def hanging(b, color):
    n = 0
    for sq, p in b.piece_map().items():
        if p.color == color and p.piece_type != 6 and b.attackers(not color, sq) and not b.attackers(color, sq):
            n += VAL[p.piece_type]
    return n


def zone(b, king_color, attacker):
    k = b.king(king_color)
    if k is None: return 0
    return sum(1 for sq in chess.SquareSet(chess.BB_KING_ATTACKS[k]) | chess.SquareSet.from_square(k) if b.attackers(attacker, sq))


def state(b, me):
    mat = sum((VAL[p.piece_type] if p.color == me else -VAL[p.piece_type]) for p in b.piece_map().values())
    mob_them = b.legal_moves.count()
    b.push(chess.Move.null()); mob_me = b.legal_moves.count() if not b.is_check() else mob_them; b.pop()
    adv = sum((chess.square_rank(sq) if me else 7 - chess.square_rank(sq)) for sq in b.pieces(1, me)) / 8
    ctr = sum(len(b.attackers(me, s)) - len(b.attackers(not me, s)) for s in CENTER) / 4
    return [mat, (mob_me - mob_them) / 10, hanging(b, me), hanging(b, not me), zone(b, me, not me) / 3, zone(b, not me, me) / 3,
            ctr, adv, 0.0, float(b.has_castling_rights(me))]


def kdist(a, b): return max(abs(chess.square_file(a) - chess.square_file(b)), abs(chess.square_rank(a) - chess.square_rank(b)))


def work(item):
    fen, uci, last = item
    eng = work.eng
    b = chess.Board(fen); me = b.turn; moves = list(b.legal_moves)
    if len(moves) < 2: return None
    info = eng.analyse(b, chess.engine.Limit(depth=DEPTH), multipv=min(len(moves), KMAX))
    sc = {i["pv"][0]: i["score"].pov(me).score(mate_score=3000) for i in info if "pv" in i}
    worst = min(sc.values()) if sc else 0
    best = max(sc.values()) if sc else 0
    lt = chess.Move.from_uci(last).to_square if last else None
    ek = b.king(not me); rows = []; y = -1
    for j, m in enumerate(moves[:KMAX]):
        p = b.piece_at(m.from_square); t = p.piece_type; cas = b.is_castling(m); cap = b.is_capture(m)
        s = sc.get(m, worst - 200)
        f = [min((best - s) / 100, 10), cap, cap and m.to_square == lt, b.gives_check(m),
             t == 1, t == 2, t == 3, t == 4, t == 5, t == 6 and not cas, cas,
             ((kdist(m.from_square, ek) - kdist(m.to_square, ek)) / 7) if ek is not None else 0,
             (chess.square_rank(m.to_square) - chess.square_rank(m.from_square)) * (1 if me else -1) < 0]
        b.push(m); st = state(b, me); b.pop()
        st[8] = float(m.promotion is not None)
        rows.append([float(v) for v in f] + st)
        if m.uci() == uci: y = j
    return rows, y


def init():
    work.eng = chess.engine.SimpleEngine.popen_uci(ENGINE); work.eng.configure({"Threads": 1})


if __name__ == "__main__":
    tm, te = json.load(open("data/train_meta.json")), json.load(open("data/test_meta.json"))
    tnp = np.load("data/test.npz"); rng = np.random.default_rng(0)
    tpick = rng.choice(np.where(tnp["P"] >= 5)[0], min(N_TEST, int((tnp["P"] >= 5).sum())), replace=False)
    items = [(tm["fen"][i], tm["uci"][i], tm["last"][i]) for i in range(min(N_TRAIN, len(tm["fen"])))]
    items += [(te["fen"][i], te["uci"][i], te["last"][i]) for i in tpick]
    split = np.array([0] * min(N_TRAIN, len(tm["fen"])) + [1] * len(tpick))
    with Pool(os.cpu_count(), initializer=init) as pool:
        out = pool.map(work, items, chunksize=16)
    keep = [i for i, o in enumerate(out) if o and o[1] >= 0]
    F = np.zeros((len(keep), KMAX, len(NAMES)), np.float32); M = np.zeros((len(keep), KMAX), bool); Y = np.zeros(len(keep), np.int64)
    for r, i in enumerate(keep):
        rows, y = out[i]; F[r, :len(rows)] = rows; M[r, :len(rows)] = True; Y[r] = y
    np.savez_compressed("data/features.npz", F=F, M=M, Y=Y, S=split[keep], fen=np.array([items[i][0] for i in keep]))
    json.dump({"names": NAMES, "state_from": STATE}, open("data/features_meta.json", "w"))
    print("features", F.shape, "train", int((split[keep] == 0).sum()), "test", int((split[keep] == 1).sum()))
