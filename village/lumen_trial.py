"""Trial set for the Lumen villager: recent positions (unseen by the transformer), with the context a language model
can use and the networks can't: clocks, recent moves, evaluation, session situation, plus Tazz's top five candidates.
Writes puzzles/lumen_trial.json (the answer, his actual move, is stored for scoring, never shown to the model)."""
import io, json, os, random, sys, time
import chess, chess.engine, chess.pgn, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from prep import enc, idx as midx
from models import Former

USER = "mrtazz16"; ENGINE = sys.argv[1]; DAYS = int(os.environ.get("DAYS", "28")); N = int(os.environ.get("N", "200"))
DRAW = ("agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient")
games = sorted((g for g in json.load(open("data/games.json")) if g.get("rules") == "chess" and g.get("time_class") in ("bullet", "blitz", "rapid") and "pgn" in g), key=lambda g: g["end_time"])
# session context
sess = {}; prev = None
for g in games:
    me = g["white"] if g["white"]["username"].lower() == USER else g["black"]
    if prev is None or g["end_time"] - prev["end"] > 40 * 60 + 600: ctx = {"game_in_session": 1, "losses_in_a_row": 0, "last_result": None}
    else:
        ctx = {"game_in_session": prev["ctx"]["game_in_session"] + 1, "last_result": prev["res"],
               "losses_in_a_row": prev["ctx"]["losses_in_a_row"] + 1 if prev["res"] not in ("win",) + DRAW else 0}
    sess[g["url"]] = ctx; prev = {"end": g["end_time"], "res": me["result"], "ctx": ctx}
recent = [g for g in games if g["end_time"] >= time.time() - DAYS * 86400]
rng = random.Random(7); cands = []
for g in recent:
    white = g["white"]["username"].lower() == USER; me = chess.WHITE if white else chess.BLACK
    pg = chess.pgn.read_game(io.StringIO(g["pgn"])); b = pg.board(); node = pg; sans = []; clocks = {True: None, False: None}; ply = 0
    opts = []
    while node.variations:
        nxt = node.variations[0]; m = nxt.move
        if b.turn == me and ply >= 10:
            opts.append({"fen": b.fen(), "move": m.uci(), "san": b.san(m), "ply": ply, "recent": sans[-6:], "my_clock": clocks[me], "opp_clock": clocks[not me]})
        sans.append(b.san(m)); b.push(m)
        c = nxt.clock()
        if c is not None: clocks[not b.turn] = round(c)
        node = nxt; ply += 1
    for o in rng.sample(opts, min(2, len(opts))):
        h = time.gmtime(g["end_time"] + 7200).tm_hour
        o.update(url=g["url"], tc=g["time_control"], my_rating=(g["white"] if white else g["black"])["rating"], opp_rating=(g["black"] if white else g["white"])["rating"],
                 hour_end_sast=h, side="White" if white else "Black", **sess[g["url"]]); cands.append(o)
rng.shuffle(cands); cands = cands[:N]
fm = Former(128, 4); fm.load_state_dict(torch.load("weights/former.pt", map_location="cpu")); fm.eval()
E = chess.engine.SimpleEngine.popen_uci(ENGINE); E.configure({"Threads": 4, "Hash": 256})
for i, o in enumerate(cands):
    b = chess.Board(o["fen"]); ms = list(b.legal_moves)
    with torch.no_grad(): lo = fm(torch.tensor(enc(b), dtype=torch.float32)[None], None)[0]
    pr = F.softmax(torch.stack([lo[midx(m, b.turn)] for m in ms]), 0); top = pr.topk(min(5, len(ms)))
    o["tazz"] = [[ms[j].uci(), b.san(ms[j]), round(float(v), 3)] for v, j in zip(top.values, top.indices)]
    info = E.analyse(b, chess.engine.Limit(depth=12)); bm = info["pv"][0]
    o["sf_best"] = b.san(bm); o["sf_best_uci"] = bm.uci(); sc = info["score"].pov(b.turn)
    o["eval"] = f"mate in {sc.mate()}" if sc.is_mate() else round(sc.score() / 100, 1)
    o["legal"] = [b.san(m) for m in ms]; o["id"] = i; o["move_no"] = o["ply"] // 2 + 1
E.quit()
hit = lambda f: round(sum(f(o) for o in cands) / len(cands), 4)
base = {"n": len(cands), "tazz_top1": hit(lambda o: o["tazz"][0][0] == o["move"]), "tazz_top5": hit(lambda o: o["move"] in [t[0] for t in o["tazz"]]),
        "stockfish": hit(lambda o: o["sf_best_uci"] == o["move"]),
        "sf_if_in_top5_else_tazz": hit(lambda o: (o["sf_best_uci"] if o["sf_best_uci"] in [t[0] for t in o["tazz"]] else o["tazz"][0][0]) == o["move"])}
print(base)
json.dump({"baselines": base, "positions": cands}, open("puzzles/lumen_trial.json", "w"), separators=(",", ":"))
