"""Reference: how often Stockfish plays the player's move on the same test positions."""
import json, sys
import chess, chess.engine, numpy as np

te = np.load("data/test.npz"); meta = json.load(open("data/test_meta.json"))
rng = np.random.default_rng(0)
pick = np.where(te["P"] >= 5)[0]; pick = rng.choice(pick, min(8000, len(pick)), replace=False)[:2000]
eng = chess.engine.SimpleEngine.popen_uci(sys.argv[1] if len(sys.argv) > 1 else "stockfish")
hits = 0
for i in pick:
    b = chess.Board(meta["fen"][i]); us = b.turn
    mv = eng.play(b, chess.engine.Limit(depth=10)).move
    f, t = (mv.from_square, mv.to_square) if us else (mv.from_square ^ 56, mv.to_square ^ 56)
    hits += (f * 64 + t) == int(te["Y"][i])
eng.quit()
json.dump({"name": "stockfish_d10", "top1": hits / len(pick), "exp": None, "params": None, "test_positions": len(pick)}, open("stockfish_d10.json", "w"))
print("stockfish", hits / len(pick))
