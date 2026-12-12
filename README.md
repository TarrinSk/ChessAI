# ChessAI: the village

Neural networks that learn to play like one person: [MrTazz16](https://www.chess.com/member/MrTazz16).

Every villager is trained on the same data (every position where MrTazz16 was to move, from all his
Chess.com games) and scored the same way as the Maia and Allie papers: how often its top move matches
the move he actually played, on his most recent four weeks of games, which it never saw in training.

| Villager | Idea it borrows |
|---|---|
| `mlp` | plain baseline |
| `grid` | one signed number per square (Tarrin's encoding) |
| `cnn`, `cnn_big` | Maia / Maia-2 residual tower |
| `former` | Chessformer / Maia-3: squares as tokens, attention policy head |
| `former_hist` | the same plus a GRU memory of the last 8 moves (Allie's "history matters") |
| `stockfish_d10` | reference: the engine's choice |

Run it: **Actions → Village training → Run workflow.** Each villager trains in its own job (free
4-core runners on public repos), and the leaderboard lands in [`results/leaderboard.md`](results/leaderboard.md).
