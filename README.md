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
| `nca` | neural cellular automaton: one tiny local rule, applied ten times across the board |
| `goodday` | Decision-Transformer-style outcome conditioning: what does *winning* Tarrin play vs *losing* Tarrin? |
| `irl` | maximum-entropy inverse RL: learns Tarrin's **values** (material, safety, activity...) from the positions he steers towards. No engine. |
| `irl_engine` | the same, plus the engine's view of each move |
| `irl_deep` | deep inverse RL: a CNN reward over the position after each move |
| `kan_add`, `kan_deep` | Kolmogorov-Arnold networks: one learnable curve per feature (readable "appetite" curves) |
| `pso`, `ga`, `es` | particle swarm, genetic algorithm, evolution strategies over a policy with non-differentiable knobs (move window, slip rate) |
| `hopfield` | modern Hopfield associative memory: "what did you play in the most similar positions?" |
| `hdc` | hyperdimensional computing: positions as 4,096-dimension hypervectors, recall by similarity |
| `stockfish_d10` | reference: the engine's choice |

Run it: **Actions → Village training → Run workflow.** Each villager trains in its own job (free
4-core runners on public repos), and the leaderboard lands in [`results/leaderboard.md`](results/leaderboard.md).
