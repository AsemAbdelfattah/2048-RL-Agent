# 2048 DQN

A deep reinforcement learning agent for 2048, plus a web app that shows how it chooses its moves, lets you play against it from the same starting board, and explains how it learned.

The agent learns the value of **afterstates** (the board after a move, before the random tile appears) with a small CNN, using Double DQN, n-step returns, prioritized replay, distributional (QR-DQN) outputs and NoisyNets exploration. It also gets human help: a potential function that favours the "biggest tile in the top-right corner" strategy, and two hand-written move rules (avoid DOWN; favour UP and RIGHT).

There is also a [hint-free version](#hint-free-version) without any of that help. It learns the chance of reaching each tile. It has not had a full training run yet.

## Results

Measured with `evaluate.py` on seeded games with exploration noise off. The deployed network is `checkpoint/model.pt` (the final v10 weights).

| Move selection | Games | Mean score | Median | Reaches 2048 | Reaches 4096 |
|---|---|---|---|---|---|
| Network + move rules (depth 0) | 500 | 18,646 ± 509 | 16,126 | 37% | 2% |
| Network only, no move rules | 500 | 8,491 ± 206 | 7,116 | 2% | 0% |
| Network + rules + one-ply lookahead (depth 1, used by the web app) | 120 | 30,847 ± 1,455 | 32,530 | 70% | 16% |

On the same 120 seeds, lookahead beat depth 0 by 12,545 ± 1,778 points per game and won 74% of the games. It costs about 3 ms per move on one M1 Pro CPU core.

Training-time numbers (like the old "avg ~17,000, 2048 in 28% of games") include exploration noise and are not comparable to these.

The training code has since been corrected (see [What changed](#what-changed-in-v2)); the deployed weights predate that fix and are served with the matching legacy settings. A full-length run with the corrected code has not been done yet. In a short A/B (same seed, 500 episodes each, then 300 evaluation games), the corrected code scored 6,327 ± 231 and the original 6,278 ± 227, a paired difference of 50 ± 328: a tie at that length. The corrected code trains about 6% slower (285 vs 303 environment steps per second on an M1 Pro).

## Quick start

```bash
pip install -r requirements.txt
```

```bash
python web/app.py                                   # web app on http://localhost:5000
```

```bash
python evaluate.py checkpoint/model.pt --games 200 --depth 1
```

```bash
python play.py --depth 1                            # watch it in the terminal
```

```bash
python train.py --run-dir runs/v11                  # train (Ctrl+C saves; --resume continues)
```

```bash
python train.py --run-dir runs/hint-free --preset hint-free   # train without strategy hints
```

```bash
python plot.py runs/v11/training_stats.json
```

```bash
python -m pytest
```

On macOS, port 5000 is often taken by AirPlay; use `python web/app.py --port 5050`.

## Project structure

```
config.py        all hyperparameters (saved into every checkpoint and run)
game.py          CPU game engine (Gym-style), seedable
fast_game.py     compiled engine used for training: one 64-bit integer per board (numba)
gpu_game.py      tensor engine: 65,536-entry row lookup tables, used by policy.py
rewards.py       move rewards, corner-strategy potential Φ, move-rule prior
model.py         afterstate value CNN, NoisyLinear, one-hot encoding
tile_chances.py  hint-free version: chance of reaching each tile, its targets and loss
policy.py        greedy move selection (depth 0 / 1-ply lookahead) used by eval, replays, web
agent.py         replay buffer, n-step targets, TD update, checkpoints
train.py         training loop (writes runs/<name>/)
evaluate.py      seeded, noise-free evaluation
play.py          terminal viewer
replay.py        record replays for the web viewer
plot.py          training curves + per-checkpoint evaluation
web/             Flask app: app.py, inference.py, game_session.py, static/, templates/
checkpoint/      model.pt — the deployed weights
tests/           pytest suite
runs/            training runs (git-ignored; holds the historical v1–v10 runs)
```

## How it works

**Board encoding.** Each cell becomes a one-hot vector over 16 channels (empty, 2, 4, …, 32768), giving a (16, 4, 4) input.

**Network.** Three 2×2 convolutions with LayerNorm (4→3→2→3 spatial), then NoisyLinear 1152 → 128 → 64 → 51 quantiles. 463,590 parameters.

**What it learns.** For an afterstate x, V(x) is the discounted reward still to come. A move is scored as

```
Q(s, a) = r(s, a) + γ·V(x(s, a)) + prior(a)
```

where r(s, a) is the move's merge reward and prior(a) applies the move rules (−∞ if illegal, DOWN only when forced, +2 for UP/RIGHT). The n-step TD target for V(x_t) is

```
r_{t+1} + γ·r_{t+2} + … + γ^(n-2)·r_{t+n-1} + γ^(n-1)·[r(s_{t+n}, a*) + γ·V_target(x(s_{t+n}, a*))]
```

with a* chosen by the online network under the same rules (Double DQN). The loss is the quantile Huber loss over 51 quantiles, weighted by prioritized-replay importance weights.

**Corner strategy.** V(x) = net(x) + Φ(x), where Φ rewards a top row ordered left to right, the largest tile at the top-right corner, and the top row holding the largest tiles. Adding a fixed potential to the value is equivalent to potential-based reward shaping: it changes how fast good play is found, not which policy is optimal.

**Lookahead (depth 1).** For each legal move, average over every possible spawn (each empty cell × {2 at 90%, 4 at 10%}) the value of the best reply, then add the move's own reward. Up to a few hundred network evaluations per move, batched into one forward pass.

## Hint-free version

`--preset hint-free` switches off every setting that tells the agent how to play: the corner potential, the UP-merge bonus, the DOWN block and the UP/RIGHT bias (also in random exploration). The code refuses to train this version with any of them on.

Instead of one value, the network has an output for each tile from 2 to 32768: the chance that the game ever reaches it. One more output predicts the points still to come. A move is scored by

```
score(s, a) = Σ_k P(tile 2^k is ever reached | x(s, a)) + points_share · (points of the move + points to come, in thousands)
```

- **Every tile counts from the first move.** The sum is the expected number of tile sizes the game will reach, and 2048 is not a stopping point.
- **A small share of points** (20,000 points = one tile size) gives guidance while the next tile is far away. In exact calculations on a 3×3 board, tile chances alone did badly on the rarest tile, and a small share of points mostly fixed that.
- **Nothing is discounted.** A tile that has been reached counts as certain, so the network only learns about bigger ones.

The rest is the same DQN: Double DQN, 5-step returns, prioritized replay, noisy layers, target network and the same learning settings. The formulas are in `tile_chances.py`, and `tests/test_tile_chances.py` checks them against slow code written straight from the definitions.

Two more presets leave out one half of the score, for a fair comparison: `hint-free-points-only` and `hint-free-tiles-only`. All three stop after 12 million moves (the length of the v10 run) instead of a number of games, because better players play longer games. `--moves` changes that and stretches the learning-rate decay to match. Compare them with `evaluate.py` on the rates for 1024, 2048 and 4096; 256 says little, since a fixed order of moves reaches it in half of all games.

## Training speed

Training runs at about 480 moves per second on an M1 Pro, against about 205 before (same settings, timed back to back on a throwaway network). The learning step was 81% of the time and the game engine 8%, so most of the gain comes from learning:

- **Fewer GPU calls per update.** All weights live in one buffer, so clipping, Adam and the target update handle one tensor. The quantile-loss gradient is written out instead of traced by autograd. Rewards, Φ and move rules are worked out on the CPU, and moves the rules can never pick are not evaluated.
- **Play on the CPU, learn on the GPU, at the same time.** On the CPU the network's convolutions are computed as matrix multiplies: same weights and outputs, 15–20× faster than PyTorch's `Conv2d` on an M1 Pro.
- **Compiled engine.** `fast_game.py` plays about 2 million moves per second with the 16 games used in training, and 12 million with 4,096 games, on one core.

One update from the same weights, batch and noise gives the same result as the old code up to float rounding; `tests/reference.py` keeps the old formulas and the tests compare against them. One thing does differ: moves are chosen, and replay batches drawn, while the previous update is still running, so they use weights and priorities that are one update old. Random numbers are also drawn differently, so a seed does not reproduce a run made with the old code.

The remaining limit is the amount of learning per move: `batch_size / train_freq` = 32 samples. Changing it makes training much faster but may change how well the agent learns, so compare with `evaluate.py` first.

## What changed in v2

These fixes came out of a review of v1–v10:

- **Reward attached to the right afterstate.** V(x_t) used to be trained on the reward of the move that *produced* x_t, which x_t alone does not determine. Now it learns only what comes after, and moves are scored as r(s, a) + γ·V(x).
- **TD target follows the played policy.** The bootstrap move used to be the best of all legal moves, while play blocked DOWN and favoured UP/RIGHT. Both now use the same rules.
- **Rewards proportional to score.** The double-log reward made a 2048 merge worth about 2× a 4 merge. The default is now linear (`reward_mode="linear"`, `reward_scale=1/16`); `"log"` and the old `"loglog"` remain available.
- **LR schedule spans the run.** `lr_total_steps` is 1.5M (the length of the v10 run), not 250K.
- **Evaluation.** `evaluate.py`, plus noise-free evaluation at every checkpoint during training.
- **Runs are reproducible.** Each run directory stores `config.json`; each checkpoint stores the full config; game seeds are fixed; `wandb` is optional (`--wandb`).
- **Lookahead in the web app**, sharing one implementation (`policy.py`) with evaluation.
- **Web hardening.** Input validation (JSON 400s instead of 500s), sessions that expire after 30 idle minutes and are capped at 500, a production server (waitress), `weights_only=True` checkpoint loading, swipe controls.
- **Removed:** unused D4 symmetry augmentation (it also conflicted with the corner strategy), the Dueling Q-network path, the old `serve.py`/`viewer.html` viewer (use `web/app.py --checkpoint … --replays …`), and the duplicate copy of the code under `2048 Local Training/`.
- **Replays:** top-5 replays recorded during training used to contain only the first and last board; they now record every move.

The pre-fix code is the first commit in this repository.

## History (v1–v10)

Runs live in `runs/2048 DQN Agent v*/`. Training columns cover the last 500 training episodes, with exploration on. "Fresh games" is the last saved network playing new games with no exploration (500 games; 200 for v8 and v9), measured in December 2026. Versions 7–10 play with the move rules and earlier ones without, so compare across that line with care. Notes are given only where the run matches an entry in `web/data/training_history.json`.

| Run | Episodes | Training avg | Best | ≥1024 | ≥2048 | Fresh games | Notes |
|---|---|---|---|---|---|---|---|
| v1 | 30,376 | — | — | — | — | 11,117 ± 223 | Vanilla DQN, ε-greedy. Its saved stats are from a later 66-second, 500-game run that overwrote them |
| v2 | 26,007 | 7,563 | 27,172 | 25% | 0% | 9,568 ± 171 | Dueling, n-step, PER, shaping, GPU engine |
| v3 | 11,728 | 7,355 | 25,316 | 24% | 0% | 8,942 ± 172 | v2 with a wider network (1.59M parameters), still ε-greedy |
| v4 | 6,965 | 2,992 | 7,172 | 0% | 0% | 5,228 ± 97 | |
| v5 | 8,492 | 3,160 | 7,620 | 0% | 0% | 3,540 ± 76 | |
| v6 | 8,762 | 4,739 | 12,176 | 3% | 0% | 3,233 ± 94 | |
| v7 | 7,162 | 12,229 | 54,828 | 57% | 13% | 12,092 ± 340 | Afterstate V-network, NoisyNets and QR-DQN, all new in this version |
| v8 | 3,085 | — | — | — | — | 14,129 ± 616 | no stats saved |
| v9 | 3,867 | — | — | — | — | 16,513 ± 633 | no stats saved |
| v10 | 12,500 | 21,090 | 72,228 | 79% | 48% | 18,646 ± 509 | tuned; deployed |

The configs of v1–v9 were not saved, so these runs cannot be reproduced exactly.

## Configuration

Everything is in `config.py`. The settings most worth experimenting with:

| Field | Default | Meaning |
|---|---|---|
| `reward_mode`, `reward_scale` | `linear`, 1/16 | how merge points become reward |
| `gamma` | 0.995 | discount; games last 1,000–3,000 moves |
| `n_step_returns` | 5 | n-step TD |
| `block_down`, `move_bias_strength` | True, 2.0 | hand-written move rules |
| `shape_*_weight` | 1.0 / 0.5 / 0.5 | corner-strategy potential |
| `lr_schedule`, `lr_total_steps` | cosine, 1.5M | learning-rate decay |
| `num_episodes`, `max_moves` | 12,500, no limit | run length in games and in moves |
| `eval_games` | 30 | evaluation games per checkpoint |
| `value_target` | `afterstate` | `tile_chances` is the hint-free version (use a preset) |
| `learn_tiles`, `points_share` | True, 1.0 | hint-free version only: the two halves of the score |

`train.py` takes `--run-dir`, `--preset`, `--resume`, `--episodes`, `--moves`, `--seed`, `--device` and `--wandb`. `--resume` keeps the run's own settings and length unless `--episodes` or `--moves` is given.

## Web app

`python web/app.py` serves with waitress (falls back to Flask's server if waitress is missing; `--dev` forces it, reloads on changes and only accepts connections from this computer). Options: `--checkpoint`, `--replays`, `--depth 0|1`, `--port`. The same settings can come from `CHECKPOINT_PATH`, `REPLAY_DIR`, `AI_DEPTH` and `PORT`. It also runs under gunicorn (`cd web && gunicorn app:app --preload`), which is how the Replit deployment starts it.

It has three pages:

- `/` tells the story. The board at the top plays a recorded stretch of a real game, up to its first 2048 tile, then carries on live with moves from the server. The four small boards show each option and its score.
- `/play` is a game against the AI, one move each.
- `/how-it-works` is the long explanation.

Your name, email address and links to the code and your CV go in `web/data/site.json`. They appear in the header and footer; anything left blank is hidden. The weekend chart is drawn from `timeline` in `web/data/training_history.json`.

API: `POST /api/move {"board": 4×4}` (the move, the score of each option the move rules allow, and the predicted distribution for each), `POST /api/game/new`, `POST /api/game/move {"session_id", "human_action": 0–3}`, `POST /api/game/ai-move {"session_id"}`, `GET /api/replays`, `GET /api/replays/<file>`, `GET /api/training-history`, `GET /healthz`. Actions are 0 = up, 1 = right, 2 = down, 3 = left.

## Requirements

Python 3.10+, PyTorch 2.1+, NumPy, Flask 3, waitress; numba, tqdm and matplotlib for training and plots; pytest for tests. The web app does not need numba. Training uses Apple Silicon (MPS) or CUDA when available; inference runs on CPU.
