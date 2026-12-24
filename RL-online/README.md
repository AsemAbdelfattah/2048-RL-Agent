# 2048 RL Agent

A deep reinforcement learning agent for 2048, plus a web app that shows how it chooses its moves, lets you play against it from the same starting board, and explains how it learned.

The agent is a [relay](#relay) of seven neural networks that take turns, each playing its own stretch of the game. It averages about 377,000 points and makes the 32768 tile in about 30% of its games, without looking ahead. That is one training run; a smaller relay, trained three times, averages 330,000 points, and its runs [differ a lot](#three-runs-of-a-smaller-relay). It learned only from the game's points, without any advice on how to play.

It grew out of ten earlier versions from March 2026. The last of them, [version 10](#how-version-10-works), is still here as `checkpoint/model.pt`: one small network trained with DQN, prioritized replay and NoisyNets, helped by a bonus for keeping the biggest tile in the corner and by two hand-written move rules. A [hint-free version](#hint-free-version) without rewards came in between. It has not had a full training run.

## Results

The relay's results, with the comparison to published networks, are [in its own section](#relay). `python evaluate.py checkpoint/relay` plays new games with the networks the web app uses. 300 games with that player averaged 362,609 ± 10,049, with 32768 in 28.7%, in line with the longer tests there.

### Version 10

Measured with `evaluate.py` on seeded games with exploration noise off, using `checkpoint/model.pt`.

| Move selection | Games | Mean score | Median | Reaches 2048 | Reaches 4096 |
|---|---|---|---|---|---|
| Network + move rules (depth 0) | 500 | 18,646 ± 509 | 16,126 | 37% | 2% |
| Network only, no move rules | 500 | 8,491 ± 206 | 7,116 | 2% | 0% |
| Network + rules + one-ply lookahead (depth 1) | 120 | 30,847 ± 1,455 | 32,530 | 70% | 16% |

On the same 120 seeds, lookahead beat depth 0 by 12,545 ± 1,778 points per game and won 74% of the games. It costs about 3 ms per move on one M1 Pro CPU core.

Training-time numbers (like the old "avg ~17,000, 2048 in 28% of games") include exploration noise and are not comparable to these.

The training code has since been corrected (see [What changed](#what-changed-in-v2)); the version 10 weights predate that fix and are played with the matching legacy settings. A full-length run with the corrected code has not been done yet. In a short A/B (same seed, 500 episodes each, then 300 evaluation games), the corrected code scored 6,327 ± 231 and the original 6,278 ± 227, a paired difference of 50 ± 328: a tie at that length. The corrected code trains about 6% slower (285 vs 303 environment steps per second on an M1 Pro).

## Quick start

```bash
pip install -r requirements.txt
```

```bash
python web/app.py                                   # web app on http://localhost:5000
```

```bash
python evaluate.py checkpoint/relay --games 100     # test the relay on new games
```

```bash
python evaluate.py checkpoint/model.pt --games 200 --depth 1   # test version 10 with lookahead
```

```bash
python play.py                                      # watch the relay in the terminal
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
board_total.py   hint-free version: how big the sum of all tiles will get, its targets and loss
policy.py        greedy move selection for one network (depth 0 / 1-ply lookahead) or the relay, used by eval, replays, web
agent.py         replay buffer, n-step targets, TD update, checkpoints
mlx_learner.py   the hint-free version's update on Apple's GPU (optional, 2.4× faster)
published.py     the setup of Matsuzaki (2021) as a baseline, and the changes of "small" and "attention"
shared_corners.py  scores the training moves of "small" on Apple's GPU, each different part of a board only once
stretches.py     the relay: a network for each stretch of the game, trained from the last stretch to the first
train.py         training loop (writes runs/<name>/)
evaluate.py      seeded, noise-free evaluation
play.py          terminal viewer
replay.py        record replays for the web viewer
plot.py          training curves + per-checkpoint evaluation
web/             Flask app: app.py, inference.py, game_session.py, static/, templates/
checkpoint/      relay/ — the seven networks of the web app; model.pt — version 10
tests/           pytest suite
runs/            training runs (git-ignored; holds the historical v1–v10 runs)
```

## How version 10 works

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

`--preset hint-free` switches off every setting that tells the agent how to play: the corner potential, the UP-merge bonus, the DOWN block and the UP/RIGHT bias. It also has no rewards, not even the game's points. The code refuses to train this version with any of them on.

The agent only predicts how far a game will get, measured by the **board total**: the sum of all tiles. Merging leaves the total unchanged and every new tile adds 2 or 4, so lasting longer always counts, by the same amount at every stage. The network has one output for each of 177 marks between 32 and 65,536: the chance that the total ever reaches it. A move is scored by

```
score(s, a) = Σ_m P(total reaches mark m | x(s, a)) · (distance from the mark before m)  =  expected final total
```

- **No finishing line.** Reaching 2048 raises the total no more than any other stretch of play, and the marks go on far beyond it.
- **Nothing is discounted.** A mark that has been reached counts as certain, so the network only learns about later ones.
- **No random moves or noise once learning starts.** The random new tiles already show it different boards. Only the moves before the first update are random, because a new network has no opinion yet.

- **Every move is learned from once.** There is no replay memory. 1,024 games run side by side, and every 256 new moves are learned from and then forgotten.

The first full run kept the memory and went over each move about 32 times. It got worse after 400,000 moves: it expected ever longer games while its real ones got no longer. Short trainings from scratch, with one change each, pointed at the repetition (scores from 500 test games):

| Each move is learned from | Score after 500,000 moves | Later | Expected final total against the real one, at the end |
|---|---|---|---|
| about 32 times | 3,503 | 3,325 after 0.6 million | 798, really 570 |
| about 8 times | 6,150 | 5,940 after 0.8 million | 695, really 899, and rising while the score stood still |
| about once, learning rate 0.0005 | 2,231 | 5,340 after 1.6 million, still rising | 369, really 859 |

Learning once needs more moves, but without a memory the trainer plays about 30 times as many per second.

The rest is the same DQN: Double DQN, 5-step returns and a target network. The formulas are in `board_total.py`, and `tests/test_board_total.py` checks them against slow code written straight from the definitions.

These choices were compared on a stand-in: a small lookup-table learner on the real 4×4 game, 25 million moves each, then 1,000 test games. It is not the network, so it shows which ideas are sound, not how strong the network will get. Rows with two numbers are two separate runs.

| Stand-in learner | Reaches 2048 | Reaches 4096 |
|---|---|---|
| **Board total, no random moves** | 96%, 98% | 78%, 78% |
| Game points | 97%, 96% | 79%, 78% |
| Doublings of the board total (each doubling counts the same) | 78% | 1% |
| Number of tile sizes reached | 85% | 2% |
| Number of tile sizes plus a small share of points | 90% | 5% |
| Board total, 0.5% random moves | 94%, 94% | 38%, 40% |
| Board total, 2% random moves | 84%, 84% | 27%, 24% |

`hint-free-points` is the same setup scored by the game's points, for a fair comparison on the network. Both stop after 400 million moves instead of a number of games, because better players play longer games. For the hint-free version that is about 3 hours on an M1 Pro with MLX. If the results are still improving, `--resume --moves 600000000` carries on and spreads the learning-rate decay over the new length. Compare runs on the rates for 1024, 2048 and 4096; 256 says little, since a fixed order of moves reaches it in half of all games.

## Published baseline

`--preset published` rebuilds the setup of K. Matsuzaki, [Developing Value Networks for Game 2048 with Reinforcement Learning](https://doi.org/10.2197/ipsjjip.29.336) (2021), to have a known result to match: 2048 in 92.6% of games, 4096 in 77.4% and 8192 in 32.4% after 24 hours on an RTX 2080 Ti, about 67 million moves (experiment 1, "batch1K").

It is a plain recipe. One network with 2.9 million weights predicts the game points still to come, and the value of each chosen move is the target for the position before it. Every move is learned from once, in batches of 1,024, with a fixed learning rate. It gets no advice on how to play, but it does learn from the game's points, so it is a baseline and not the hint-free version.

Two things differ from the paper, or are not stated there: the moves of a batch come from 1,024 games side by side instead of 5, and the biases start out random like the other weights. `network_width` shrinks the network the way the paper does (0.75, 0.5 or 0.25). The code is in `published.py`; `tests/test_published.py` checks it against the paper's formula, its network sizes and PyTorch's own optimizer.

## Smaller network

`--preset small` changes that recipe so that a network with a quarter of the weights (730,241 instead of 2,902,273) learns more from each move. It still learns from the game's points and gets no advice on how to play. Each change is a setting in `config.py` that is off in the published setup:

- **Steady inputs** (`layer_norm`). The inputs of both hidden layers are brought to mean 0 and spread 1. The published recipe reached 4096 here, then collapsed from 28,539 to 481 points within three million moves; none of the training runs reported here has collapsed that way.
- **One view of the board** (`one_view`). Turned and mirrored boards are the same position, so the network always sees the same one of the eight.
- **Muon** (`optimizer`, `muon_rate`) for the weight matrices, with a learning rate that eases down over the run.
- **Averaged weights** (`average_decay`). Tests and saved networks use a running average of recent weights; practice uses the latest.
- **Restarts** (`restart_share`). Half of the games start over from the middle of their own last play, as in the paper's experiment 5, to practise late positions.

After about 67 million moves, averaged over five runs each, choosing moves without looking ahead:

| | Weights | Average score | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|
| `--preset small` | 730,241 | 118,294 ± 16,101 | 97.2% | 90.0% | 60.5% | 3.8% |
| Paper, with restarts (table 8) | 2,902,273 | 101,782 ± 7,811 | 94.1% | 78.7% | 46.3% | 4.8% |

± is the spread between runs. They differ a lot (106,496 to 145,756), so this shows that a quarter of the weights is enough to match the paper at this length, not that it does better. A run takes about 16 minutes on an M1 Pro. Three of the five were made with a test script that uses the same recipe, two with this preset. The paper lists the best of the last five snapshots of each run, on 300 games; here it is the final network, on 500 games.

The same recipe with the paper's full-size network (`--preset small --set network_width=1.0`, about 66 minutes) needs fewer moves for the same score:

| 2,902,273 weights | Moves | Average score | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|
| This recipe, three runs | 67 million | 154,910 ± 9,155 | 97.9% | 93.5% | 74.6% | 22.6% |
| Paper, best run after 24 h (table 10) | about 67 million | 123,160 | 95.9% | 86.8% | 57.1% | 10.8% |
| Paper, best run after 48 h | about 140 million | 130,239 | 95.6% | 85.0% | 61.8% | 15.9% |
| Paper, best run after 72 h | about 210 million | 165,093 | 96.3% | 90.3% | 71.4% | 28.2% |

The three runs scored 161,145, 159,186 and 144,400. The paper averaged 114,108 over its five runs after 24 hours. It also started some games with big tiles on the board, which these runs do not. Its moves are worked out from its 700 million in 240 hours.

Neither network matches the paper's longest training: 228,100 on average after about 630 million moves, with the large network and some games started from big tiles. Later work by the same group goes further with a network of 2.93 million weights: 248,575 after 1,800 million moves, 337,168 after another 250 million with exact averages over the next tile ([Wang and Matsuzaki, 2026](https://doi.org/10.1109/TG.2025.3606517)), and 364,083 with a further stage of 2,500 million moves ([Wang, 2025](https://doi.org/10.32149/0002000372)). These are their best checkpoints, each averaged over four runs. Training the small network for 215 million moves stopped improving at about 135,000.

### Attention

`--preset attention` keeps the recipe and replaces the network with a smaller one of 303,889 weights, about a tenth of the paper's. Each of the 16 cells is described by a learned list of numbers for its tile and one for its place. In two rounds every cell then looks at all the others and takes in what matters to it, before two ordinary layers give the value. All cells share the same tile descriptions; without that, short tests scored nearly 30% lower.

The first full run, 67 million moves in 99 minutes, averaged 143,415 over 500 games: 2048 in 96.4%, 4096 in 89.6%, 8192 in 68.4% and 16384 in 17.8%. That is one run, and runs differ a lot (see above), so it is not yet a result to compare with the averages. The code is checked in `tests/test_attention.py`.

### Averaging over the next tile

`--set full_width=True` changes the target of every position. It becomes the exact average over every tile that could come next, as in Wang and Matsuzaki's refining stage, instead of depending on the one tile that did come. Each move takes about 1.5 times as long to learn from. The code is checked in `tests/test_full_width.py`.

Its effect was measured by continuing the full-size network (161,145 on average after 67M moves) for 30M more moves, once with it and once without. Both runs had the same starting weights, saved games, learning rate and number of moves. Averages over 1,000 games without lookahead:

| | Average | 8192 | 16384 | 32768 |
|---|---|---|---|---|
| Without full-width | 165,139 ± 2,580 | 77% | 27% | 0% |
| With full-width | 247,595 ± 3,157 | 91% | 60% | 0% |

A separate checker with its own copy of the rules gave the second network 242,213 ± 5,843 over 300 games. This is one pair of runs from one starting network. The published best with the same number of weights is still well ahead: 337,168 after 2,250M moves, with 32768 in 20% of games.

### Resuming and settings

Checkpoints of these runs also hold the games in progress (`games.npz`). Without them a resumed run starts all its games together, practises early positions only and forgets the late ones: 8192 fell from 50% of games to 1%. Checkpoints saved without that file get a warm-up instead, 10,000 moves per game without learning.

`--set NAME=VALUE` changes any setting of a new run, for example `--preset small --set network_width=0.25`. The code is checked in `tests/test_small.py`.

## Relay

`stretches.py` makes 32768 in about 30% of games. The best single network here made it once in 2,000. The relay plays without looking ahead, learns only from the game's points, and gets no advice on how to play.

Every move adds a 2 or a 4 and merging changes no sum, so the sum of all tiles rises by exactly 2 or 4 per move, whatever the agent does. That makes it a clock. The relay cuts the game at six of its readings and trains one network for each stretch. The networks are trained **from the last stretch to the first**: the games of a stretch stop at its end, and the finished, frozen network of the next stretch says what the boards there are worth, averaged exactly over every tile that could come. Practice starts from the opening or from boards the agent reached by itself in earlier games.

The full-size network above lost most of its games in the moves before a big merge, when the board is full of large tiles, and hardly any just after one. So the cuts sit a little after the big merges. They were chosen by hand from where the games ended: 4,224, 8,448, 16,640, 24,832, 28,928 and 33,024.

Averages over new games from the opening, without lookahead:

| | Weights | Moves of training | Games | Average | 16384 | 32768 |
|---|---|---|---|---|---|---|
| One network (full-width, above) | 2.9M | 97M | 1,500 | 247,632 ± 2,608 | 60% | 0% |
| The same network with more practice | 2.9M | 357M | 2,000 | 300,792 ± 2,261 | 78% | 0.05% |
| Relay of four, average of three training runs | 5.1M | 357M | 6,000 | 330,113 ± 15,028 | 75% | 17.3% |
| Relay of six, first round | 10.9M | 387M | 2,000 | 337,038 ± 3,804 | 72% | 22.8% |
| Relay of six, second round | 10.9M | 587M | 2,000 | 371,328 ± 3,801 | 79% | 29.5% |
| **Relay of seven** | 13.8M | 617M | 2,000 | **377,299 ± 3,731** | 80% | **30.0%** |
| [Wang and Matsuzaki, 2026](https://doi.org/10.1109/TG.2025.3606517) | 2.93M | 2,250M | 300 | 337,168 | 74% | 19.7% |
| [Wang, 2025](https://doi.org/10.32149/0002000372) | 2.93M | up to 4,750M | 300 | 364,083 | 78% | 23.3% |
| [Guei, Chen and Wu, 2021](https://arxiv.org/abs/2111.11090): three stages of lookup tables | about 400M | over 200M games | 1,000,000 | 412,492 ± 3,666 | 85% | 33.6% |

The last row is the closest published player to the relay. It also gives each stage of the game its own values and picks its moves without lookahead ("1-ply" in the paper, Table VIII), but it stores the values in lookup tables, and its stages were trained from the first to the last, starting at the first 16384 and at 16384 with 8192. It scores 35,000 points more than the relay, with about 30 times the weights. So the relay is not the best 2048 player without lookahead; the comparison with Wang is the one between neural networks. The paper gives 268.4M weights for two stages, and the figure for three is worked out from that. Its ± is a 95% interval over five trained networks.

The second row checks how much of this is only practice. The relay of the second round had 490M moves on top of the first row, two thirds of them with half-size networks. The single network got about the same computing time, 260M more full-size moves. It gained 53,000 points and makes 16384 as often as that relay, but almost never 32768, and stays 70,000 points behind. So practice alone does not explain the relay's lead. How much of it comes from having more weights was not measured.

A separate checker with its own copy of the rules played the relays again on other games: 600 for the six of the second round, 380,130 ± 6,903 with 32768 in 30.7%, and 600 for the seven, 367,618 ± 6,715 with 32768 in 27.5%. All 3,100 games of the seven together, with the 500 mentioned below, average 376,625 ± 2,979, with 32768 in 29.8%.

What to keep in mind:

- **One run.** The relay of seven was trained once. The three runs of the smaller relay below differ by up to 51,000 points, so a second run of the seven could end far from 377,299. ± is the error from the number of games only, except for the relay of four, where it is the standard error over the three runs. The papers' numbers are the best of many checkpoints, each averaged over four runs with 75 games per run. Those runs differ a lot: by a standard deviation of 35,718 around the 364,083. So the relay's lead over that number is smaller than what separates one run from another.
- **More weights, fewer moves.** Only one network plays at a time, but together they have almost five times the weights of the published network.
- **Not counted:** games played to collect starting boards or to test, and 150 million moves of experiments that were dropped.
- The networks were trained with test scripts that take the same steps as `stretches.py`; playing the seven with `stretches.py` gave 384,734 ± 7,296 over 500 other games, with 32768 in 31.6%. The trained networks are in `checkpoint/relay` (55 MB), without the optimizer's memory. Over 201,113 boards from real games, the web app's player chose the same move as the tested one on all but 22, where the two moves were worth the same to within 0.1 points.

### Three runs of a smaller relay

To see how much a relay depends on chance, a smaller one was trained from scratch with three seeds: a full-size network up to a total of 24,832, then half-size networks from 24,832, 28,928 and 33,024. Together they have 5,092,996 weights. Every seed got the same 357 million moves in the same order, as many as the single network with more practice. The recipe was fixed before the first seed began, and no step was repeated because of its score.

| Seed | Average of 2,000 games | 16384 | 32768 | Separate checker, 304 games |
|---|---|---|---|---|
| 11 | 353,466 ± 3,595 | 76.5% | 26.6% | 349,749 ± 9,386 |
| 12 | 334,823 ± 3,413 | 74.6% | 21.4% | 324,922 ± 8,875 |
| 13 | 302,050 ± 2,563 | 73.9% | 3.9% | 301,585 ± 7,263 |
| **Average** | **330,113 ± 15,028** | 75.0% | 17.3% | 325,419 |

- **Not above the published network.** The average is 7,000 points below the 337,168 of Wang and Matsuzaki, less than its standard error, with a sixth of their moves and 1.7 times their weights.
- **Against the single network** with equal practice (300,792, one run) the average is 29,000 points higher, about two standard errors, and the third seed is only level with it. All three make 32768 far more often: 78 times or more in 2,000 games, against once.
- **Why the third seed fell behind.** The network for the stretch from 24,832 on is trained from scratch and learns rather suddenly to get past a total of 33,024. That came after about 24 million moves with seed 11 and 29 million with seed 12. With seed 13 only 2% of its games got through when its 45 million moves were used up, against 31% and 28%, and the networks trained after it built on that. The relay of six gave this part of the game 120 million moves. Whether more practice there would have saved the third seed was not tested.

A game can be lost on the very move that crosses a cut. The three runs left such boards out of the practice; `stretches.py train` stops with an error when it is given one.

### Earlier work and use

Networks for separate stages, starting boards from the agent's own games ([Yeh et al., 2016](https://arxiv.org/abs/1606.07374); [Jaśkowski, 2016](https://arxiv.org/abs/1604.05085)) and exact averages over the next tile (Wang and Matsuzaki) are earlier work. Kaneko and Yamashita [solved the 4×3 board exactly](https://arxiv.org/abs/2510.04580) by going backwards through the same clock, without learning. A [student project](https://github.com/ErinP123/MultiStageTD2048) trained two stages of lookup tables from last to first, with the later one frozen. To our knowledge, these are the first neural networks for 2048 trained in that order, each one learning at its end from the frozen network of the next.

```bash
python stretches.py collect --networks A.pt --cuts --at 24832 --games 2000 --out late.npz
python stretches.py train --run-dir runs/late --starts late.npz --end 33024 --moves 60000000
python stretches.py play --networks A.pt runs/late/stretch.pt --cuts 24832 --games 1000
python stretches.py export --networks A.pt runs/late/stretch.pt --cuts 24832 --out checkpoint/relay
```

`export` writes the folder that the web app, `evaluate.py` and `play.py` read.

The code is checked in `tests/test_stretches.py`.

## Training speed

Training runs at about 480 moves per second on an M1 Pro, against about 205 before (same settings, timed back to back on a throwaway network). With a replay memory the hint-free version reaches about 1,080 with MLX, against 440 without; learning from every move once, it reaches about 39,000. The learning step was 81% of the time and the game engine 8%, so most of the gain comes from learning:

- **Fewer GPU calls per update.** All weights live in one buffer, so clipping, Adam and the target update handle one tensor. The quantile-loss gradient is written out instead of traced by autograd. Rewards, Φ and move rules are worked out on the CPU, and moves the rules can never pick are not evaluated.
- **Play on the CPU, learn on the GPU, at the same time.** On the CPU the network's convolutions are computed as matrix multiplies: same weights and outputs, 15–20× faster than PyTorch's `Conv2d` on an M1 Pro.
- **MLX for the hint-free version.** More than half of each PyTorch update on Apple's GPU is the cost of handing over many small jobs. `mlx_learner.py` compiles the whole update into one, which takes 7 ms instead of 17. It is used when the `mlx` package is installed (`--device mps` forces PyTorch), gives the same update up to rounding, and shares its checkpoints with the PyTorch version, so `--resume` works across both.
- **Shared corners for `--preset small`.** Its network looks at a board as four 3×3 corners, and the boards that can follow 1,024 games share most of theirs. `shared_corners.py` works out each different corner once and answers with one pass what took two: the move to play, and the average over the next tile. Muon's step also takes a shorter route to the same result (`gram_direction` in `published.py`). Full-size network with full-width: 18,000 moves per second instead of 8,200; without full-width 27,000 instead of 18,900. The 730,241-weight network: 59,600 instead of 27,200, and 84,900 instead of 66,900. In 40 updates from trained networks, playing the same games as the old code, no target differed by more than 0.15 points. It needs MLX and is chosen automatically; other settings keep the plain way. `tests/test_shared_corners.py` compares the two.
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
- **Lookahead** (`--depth 1`), with one implementation (`policy.py`) for evaluation and the web app.
- **Web hardening.** Input validation (JSON 400s instead of 500s), sessions that expire after 30 idle minutes and are capped at 500, a production server (waitress), `weights_only=True` checkpoint loading, swipe controls.
- **Removed:** unused D4 symmetry augmentation (it also conflicted with the corner strategy), the Dueling Q-network path, the old `serve.py`/`viewer.html` viewer (use `web/app.py --checkpoint … --replays …`), and the duplicate copy of the code under `2048 Local Training/`.
- **Replays:** training no longer records its five best games; it keeps one replay every `replay_freq` games, and `replay.py` records more from any checkpoint.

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
| v10 | 12,500 | 21,090 | 72,228 | 79% | 48% | 18,646 ± 509 | tuned; `checkpoint/model.pt` |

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
| `eval_games` | 500 | evaluation games per checkpoint, played all at once (about 25 seconds for a v10-strength player) |
| `value_target` | `afterstate` | `board_total` is the hint-free version (use a preset) |

`train.py` takes `--run-dir`, `--preset`, `--resume`, `--episodes`, `--moves`, `--seed`, `--device` and `--wandb`. `--resume` keeps the run's own settings and length unless `--episodes` or `--moves` is given, and carries on with the replay memory saved next to the latest checkpoint (`memory.npz`, 8 MB).

## Web app

`python web/app.py` serves with waitress (falls back to Flask's server if waitress is missing; `--dev` forces it, reloads on changes and only accepts connections from this computer). It plays with the relay in `checkpoint/relay`, without lookahead; `--checkpoint checkpoint/model.pt --depth 1` brings back version 10. Other options: `--replays`, `--port`. The same settings can come from `CHECKPOINT_PATH`, `REPLAY_DIR`, `AI_DEPTH` and `PORT`. It also runs under gunicorn (`cd web && gunicorn app:app --preload`), which is how the Replit deployment starts it.

It is one page, `web/templates/index.html`:

- The board at the top plays a recorded stretch of a real game, up to its 32768 tile, then carries on live with moves from the server. The four small boards show each option and how many fewer points it is expected to bring.
- Below it is a game against the AI, one move each. The arrow keys and swipes play only after Start is pressed, and go back to scrolling the page on Esc or once the boards are out of sight.
- The rest is the relay, its results, how the networks learn and the limits. Longer explanations open where they belong.

The old addresses `/play` and `/how-it-works` lead to their sections.

Your name, email address and links to the code on GitHub and to your CV go in `web/data/site.json`. They appear in the header and footer; anything left blank is hidden. The chart of the seven networks is drawn from `relay` in `web/data/training_history.json`. The same file keeps the record of the ten versions from March, which the page leaves out.

API: `POST /api/move {"board": 4×4}` (the move, the points expected from each option, and which network is playing; for a single network such as version 10, the predicted distribution of each option instead), `POST /api/game/new`, `POST /api/game/move {"session_id", "human_action": 0–3}`, `POST /api/game/ai-move {"session_id"}`, `GET /api/replays`, `GET /api/replays/<file>`, `GET /api/training-history`, `GET /healthz`. Actions are 0 = up, 1 = right, 2 = down, 3 = left.

## Requirements

Python 3.10+, PyTorch 2.1+, NumPy, Flask 3, waitress; numba, tqdm and matplotlib for training and plots; pytest for tests. The web app does not need numba. Training uses Apple Silicon (MPS, or MLX for the hint-free version) or CUDA when available; inference runs on CPU.
