# 2048 DQN Agent

A deep reinforcement learning agent that learns to play the game 2048 from scratch, built iteratively from a simple DQN to a state-of-the-art architecture combining **Afterstate Value Learning**, **Quantile Regression DQN**, and **NoisyNets**. Built with PyTorch, optimized for Apple Silicon (MPS) and NVIDIA GPUs, and includes a web-based viewer with smooth tile animations.

> **Current best**: Avg score ~17,000 with best ~55,000 at 6,500 episodes. Hits 2048 in **28%+ of games** and achieved **4096** at episode 5,989.

---

## Table of Contents

- [Quick Start](#quick-start)
- [The Journey: From Vanilla DQN to State of the Art](#the-journey-from-vanilla-dqn-to-state-of-the-art)
  - [Version 1: Vanilla DQN](#version-1-vanilla-dqn)
  - [Version 2: Solid Foundations](#version-2-solid-foundations)
  - [Version 3: NoisyNets + QR-DQN](#version-3-noisynets--qr-dqn)
  - [Version 4: Afterstate Value Learning](#version-4-afterstate-value-learning-current)
- [Architecture Overview](#architecture-overview)
  - [What Makes It Work](#what-makes-it-work)
  - [The Full Stack](#the-full-stack)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
  - [The Game](#the-game)
  - [State Encoding](#state-encoding)
  - [Afterstate Value Learning](#afterstate-value-learning)
  - [Neural Network](#neural-network)
  - [QR-DQN: Distributional RL](#qr-dqn-distributional-rl)
  - [NoisyNets: Learned Exploration](#noisynets-learned-exploration)
  - [Reward Shaping](#reward-shaping)
  - [Training Pipeline](#training-pipeline)
- [Configuration](#configuration)
- [Commands](#commands)
  - [Training](#training)
  - [Watching the Agent Play](#watching-the-agent-play)
  - [Plotting Training Curves](#plotting-training-curves)
  - [Generating Replays](#generating-replays)
  - [Web Viewer](#web-viewer)
- [File Reference](#file-reference)
- [Performance Optimizations](#performance-optimizations)
- [Requirements](#requirements)

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the agent (Ctrl+C to stop — checkpoint saved automatically)
python train.py

# 3. Watch it play in the terminal
python play.py

# 4. Or launch the web viewer
python serve.py
```

---

## The Journey: From Vanilla DQN to State of the Art

This project was built iteratively, with each version addressing specific weaknesses discovered during training. Here's the full evolution:

### Version 1: Vanilla DQN

The starting point — a textbook DQN implementation to get something working.

**Architecture:**
- Simple CNN: 2 conv layers (2×2 kernels) → flatten → 2 FC layers → 4 Q-values
- ~206K parameters
- One-hot encoded boards (16 channels × 4×4)

**Techniques:**
- ε-greedy exploration (ε: 1.0 → 0.01 over 100K steps)
- Experience replay (500K buffer, uniform sampling)
- Target network (hard copy every 1,000 steps)
- Double DQN (online picks, target evaluates)
- Illegal move masking (Q = −∞ for invalid moves)
- Reward scaling: `log₂(reward + 1)`
- 8 parallel environments

**Results:** Could reach 256 and occasionally 512, but plateau'd quickly. ε-greedy was wasting exploration on states where the agent already knew what to do, while under-exploring novel late-game boards.

### Version 2: Solid Foundations

Addressed the vanilla DQN's inability to learn long-term strategies by adding temporal depth and training stability improvements.

**New techniques:**
- **Dueling architecture** — Separated V(s) and A(s,a) streams. The network learns "how good is this board?" independently from "which action is relatively better?" This helps when many actions have similar value.
- **N-step returns** (n=5) — Instead of 1-step TD (`r + γ·V(s')`), accumulated 5 steps: `r₁ + γr₂ + γ²r₃ + γ³r₄ + γ⁴r₅ + γ⁵V(s₅)`. Propagates reward information 5× faster — the agent learns sooner that *setting up* a merge is valuable.
- **Prioritized Experience Replay (PER)** — Samples transitions proportional to their TD error. Surprising transitions (where the agent's prediction was far off) get replayed more often. Uses a SumTree for O(log n) proportional sampling.
- **Soft target updates** (Polyak averaging, τ=0.003) — Instead of hard-copying every 1,000 steps, continuously blends: `θ_target ← τ·θ_online + (1−τ)·θ_target`. Smoother, more stable learning.
- **Polynomial LR decay** (concave, power=2) — LR decays from 1e-4 to 2e-5 following `(1 − t/T)²`. The concave curve drops quickly to the refinement zone (6.5e-5 by 25% of training) then spends 75% of training at low LR for precise weight adjustments. This suits RL where the core strategy is learned early and the remaining gains come from fine-tuning.
- **3-layer CNN** with LayerNorm — Added a 3rd conv layer with padding=1 (4→3→2→3 spatial dims), plus LayerNorm for training stability. Increased spatial features from 512 to 1152.
- **Reward shaping** (potential-based) — Bonus for keeping large tiles in the top-right corner with monotonically ordered top row. Doesn't change the optimal policy but dramatically accelerates discovery of the "snake" strategy.
- **Board symmetry augmentation** (D4 group) — The 4×4 board has 8 symmetries (4 rotations × 2 reflections). A random symmetry is applied to each sampled transition during training, giving 8× data diversity for free.
- **Directional bias** — Q-value bonus for UP/RIGHT actions to encourage building toward the top-right corner. DOWN is blocked unless it's the only legal move.
- **GPU vectorized game engine** (`gpu_game.py`) — All N environments run entirely on GPU using precomputed lookup tables. Each row of 4 cells packs into a 16-bit integer; a single table lookup performs the slide-and-merge. Zero Python loops in the hot path.

**Architecture:** ~802K parameters (Dueling: V stream + A stream, 128 filters, FC 128→64)

**Results:** Consistent 256–512 tiles, occasional 1024. Much more stable training but still limited by ε-greedy exploration and point-estimate Q-values.

### Version 3: NoisyNets + QR-DQN

Replaced the two weakest links: exploration strategy and value representation.

**NoisyNets** (Fortunato et al., 2018):
- All FC layers replaced with `NoisyLinear` — weights are `μ + σ·ε` where σ is *learned* and ε is sampled fresh each forward pass
- Factorized Gaussian noise: uses p+q noise variables instead of p×q (memory efficient)
- *State-dependent exploration*: the network explores more in unfamiliar states (σ stays large) and exploits in well-known states (gradients shrink σ)
- ε-greedy completely disabled — NoisyNets IS the exploration mechanism
- In `eval()` mode, noise is zeroed out for deterministic inference

**QR-DQN** (Dabney et al., 2018):
- Instead of learning E[Q(s,a)] (one number), learns 51 quantiles of the full return distribution
- Each quantile targets a different part of the distribution (10th percentile, median, 90th percentile, etc.)
- Captures multi-modal outcomes common in 2048 (e.g., "50% chance of building to 1024, 50% chance of collapse")
- Quantile Huber loss with asymmetric weighting: `|τ - 𝟙(δ<0)| · Huber(δ)`
- Richer gradient signal — rare but important transitions get proper credit

**Key design decisions:**
- Target net stays in `train()` mode with NoisyNets (noise active for target values, per the paper)
- `reset_noise()` called once per `train_step()` for consistent noise within a step
- Action selection: mean over quantiles for greedy policy (risk-neutral)
- 51 quantiles (paper default) — the `(batch, 51, 51)` pairwise tensor in the loss is only ~2.6MB at batch_size=256

**Architecture:** ~802K parameters (same Dueling shape, but NoisyLinear layers and quantile outputs)

**Results:** Noticeable improvement in exploration quality. The agent stopped wasting time randomly pressing buttons on boards where it already knew the answer, while actively probing uncertain late-game positions.

### Version 4: Afterstate Value Learning (Current)

The breakthrough — a fundamental change in *what* the network learns.

**The key insight:** In 2048, randomness comes *only* from tile spawns. The player's move is deterministic — given a board and an action, the resulting board (before the random tile) is perfectly predictable. This intermediate board is called the **afterstate**.

Instead of learning Q(state, action) → "how good is taking this action from this state?", the network learns V(afterstate) → "how good is this board position after my move, before the random tile?"

**Why this is better:**
1. **Generalization** — Multiple (state, action) pairs can produce the same afterstate. Sliding right-then-down vs down-then-right might reach the same board. The V-network learns one value for both instead of separate Q-values.
2. **Factored randomness** — By evaluating the board *after* the deterministic move but *before* the random tile, the network doesn't have to learn to "see through" tile spawn randomness. It learns a clean deterministic function.
3. **No Dueling needed** — Action selection is done externally by computing all 4 afterstates and picking the best V-value. The advantage stream is unnecessary, cutting parameters by 42%.
4. **Cleaner training signal** — The Bellman target only has to account for tile spawn randomness (which the expectation handles naturally), not the combined action + spawn randomness.

**Implementation details:**
- Afterstates computed on-the-fly during `train_step()` using GPU lookup tables (same precomputed slide tables from `gpu_game.py`)
- Replay buffer stores raw (state, action, reward, next_state, done) — no format change needed
- For action selection: all 4 afterstates are batched (N×4 boards) and forwarded through the V-network in a single pass
- Double DQN: online net picks best action via `argmax(mean(V_online(afterstate)))`, target net evaluates `V_target(selected_afterstate)`
- Standalone `compute_afterstates()` function extracted from the game engine for use in both training and action selection

**Architecture:** ~463K parameters (single V stream, no advantage stream)
- 58% of the Dueling model's parameters
- Same conv backbone: 3 × Conv2d(128) with LayerNorm
- Value stream: NoisyLinear 1152 → 128 → 64 → 51 quantiles

**Results:** Dramatically faster convergence. Hits 2048 tile within <1,000 episodes. By 6,500 episodes: avg score ~17,000, best ~55,000, 2048 rate above 28%, and first **4096 tile** at episode 5,989 (score 54,828). This architecture completely outclassed all previous versions.

---

## Architecture Overview

### What Makes It Work

The current agent combines seven enhancements beyond vanilla DQN, each addressing a specific weakness:

| Problem | Solution | Paper |
|---------|----------|-------|
| Wasteful exploration (random actions everywhere) | **NoisyNets** — learned, state-dependent exploration | Fortunato et al., 2018 |
| Scalar Q-values lose distributional info | **QR-DQN** — 51 quantiles of the return distribution | Dabney et al., 2018 |
| Q(s,a) doesn't generalize across equivalent states | **Afterstate V-learning** — V(board after move) | Tesauro, 1995 |
| 1-step TD is slow to propagate rewards | **N-step returns** (n=5) — 5-step reward accumulation | Sutton, 1988 |
| Uniform replay wastes time on boring transitions | **Prioritized Experience Replay** — sample by TD error | Schaul et al., 2016 |
| Q-value overestimation from single network | **Double DQN** — online picks, target evaluates | van Hasselt et al., 2016 |
| Hard to discover spatial strategies | **Reward shaping** — potential-based corner/ordering bonus | Ng et al., 1999 |

### The Full Stack

```
┌─────────────────────────────────────────────────────────┐
│                    Action Selection                      │
│                                                         │
│  Board → compute 4 afterstates → encode → V-network    │
│  → mean over 51 quantiles → mask illegal → argmax      │
│                                                         │
│  Exploration: NoisyLinear weights (σ·ε perturbation)    │
├─────────────────────────────────────────────────────────┤
│                    V-Network (463K params)               │
│                                                         │
│  Input: (batch, 16, 4, 4) one-hot encoded afterstate   │
│  Conv2d 16→128 k=2  → LayerNorm → ReLU   (3×3)       │
│  Conv2d 128→128 k=2 → LayerNorm → ReLU   (2×2)       │
│  Conv2d 128→128 k=2 pad=1 → LayerNorm → ReLU  (3×3)  │
│  Flatten (1152) → NoisyLinear 128 → 64 → 51 quantiles │
├─────────────────────────────────────────────────────────┤
│                    Training                              │
│                                                         │
│  PER buffer (250K) → sample batch → D4 symmetry aug    │
│  Compute afterstates via GPU lookup tables              │
│  Quantile Huber loss with IS weights                    │
│  Adam + polynomial LR decay (power=2) + AMP (FP16)      │
│  Soft Polyak target updates (τ=0.003)                  │
├─────────────────────────────────────────────────────────┤
│                    Environment                           │
│                                                         │
│  16 parallel GPU games (precomputed slide tables)       │
│  Log2 board representation (4 bits per cell)            │
│  Cached afterstates across iterations                   │
│  Reward shaping: Φ(s') - Φ(s) for corner strategy     │
└─────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
2048-dqn/
├── config.py        # All hyperparameters in one dataclass
├── game.py          # Pure 2048 game engine (no ML deps, Gym-style API)
├── gpu_game.py      # Vectorized GPU game engine with precomputed lookup tables
├── model.py         # CNN architecture, NoisyLinear, board encoding functions
├── agent.py         # DQN agent: PER, N-step, action selection, training
├── train.py         # Main training loop with parallel GPU environments
├── play.py          # Terminal visualization with ANSI colors
├── plot.py          # Matplotlib training curves (4-panel)
├── replay.py        # Record game replays as JSON
├── serve.py         # HTTP server for web viewer + /api/move endpoint
├── viewer.html      # Web UI: replay browser + interactive play mode
├── requirements.txt # Python dependencies
├── checkpoints/     # Saved model weights (created during training)
├── replays/         # Recorded game replays (created during training)
└── training_stats.json  # Scores, losses, per episode
```

---

## How It Works

### The Game

2048 is a 4×4 grid where tiles slide in one of four directions (up, right, down, left). When two tiles of the same value collide, they merge into one tile with double the value. After each move, a new tile (2 with 90% probability, 4 with 10%) spawns on a random empty cell. The game ends when no legal moves remain.

```python
env = Game2048()
board = env.reset()                        # Start a new game
board, reward, done, info = env.step(2)    # Take action (0=up, 1=right, 2=down, 3=left)
```

The game engine (`game.py`) uses rotation to unify all four directions — every move becomes a left-slide on a rotated board, applied row-by-row with pure Python on 4-element lists. The GPU engine (`gpu_game.py`) takes this further by precomputing all 65,536 possible row outcomes into lookup tables, allowing all N environments to be stepped simultaneously with zero Python loops.

### State Encoding

Raw tile values span 4 orders of magnitude (2 → 32,768), which neural networks struggle with. The board is converted to a **one-hot channel representation**:

```
Channel 0  → binary mask: cell == 0    (empty)
Channel 1  → binary mask: cell == 2
Channel 2  → binary mask: cell == 4
...
Channel 15 → binary mask: cell == 32768
```

This produces a `(16, 4, 4)` tensor. Every tile value is on equal footing, and the CNN learns spatial patterns *per tile value* — "where are the 512s relative to the 1024s?"

Three encoding paths exist for different contexts:
- **CPU single board** (`encode_board`) — Python loops, used by `play.py`
- **CPU batch** (`encode_boards_batch_fast`) — NumPy vectorized with lookup table, used during replay buffer sampling
- **GPU batch** (`encode_boards_gpu_log2`) — `scatter_` on log2 boards, zero CPU-GPU transfer, used in training hot path

### Afterstate Value Learning

The core architectural innovation. In 2048, a player's move has two phases:

1. **Deterministic slide/merge** — Given the board and action, the result is perfectly predictable
2. **Random tile spawn** — A 2 (90%) or 4 (10%) appears on a random empty cell

The **afterstate** is the board after step 1 but before step 2. Instead of learning Q(state, action), the network learns V(afterstate):

```
Traditional:     Board + Action  →  Q-network  →  Q(s, a)
Afterstate:      Board + Action  →  Slide/Merge  →  Afterstate  →  V-network  →  V(afterstate)
```

**Why this works better:** Multiple (state, action) combinations can produce the same afterstate. Sliding right-then-down vs down-then-right might yield the same board. The network learns one value instead of redundant Q-values. It also doesn't need to learn to average over tile spawn randomness — the Bellman backup handles that naturally.

During action selection, all 4 afterstates are computed using GPU lookup tables, batch-encoded, and forwarded through the V-network in a single pass:

```python
# Compute all 4 afterstates: (N, 4, 4, 4)
afterstates = compute_afterstates(boards, slide_table, score_table)
# Reshape to (N*4, 4, 4), encode, forward → (N*4, 51) quantiles
# Reshape to (N, 4), take mean over quantiles → (N, 4) values per action
# Mask illegal actions → argmax → best action per environment
```

### Neural Network

The V-network is a compact CNN with 463,590 parameters:

```
Input:  (batch, 16, 4, 4)       one-hot encoded afterstate

Conv2d  16→128, k=2             (batch, 128, 3, 3) + LayerNorm + ReLU
Conv2d 128→128, k=2             (batch, 128, 2, 2) + LayerNorm + ReLU
Conv2d 128→128, k=2, pad=1      (batch, 128, 3, 3) + LayerNorm + ReLU

Flatten                          (batch, 1152)

NoisyLinear 1152 → 128 → ReLU
NoisyLinear  128 →  64 → ReLU
NoisyLinear   64 →  51          51 quantiles of V(afterstate)
```

The 2×2 convolution kernels are a natural fit for the 4×4 grid — they look at every pair of adjacent cells, which is exactly where merges happen. Three layers with LayerNorm give the network enough depth to recognize complex spatial patterns while maintaining training stability.

### QR-DQN: Distributional RL

Instead of learning a single expected value E[V], the network outputs 51 quantiles of the full return distribution. Each quantile targets a specific percentile:

```
τ̂ᵢ = (2i + 1) / (2 × 51)    for i = 0, 1, ..., 50

τ̂₀ = 0.0098  (≈1st percentile)
τ̂₂₅ = 0.5    (median)
τ̂₅₀ = 0.9902 (≈99th percentile)
```

The loss is the **quantile Huber loss** — a pairwise comparison between predicted and target quantiles with asymmetric weighting:

```
For each pair (i, j):
    δ = target_quantile_j - predicted_quantile_i
    huber = smooth_L1(δ, κ=1.0)
    weight = |τᵢ - 𝟙(δ < 0)|
    loss += weight × huber
```

This captures multi-modal outcomes that a single expected value collapses. In 2048, a board might have a 60% chance of reaching 1024 and a 40% chance of collapsing — the quantile distribution preserves both modes and provides richer gradient signals.

For action selection, quantiles are averaged: `V(afterstate) = mean(quantiles)`.

### NoisyNets: Learned Exploration

All fully-connected layers use `NoisyLinear` instead of `nn.Linear`. Each weight is decomposed into a learnable mean (μ) and a learnable noise magnitude (σ):

```
w = μ + σ · ε      where ε ~ f(x) = sgn(x)·√|x|   (factorized Gaussian)
```

**Factorized noise** uses p + q noise variables for a (p × q) weight matrix (via outer product), instead of p × q independent samples. This is memory-efficient while still providing effective exploration.

The key property is **state-dependent exploration**: in unfamiliar states where the network's predictions are poor, gradients don't shrink σ, so noise stays large and the network explores more. In well-understood states, gradients push σ toward zero, reducing noise and letting the network exploit its knowledge.

This completely replaces ε-greedy — no more uniform random actions. In `eval()` mode, noise is zeroed out for deterministic inference.

### Reward Shaping

Beyond the raw merge score, the agent receives a potential-based shaping bonus `Φ(s') − Φ(s)` that encourages the "snake" strategy without changing the optimal policy (Ng et al., 1999):

**Three components of Φ(board):**

1. **Top-row ordering** (`weight=1.0`) — The top row should be monotonically non-decreasing left-to-right, with the largest tile at position [0,3]. Penalizes adjacent violations (skipping empties).

2. **Corner max** (`weight=0.5`) — Bonus when the largest tile sits at [0,3] (top-right corner). Penalty when max tile ≥ 128 and it's NOT at the corner. This strongly encourages anchoring the highest tile.

3. **Top-row dominance** (`weight=0.5`) — The top row should hold the board's highest tiles. Penalizes any tile below row 0 whose log₂ value exceeds the smallest significant (≥8) tile in the top row. Ignores freshly spawned 2s/4s to avoid reward noise.

**Directional bias:**
- UP and RIGHT actions receive a constant Q-value bonus (`move_bias_strength=2.0`) throughout the entire game
- Merges on UP receive an extra reward bonus (`merge_up_bonus=1.0`)
- DOWN is always blocked unless it's the only legal move

These biases hardcode the "build toward top-right" strategy that expert human players use. Combined with the potential-based shaping, the agent discovers the snake pattern much faster than through raw reward alone.

### Training Pipeline

The training loop runs 16 parallel GPU game environments simultaneously:

```
                    ┌──────────────────┐
                    │  16 GPU Games    │
                    │  (VectorizedGame │
                    │   2048)          │
                    └────────┬─────────┘
                             │ boards, legal_masks, cached_afterstates
                    ┌────────▼─────────┐
                    │ Action Selection │
                    │  (GPU, batched)  │
                    │ NoisyNets explore│
                    └────────┬─────────┘
                             │ actions
                    ┌────────▼─────────┐
                    │   step_with_     │
                    │   cache()        │
                    │ (1 lookup table  │
                    │  query, not 2)   │
                    └────────┬─────────┘
                             │ boards, rewards, dones
            ┌────────────────┼────────────────┐
    ┌───────▼────────┐ ┌─────▼──────┐ ┌───────▼────────┐
    │ Reward Shaping │ │ N-step     │ │ Episode End    │
    │ Φ(s') - Φ(s)  │ │ Accumulator│ │ Detection +    │
    │ (GPU batched)  │ │ (per env)  │ │ Logging        │
    └───────┬────────┘ └─────┬──────┘ └───────┬────────┘
            └────────────────┼────────────────┘
                    ┌────────▼─────────┐
                    │  PER Replay      │
                    │  Buffer (250K)   │
                    └────────┬─────────┘
                             │ every train_freq=16 env steps
                    ┌────────▼─────────┐
                    │  train_step()    │
                    │  • D4 symmetry   │
                    │  • afterstate    │
                    │    computation   │
                    │  • quantile      │
                    │    Huber loss    │
                    │  • soft target   │
                    │    update        │
                    └──────────────────┘
```

**Per training step:**
1. Sample a prioritized batch from the replay buffer
2. Apply random D4 symmetry augmentation (8× data diversity)
3. Compute afterstates from stored (state, action) pairs using GPU lookup tables
4. Forward current afterstates through online V-network → (batch, 51) quantiles
5. Compute all 4 next-afterstates, use Double DQN to select best
6. Forward best next-afterstate through target V-network → target quantiles
7. Bellman target: `rewards + γⁿ × target_quantiles × (1 − done)`
8. Quantile Huber loss, weighted by PER importance-sampling weights
9. Adam optimizer step with gradient clipping (max_norm=10.0) and AMP GradScaler (CUDA)
10. Polynomial LR scheduler step (concave power=2 decay)
11. Soft Polyak target update: `θ_target ← 0.003·θ_online + 0.997·θ_target`
12. Update PER priorities with TD errors

Training only begins after the replay buffer fills to `min_replay_size` (5,000 transitions).

---

## Configuration

All hyperparameters live in `config.py` as a single dataclass. Change a value once and it propagates everywhere.

### Core Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `board_size` | 4 | Board dimensions |
| `device` | `"auto"` | `"cpu"`, `"mps"`, `"cuda"`, or `"auto"` |
| `num_envs` | 16 | Parallel GPU game environments |
| `num_episodes` | 50,000 | Total training episodes |

### Neural Network

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_channels` | 16 | One-hot channels (tiles up to 2^15) |
| `conv_filters` | 128 | Filters per conv layer |
| `fc_hidden` | 128 | First FC hidden layer |
| `fc_hidden_2` | 64 | Second FC hidden layer |
| `fc_dropout` | 0.1 | Dropout rate (ignored when NoisyNets active) |

### Replay Buffer

| Parameter | Default | Description |
|-----------|---------|-------------|
| `replay_buffer_size` | 250,000 | Max stored transitions |
| `min_replay_size` | 5,000 | Transitions before training starts |
| `batch_size` | 256 | Mini-batch size |

### Optimizer

| Parameter | Default | Description |
|-----------|---------|-------------|
| `learning_rate` | 1e-4 | Starting LR |
| `lr_end` | 2e-5 | Final LR (floor) |
| `lr_total_steps` | 1,000,000 | Train steps over which LR decays to lr_end |
| `lr_power` | 2.0 | Decay curvature: 1=linear, 2=concave (fast drop, long tail) |
| `max_grad_norm` | 10.0 | Gradient clipping threshold |

### DQN

| Parameter | Default | Description |
|-----------|---------|-------------|
| `gamma` | 0.995 | Discount factor (long horizon for merge planning) |
| `tau` | 0.003 | Soft target update rate (Polyak averaging) |
| `train_freq` | 16 | Env steps between training steps (1 train step per iteration) |
| `n_step_returns` | 5 | N-step return accumulation |

### PER

| Parameter | Default | Description |
|-----------|---------|-------------|
| `per_alpha` | 0.6 | Priority exponent (0=uniform, 1=full prioritization) |
| `per_beta_start` | 0.4 | IS weight exponent start |
| `per_beta_steps` | 400,000 | Steps to anneal beta to 1.0 |

### Feature Toggles

| Parameter | Default | Description |
|-----------|---------|-------------|
| `use_afterstate` | `True` | Learn V(afterstate) instead of Q(s,a) |
| `use_noisy_nets` | `True` | NoisyLinear replaces ε-greedy |
| `use_qr_dqn` | `True` | Quantile regression (distributional RL) |
| `noisy_sigma` | 0.5 | Initial noise magnitude |
| `num_quantiles` | 51 | Number of quantile atoms |

### Reward Shaping

| Parameter | Default | Description |
|-----------|---------|-------------|
| `shape_order_weight` | 1.0 | Top-row ordering bonus |
| `shape_corner_weight` | 0.5 | Corner-max bonus |
| `shape_dominance_weight` | 0.5 | Top-row dominance bonus |
| `move_bias_strength` | 2.0 | Q-value bonus for UP/RIGHT |
| `merge_up_bonus` | 1.0 | Extra reward for UP merges |

### Logging

| Parameter | Default | Description |
|-----------|---------|-------------|
| `log_freq` | 100 | Episodes between log prints |
| `save_freq` | 500 | Episodes between checkpoints |
| `replay_freq` | 1,000 | Episodes between recorded replays |

---

## Commands

### Training

```bash
# Start fresh
python train.py

# Resume from latest checkpoint
python train.py --resume
```

**Console output:**
```
Architecture: Afterstate V-network (single V stream, no Dueling)
Exploration: NoisyNets (σ=0.5), ε-greedy disabled
QR-DQN: 51 quantiles (distributional RL)

Ep   100 | Avg Score:     3842 | Best:   9560 | Max Tile:  1024 | ≥512: 45/100 | ≥1024: 12/100 | ε: 0.000 | LR: 9.8e-05 | Loss: 0.4321 | 8.5 ep/s | Steps:    24000 | 4.2 min
```

- **Avg Score** — Mean over last 100 episodes
- **Max Tile** — Highest tile in the window
- **≥N** — Count reaching at least tile N
- **ε** — Always 0.000 with NoisyNets (exploration is learned)
- **LR** — Current learning rate (polynomial decay from 1e-4 to 2e-5)
- **Loss** — Average quantile Huber loss

Press **Ctrl+C** to stop. Checkpoint saved automatically.

**Weights & Biases:** Training metrics are logged to W&B including `avg_score`, `avg_loss`, `learning_rate`, `rate_ge_128` through `rate_ge_2048`, `replay_buffer_size`, and more.

### Watching the Agent Play

```bash
python play.py                                # latest checkpoint, 3 games
python play.py checkpoints/dqn_ep500.pt       # specific checkpoint
python play.py --delay 0.1 --games 10         # faster, more games
```

Renders a color-coded 4×4 board in the terminal with distinct ANSI colors per tile value.

### Plotting Training Curves

```bash
python plot.py                                # default training_stats.json
python plot.py my_stats.json                  # custom stats file
```

Generates `training_curves.png` with 4 panels: episode score, max tile, training loss, and epsilon decay.

### Generating Replays

Replays are generated automatically during training every `replay_freq` episodes, and the top-5 highest-scoring games are always saved. To generate manually:

```bash
python replay.py                              # from all checkpoints
python replay.py checkpoints/dqn_ep500.pt     # single checkpoint
```

### Web Viewer

```bash
python serve.py                # port 8000, auto-opens browser
python serve.py --port 3000    # custom port
python serve.py --no-browser   # don't auto-open
```

Two modes:
- **Replay Mode** — Browse recorded games with a slider. Tiles slide smoothly with CSS transitions, new tiles pop in with animations.
- **Play Mode** — Play interactively with arrow keys/WASD, or click "Let AI Play" to hand control to the DQN agent via the `/api/move` endpoint.

---

## File Reference

### `config.py`
Dataclass holding every tunable hyperparameter. All other files import from here. Includes feature toggles for NoisyNets, QR-DQN, and afterstate learning for easy ablation studies.

### `game.py`
Pure 2048 engine using only NumPy. Gym-style interface (`reset()`, `step(action)`). Implements slide-and-merge by rotating the board so every direction becomes a left-slide, then rotating back. Caches `_move()` results from `get_legal_actions()` so the following `step()` reuses them.

### `gpu_game.py`
Fully vectorized GPU game engine. Board representation uses log2 values (4 bits per cell), packed into 16-bit integers for row operations. Precomputed lookup tables (65,536 entries each) map every possible packed row to its slid result and merge score. Also exports `compute_afterstates()` — a standalone function that computes all 4 directional afterstates in a single batched operation, used by both the game engine and the training loop.

### `model.py`
Defines the neural network (`DQN` class) and all board encoding functions. Key components:
- `NoisyLinear` — Factorized Gaussian noise layer replacing `nn.Linear`
- `DQN` — Supports both afterstate V-network and Dueling Q-network modes
- `encode_boards_gpu_log2` — GPU one-hot encoding via `scatter_` (zero CPU transfer)
- `encode_boards_batch_fast` — CPU batch encoding with lookup table
- `encode_board` — Single board encoding for inference

### `agent.py`
The brain of the system. Contains:
- `SumTree` — O(log n) proportional sampling data structure for PER
- `ReplayBuffer` — Fixed-size ring buffer with prioritized sampling and importance-sampling weights
- `NStepAccumulator` — Per-environment n-step return accumulation
- `board_quality` / `board_quality_batch` — Reward shaping potential function (CPU and GPU)
- `_build_symmetry_tables` / `_augment_symmetry` — D4 board symmetry augmentation
- `DQNAgent` — Main agent class:
  - `select_action()` — CPU inference (play.py, replay.py)
  - `select_actions_gpu()` — GPU batched inference with afterstate support
  - `store_batch()` — Batch transition storage with n-step accumulation and reward shaping
  - `train_step()` — Full training step with afterstate computation, quantile loss, PER updates, AMP
  - `save()` / `load()` — Checkpoint management with architecture metadata and AMP scaler state

### `train.py`
Main training loop orchestrating 16 parallel GPU environments. Features:
- Cached move results across iterations (halves `env_step` time)
- Episode end detection and GPU environment reset
- Top-N replay leaderboard (saves best games to disk)
- Built-in profiler (timing breakdown every 20K iterations)
- W&B integration for experiment tracking
- Graceful Ctrl+C shutdown with automatic checkpoint saving

### `play.py`
Loads a checkpoint and plays games in the terminal with ANSI-colored output. Uses deterministic inference (NoisyNets eval mode, no noise).

### `plot.py`
Reads `training_stats.json` and generates a 4-panel Matplotlib figure. Reference lines for key tile milestones (256, 512, 1024, 2048).

### `replay.py`
Records full game playthroughs as JSON. Can batch-generate replays from evenly-spaced checkpoints for visualizing agent improvement over time.

### `serve.py`
Lightweight HTTP server (no dependencies beyond stdlib) serving the web viewer and a `/api/move` endpoint for real-time DQN inference.

### `viewer.html`
Single-file web application. Absolutely-positioned tiles with CSS transitions for smooth sliding, pop-in effects for spawns, and pulse effects for merges.

---

## Performance Optimizations

### GPU Game Engine
All 16 environments run entirely on GPU using precomputed lookup tables. Each row of 4 cells (4 bits each) packs into a 16-bit integer. A single table lookup performs the complete slide-and-merge for all 65,536 possible rows. A move = rotate → pack → table lookup → unpack → rotate back, all in tensor operations with zero Python loops.

### Cached Move Results
The `step_with_cache()` method reuses afterstate computations across iterations. Each `step()` normally requires two `_move_all_directions()` calls (one for the current move, one for next-state legal masks). By caching the post-step computation and reusing it as the pre-step computation for the next iteration, we cut environment stepping time roughly in half.

### GPU Board Encoding
`encode_boards_gpu_log2()` performs one-hot encoding entirely on GPU using `scatter_`. Since the GPU game engine already uses log2 representation, the channel indices are the raw values — no log2 computation needed. This eliminates the CPU→GPU transfer bottleneck that dominated early versions.

### Batched Afterstate Computation
During action selection, all N×4 afterstates (4 per environment) are computed and encoded in a single batch, then forwarded through the V-network in one pass. This amortizes GPU kernel launch overhead and maximizes parallelism.

### Factorized Noise
NoisyLinear uses factorized Gaussian noise: for a layer with p inputs and q outputs, only p+q noise samples are drawn (via outer product) instead of p×q. For the 1152→128 layer, this is 1,280 samples instead of 147,456.

### D4 Symmetry Augmentation
Fully vectorized using precomputed permutation tables. A random symmetry is applied to each transition in the batch via NumPy advanced indexing — no Python loops over individual boards.

### Automatic Mixed Precision (AMP)
On CUDA GPUs, all forward passes (online and target networks) run in FP16 via `torch.amp.autocast()`. A `GradScaler` prevents gradient underflow during backprop. The 3 forward passes per train step (256 + 1024 + 256 boards) are the dominant bottleneck, so FP16 yields ~30-40% speedup on this critical path. On MPS/CPU, AMP is automatically disabled.

### Log2 Replay Buffer Storage
The GPU game engine operates in log2 representation (tile values 0-15 instead of 0-32768). The replay buffer now stores boards in log2 directly, eliminating a round-trip conversion: previously, `store_batch()` converted log2→raw (`1 << x`) and `train_step()` converted raw→log2 (table lookup). Both conversions are now skipped entirely.

### Vectorized Reward Scaling
Reward shaping for the batch of 16 environments is computed with NumPy vector operations instead of a Python for-loop. The `log₂(log₂(reward + 1) + 1)` scaling, merge-up bonus, and potential-based shaping are all applied in a single vectorized pass.

### Profiler
A built-in lightweight profiler (`TrainProfiler`) accumulates wall-clock time per named section (action selection, env step, training, etc.) and prints a timing breakdown every 20K iterations, making bottleneck identification easy.

---

## Requirements

- Python 3.10+
- PyTorch 2.1+ (MPS for Apple Silicon, or CUDA for NVIDIA GPUs)
- NumPy 1.24+
- Matplotlib 3.7+ (plotting only)
- tqdm 4.65+
- wandb (experiment tracking)

```bash
pip install -r requirements.txt
```

The agent automatically selects the best available device: MPS (Apple Silicon) → CUDA (NVIDIA) → CPU.

---

## Backward Compatibility

All new features are gated behind config toggles. Setting `use_afterstate=False`, `use_noisy_nets=False`, and `use_qr_dqn=False` reproduces the exact V2 Dueling architecture. However, checkpoints are **not** compatible across architectures (different state_dict keys and output dimensions). The `load()` method handles mismatches gracefully with a warning and starts fresh.

## Monitoring

Training metrics are logged to both the terminal and Weights & Biases:

- **Terminal:** Avg score, best score, max tile, tile milestone rates, ε, LR, loss, throughput (ep/s)
- **W&B:** All terminal metrics plus `learning_rate`, `replay_buffer_size`, `train_steps`, per-tile milestone rates (`rate_ge_128` through `rate_ge_2048`)

The learning rate follows a concave polynomial decay (power=2) from `learning_rate` (1e-4) to `lr_end` (2e-5) over 1M train steps. The concave curve drops quickly to the refinement zone, spending 75% of training at low LR for precise adjustments. After reaching `lr_end`, the LR stays at the floor for the remainder of training.

```bash
# View training curves locally
python plot.py

# View in W&B dashboard
# (opens automatically during training)
```
