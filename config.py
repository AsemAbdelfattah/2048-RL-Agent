"""
Hyperparameter configuration for 2048 DQN agent.

Every tunable value lives here. Other files import from this module,
so you change a number once and it propagates everywhere.
"""

from dataclasses import dataclass


@dataclass
class Config:
    # ── Environment ──────────────────────────────────────────────
    board_size: int = 4
    device: str = "auto"           # "cpu", "mps", "cuda", or "auto"
    seed: int | None = 315753868   # random seed for reproducibility (None = random each run)

    # ── Neural Network ───────────────────────────────────────────
    # Number of one-hot channels: empty (0) + tiles 2^1 … 2^15
    num_channels: int = 16
    conv_filters: int = 128    # filters per conv layer
    fc_hidden: int = 128       # first hidden layer in value/advantage streams
    fc_hidden_2: int = 64      # second hidden layer in value/advantage streams
    fc_dropout: float = 0.1    # dropout in value/advantage FC layers (ignored when use_noisy_nets=True)

    # ── Replay Buffer ────────────────────────────────────────────
    replay_buffer_size: int = 250_000  # moderate buffer — balances diversity with turnover
    min_replay_size: int = 5_000       # fill this many transitions before training
    batch_size: int = 256

    # ── Optimiser ────────────────────────────────────────────────
    learning_rate: float = 1e-4     # max LR (peak of each cosine cycle / start for others)
    lr_end: float = 2e-5            # min LR (cosine eta_min / polynomial-exponential floor)
    lr_schedule: str = "cosine"  # "cosine", "cosine_restart", "piecewise", "polynomial", or "exponential"

    # cosine warm restart: CosineAnnealingWarmRestarts with capped restart peak.
    # LR oscillates between learning_rate and lr_end, with each cycle getting
    # longer by T_mult. Restarts let the optimizer escape local minima.
    # Cycle 1 peaks at learning_rate; cycle 2+ peaks at lr_restart_peak.
    lr_T0: int = 200_000            # first cycle length in train steps (faithful-dew default)
    lr_T_mult: int = 2              # cycle length multiplier (cycle_k = T0 × T_mult^k)
    lr_restart_peak: float = 8e-5   # LR at restart for cycle 2+ (≤ learning_rate; set lower to cap spikes)

    # piecewise linear: list of (step, lr) waypoints — linearly interpolates between them.
    lr_milestones: tuple = (
        (0,         1e-4),
        (250_000,   1e-4),
        (350_000,   7e-5),
        (500_000,   7e-5),
        (600_000,   3e-5),
        (2_500_000, 3e-5),
        (2_600_000, 2e-5),
    )

    lr_total_steps: int = 250_000  # cosine/polynomial/exponential: steps over which LR decays to lr_end
    lr_power: float = 3.0           # polynomial only: 1=linear, 3=cubic concave
    lr_exp_k: float = 5.0           # exponential only: steepness (3=gentle, 5=moderate, 7=aggressive)
    max_grad_norm: float = 10.0     # gradient clipping (relaxed for 128-filter model)

    # ── DQN ──────────────────────────────────────────────────────
    gamma: float = 0.995            # discount factor (longer horizon helps plan merges)
    tau: float = 0.003              # soft target update rate (Polyak averaging, faster tracking for smaller buffer)
    train_freq: int = 8             # env steps between SGD updates (16 envs × 8 steps = 128 transitions per update)
    n_step_returns: int = 5         # n-step returns for faster credit assignment

    # ── Prioritized Experience Replay ─────────────────────────────
    per_alpha: float = 0.6            # priority exponent (0 = uniform, 1 = full prioritisation)
    per_beta_start: float = 0.4       # IS weight exponent start (anneals to 1.0)
    per_beta_steps: int = 400_000     # steps over which beta anneals to 1.0 (faster correction for smaller buffer)

    # ── Exploration (linear ε-decay) ─────────────────────────────
    # When use_noisy_nets=True, epsilon is ignored (NoisyNets handles exploration).
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay_steps: int = 1_500_000  # steps over which ε decays linearly

    # ── NoisyNets ──────────────────────────────────────────────────
    use_noisy_nets: bool = True       # NoisyLinear replaces ε-greedy exploration
    noisy_sigma: float = 0.5          # initial noise magnitude (factorized Gaussian)

    # ── QR-DQN (Quantile Regression) ──────────────────────────────
    use_qr_dqn: bool = True           # distributional RL via quantile regression
    num_quantiles: int = 51            # number of quantile atoms (paper default)

    # ── Afterstate Value Learning ──────────────────────────────────
    use_afterstate: bool = True        # learn V(afterstate) instead of Q(s,a)
    # Afterstate = board after the player's deterministic move but BEFORE
    # the random tile spawn.  Multiple (state, action) pairs can map to
    # the same afterstate, so the network generalises better.  Replaces
    # the Dueling (V + A) architecture with a single V stream.

    # ── Reward Shaping (potential-based) ─────────────────────────
    shape_order_weight: float = 1.0       # top-row ordering (L→R non-decreasing)
    shape_corner_weight: float = 0.5      # corner-max at [0,3] (top-right)
    shape_dominance_weight: float = 0.5   # top row should hold the highest tiles

    # ── Directional Bias (up & right toward top-right corner) ──
    # DOWN is always blocked unless it's the only legal move.
    # UP/RIGHT get a constant Q-value bonus throughout the entire game.
    move_bias_strength: float = 2.0       # Q-value bonus for up/right
    merge_up_bonus: float = 1.0           # extra reward when a merge occurs on UP action

    # ── Training Loop ────────────────────────────────────────────
    num_envs: int = 16                # parallel GPU game environments
    num_episodes: int = 12_500
    log_freq: int = 100             # print summary every N episodes
    save_freq: int = 500            # checkpoint every N episodes
    replay_freq: int = 1_000        # record a replay every N episodes (50 milestones)

    # ── Paths ────────────────────────────────────────────────────
    checkpoint_dir: str = "checkpoints"
    stats_path: str = "training_stats.json"
    replay_dir: str = "replays"
