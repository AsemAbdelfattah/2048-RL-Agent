"""
Hyperparameter configuration for the 2048 afterstate agent.

Every tunable value lives here. Training saves the full config next to each
run (``config.json``) and inside every checkpoint, so a checkpoint can always
be evaluated with the exact settings it was trained with.
"""

from dataclasses import asdict, dataclass, fields


@dataclass
class Config:
    # ── Environment ──────────────────────────────────────────────
    board_size: int = 4
    device: str = "auto"           # "cpu", "mps", "cuda", "mlx" (hint-free only), or "auto"
    seed: int | None = 315753868   # random seed for reproducibility (None = random each run)

    # ── Value target ─────────────────────────────────────────────
    # "afterstate": V(x) predicts the rewards that come AFTER afterstate x,
    #               and moves are chosen by argmax r(s,a) + γ·V(x(s,a)).
    # "legacy":     the formulation the v1–v10 runs used, where V(x) also
    #               absorbed the reward of the move that produced x. Only
    #               supported for inference on old checkpoints.
    # "board_total": the hint-free version. The network predicts how big the sum
    #               of all tiles will get before the game ends; no rewards
    #               (see board_total.py and PRESETS below).
    value_target: str = "afterstate"

    # ── Neural Network ───────────────────────────────────────────
    # Number of one-hot channels: empty (0) + tiles 2^1 … 2^15
    num_channels: int = 16
    conv_filters: int = 128    # filters per conv layer
    fc_hidden: int = 128       # first hidden layer in the value stream
    fc_hidden_2: int = 64      # second hidden layer in the value stream
    fc_dropout: float = 0.1    # dropout in FC layers (ignored when use_noisy_nets=True)
    # "cnn22" is the network of Matsuzaki (2021) instead, whose layers have a
    # size of their own; network_width scales them (the paper tried 0.75, 0.5 and 0.25).
    # "attention" lets every cell look at all the others (model.BoardAttention), also scaled by network_width.
    network: str = "conv3"
    network_width: float = 1.0
    # cnn22 only: bring the inputs of both hidden layers to mean 0 and spread 1 (layer
    # normalisation without weights). Learning collapsed now and then without it.
    layer_norm: bool = False
    # Turn or mirror every board to the same one of its 8 views before the network sees it.
    one_view: bool = False

    # ── Replay Buffer ────────────────────────────────────────────
    # 0 = no memory: every move is learned from exactly once, in batches of fresh
    # moves from many games (set num_envs near batch_size, and train_freq = batch_size).
    replay_buffer_size: int = 250_000
    min_replay_size: int = 5_000       # fill this many transitions before training
    batch_size: int = 256

    # ── Optimiser ────────────────────────────────────────────────
    learning_rate: float = 1e-4     # max LR (peak of each cosine cycle / start for others)
    lr_end: float = 2e-5            # min LR (cosine eta_min / polynomial-exponential floor)
    lr_schedule: str = "cosine"     # "cosine", "cosine_restart", "piecewise", "polynomial", or "exponential"

    # cosine warm restart: LR oscillates between learning_rate and lr_end,
    # each cycle T_mult× longer. Cycle 2+ peaks at lr_restart_peak.
    lr_T0: int = 200_000
    lr_T_mult: int = 2
    lr_restart_peak: float = 8e-5

    # piecewise linear: list of (train_step, lr) waypoints.
    lr_milestones: tuple = (
        (0,         1e-4),
        (250_000,   1e-4),
        (350_000,   7e-5),
        (500_000,   7e-5),
        (600_000,   3e-5),
        (2_500_000, 3e-5),
        (2_600_000, 2e-5),
    )

    # cosine/polynomial/exponential: train steps over which LR decays to lr_end.
    # The v10 run took ~1.5M train steps for 12,500 episodes; the old default
    # (250K) left the LR at its floor for the last 83% of training.
    lr_total_steps: int = 1_500_000
    lr_power: float = 3.0           # polynomial only: 1=linear, 3=cubic concave
    lr_exp_k: float = 5.0           # exponential only: 3=gentle, 5=moderate, 7=aggressive
    max_grad_norm: float = 10.0
    adam_eps: float = 1e-8          # used by published.py

    # ── TD learning ──────────────────────────────────────────────
    gamma: float = 0.995            # discount factor
    tau: float = 0.003              # soft target update rate (Polyak averaging)
    train_freq: int = 8             # env steps between SGD updates
    n_step_returns: int = 5         # n-step returns for faster credit assignment
    # Learn exactly as Matsuzaki (2021): the value of each chosen move is the target
    # for the position before it (see published.py). Leaves most settings above unused.
    published: bool = False
    # Changes to that recipe, all off in the paper's setup (see the preset "small"):
    optimizer: str = "adam"         # "muon": Muon for the weight matrices, Adam for the rest
    muon_rate: float = 0.02         # step size of Muon; follows the same schedule as learning_rate
    average_decay: float = 0.0      # play and save with a running average of the weights (0 = the latest weights)
    full_width: bool = False        # targets average over every tile that could come next, not just the one that did
    practice_average: bool = False  # choose the moves and targets of practice with that average too
    restart_share: float = 0.0      # share of the games that start over from the middle of their own last play

    # ── Prioritized Experience Replay ─────────────────────────────
    per_alpha: float = 0.6            # priority exponent (0 = uniform, 1 = full prioritisation)
    per_beta_start: float = 0.4       # IS weight exponent start (anneals to 1.0)
    per_beta_steps: int = 400_000     # env steps over which beta anneals to 1.0

    # ── Exploration ──────────────────────────────────────────────
    # ε-greedy is only used when use_noisy_nets=False. Moves before the first
    # update are then always random: a new network has no opinion yet.
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay_steps: int = 1_500_000

    use_noisy_nets: bool = True       # NoisyLinear replaces ε-greedy exploration
    noisy_sigma: float = 0.5          # initial noise magnitude (factorized Gaussian)

    # ── QR-DQN (Quantile Regression) ──────────────────────────────
    use_qr_dqn: bool = True
    num_quantiles: int = 51

    # ── Rewards ──────────────────────────────────────────────────
    # How a move's merge score becomes a reward:
    #   "linear": score × reward_scale — proportional to the game score, so the
    #             agent maximises score rather than the number of merges.
    #   "log":    log2(score + 1)
    #   "loglog": log2(log2(score + 1) + 1) — what v1–v10 used; a 2048 merge
    #             is worth only ~2× a 4 merge.
    reward_mode: str = "linear"
    reward_scale: float = 1 / 16      # linear only; keeps values near the old scale
    merge_up_bonus: float = 1.0       # extra reward when a merge happens on UP

    # ── Corner-strategy prior (potential-based shaping) ──────────
    # Φ(x) scores how well an afterstate follows the "biggest tile in the
    # top-right, top row ordered" strategy. It is added to the network's
    # value: V(x) = net(x) + Φ(x). That is mathematically the same as
    # potential-based reward shaping (it does not change which policy is
    # optimal), it just gives the agent a strong starting hint.
    shape_order_weight: float = 1.0       # top-row ordering (L→R non-decreasing)
    shape_corner_weight: float = 0.5      # largest tile at [0,3]
    shape_dominance_weight: float = 0.5   # top row holds the largest tiles

    # ── Hand-coded move rules ────────────────────────────────────
    # These are part of the policy, applied identically when acting, when
    # computing TD targets, in evaluation and in the web app.
    block_down: bool = True               # DOWN only when it is the only legal move
    move_bias_strength: float = 2.0       # value bonus for UP and RIGHT

    # ── Training Loop ────────────────────────────────────────────
    num_envs: int = 16                # games played side by side
    num_episodes: int = 12_500
    max_moves: int = 0                # also stop after this many moves (0 = no limit)
    log_freq: int = 100               # print summary every N episodes
    save_freq: int = 500              # checkpoint + evaluation every N episodes
    replay_freq: int = 1_000          # record a replay every N episodes
    # Noise-free evaluation games per checkpoint (0 = off). A rate measured on
    # 500 games is good to about ±4 points; on 30 games it was ±18.
    eval_games: int = 500

    # ── Paths (relative to the run directory) ────────────────────
    checkpoint_dir: str = "checkpoints"
    stats_path: str = "training_stats.json"
    replay_dir: str = "replays"

    def hints(self) -> list[str]:
        """Names of the settings that tell the agent how to play and are switched on."""
        names = ("merge_up_bonus", "shape_order_weight", "shape_corner_weight",
                 "shape_dominance_weight", "block_down", "move_bias_strength")
        return [name for name in names if getattr(self, name)]

    def published_sizes(self) -> tuple[int, int, int, int]:
        """Filters of the two convolutions and sizes of the two hidden layers of network="cnn22"."""
        return tuple(round(n * self.network_width) for n in (256, 512, 1024, 256))

    def attention_sizes(self) -> tuple[int, int, int]:
        """network="attention": numbers per cell while looking, numbers per cell kept at the end, size of the hidden layer."""
        return tuple(round(n * self.network_width) for n in (128, 16, 128))

    def check(self):
        """Raise ValueError for settings that contradict each other."""
        if self.network not in ("conv3", "cnn22", "attention"):
            raise ValueError(f"unknown network {self.network!r}")
        if self.network == "cnn22" and (self.use_noisy_nets or self.fc_dropout or self.use_qr_dqn):
            raise ValueError("network='cnn22' has no NoisyNets, dropout or quantiles")
        if self.network != "cnn22" and self.layer_norm:
            raise ValueError("layer_norm is an option of network='cnn22'")
        if self.network == "attention" and (not self.published or self.attention_sizes()[0] % 4):
            raise ValueError("network='attention' needs published=True and a width that gives a multiple of 4 numbers per cell")
        if self.optimizer not in ("adam", "muon"):
            raise ValueError(f"unknown optimizer {self.optimizer!r}")
        if not (0 <= self.average_decay < 1 and 0 <= self.restart_share <= 1):
            raise ValueError("average_decay must be in [0, 1) and restart_share in [0, 1]")
        if self.practice_average and not self.average_decay:
            raise ValueError("practice_average needs average_decay")
        if not self.published and (self.one_view or self.average_decay or self.restart_share or self.full_width
                                   or self.optimizer != "adam"):
            raise ValueError("one_view, average_decay, restart_share, full_width and optimizer='muon' need published=True")
        if self.published:
            wanted = dict(network="attention" if self.network == "attention" else "cnn22", use_noisy_nets=False,
                          fc_dropout=0.0, use_qr_dqn=False, value_target="afterstate", gamma=1.0, reward_mode="linear", n_step_returns=1,
                          replay_buffer_size=0, max_grad_norm=0.0, epsilon_start=0.0, epsilon_end=0.0)
            wrong = [f"{name}={value!r}" for name, value in wanted.items() if getattr(self, name) != value]
            if wrong or self.hints():
                raise ValueError(f"published=True needs {', '.join(wrong) or 'no hints: ' + ', '.join(self.hints())}")
        if self.value_target not in ("afterstate", "legacy", "board_total"):
            raise ValueError(f"unknown value_target {self.value_target!r}")
        if self.replay_buffer_size == 0 and self.train_freq != self.batch_size:
            raise ValueError("replay_buffer_size=0 learns from each move once, so train_freq must equal batch_size")
        if self.value_target != "board_total":
            return
        if self.hints():
            raise ValueError(f"value_target='board_total' is hint-free; switch off {', '.join(self.hints())}")
        if self.gamma != 1.0 or self.reward_mode != "linear" or self.reward_scale:
            raise ValueError("value_target='board_total' has no rewards and no discount: "
                             "set gamma=1, reward_mode='linear' and reward_scale=0")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        """Build a Config from a saved dict, ignoring unknown keys."""
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        if isinstance(kwargs.get("lr_milestones"), list):
            kwargs["lr_milestones"] = tuple(tuple(m) for m in kwargs["lr_milestones"])
        return cls(**kwargs)


# The hint-free version: no preferred corner, direction or move, no rewards, no
# discount, and no random moves or noise once learning has started. The new
# tiles are random enough to show the agent plenty of different boards.
# Every move is learned from once and then forgotten. Going over the same moves
# many times (32 with the default settings) made this version trust its own
# guesses: it expected ever longer games while its real ones stopped improving.
# Playing is cheap, so it plays more instead. Runs are limited by moves, not
# games, because a better player plays longer games.
_HINT_FREE = {
    "value_target": "board_total",
    "gamma": 1.0,
    "reward_mode": "linear",
    "reward_scale": 0.0,
    "merge_up_bonus": 0.0,
    "shape_order_weight": 0.0,
    "shape_corner_weight": 0.0,
    "shape_dominance_weight": 0.0,
    "block_down": False,
    "move_bias_strength": 0.0,
    "use_noisy_nets": False,
    "fc_dropout": 0.0,
    "epsilon_start": 0.0,
    "epsilon_end": 0.0,
    "replay_buffer_size": 0,        # no memory: learn from every move once
    "num_envs": 1024,               # many games at once, so that a batch holds many different boards
    "batch_size": 256,
    "train_freq": 256,
    "learning_rate": 1e-3,
    "num_episodes": 10_000_000,
    "max_moves": 400_000_000,       # extend with --resume --moves
    "lr_total_steps": 1_562_500,    # max_moves / train_freq
    "log_freq": 1_000,              # games go by much faster than with a memory
    "save_freq": 5_000,
    "replay_freq": 50_000,
}

# Matsuzaki's published setup ("batch1K" with CNN22), as the baseline to match:
# 4096 in 77% of games after a day of training, about 67 million moves. It learns
# from the game's points, so it is not hint-free in our sense, but it gets no
# advice on how to play either.
_PUBLISHED = {
    **_HINT_FREE,
    "published": True,
    "network": "cnn22",
    "use_qr_dqn": False,
    "value_target": "afterstate",
    "reward_scale": 1.0,
    "n_step_returns": 1,
    "batch_size": 1024,
    "train_freq": 1024,
    "learning_rate": 1e-3,
    "lr_end": 1e-3,                 # never decays
    "adam_eps": 1e-7,
    "max_grad_norm": 0.0,           # no clipping
    "max_moves": 67_000_000,
    "lr_total_steps": 65_429,       # max_moves / train_freq
    "save_freq": 2_500,
}

# The same way of learning with a quarter of the weights (730,241), changed so
# that it learns more from each move. Still the game's points and no advice.
_SMALL = {
    **_PUBLISHED,
    "network_width": 0.5,
    "layer_norm": True,
    "one_view": True,
    "optimizer": "muon",
    "average_decay": 0.999,
    "restart_share": 0.5,
    "reward_scale": 1 / 1000,       # the network's output is in thousands of points
    "learning_rate": 3e-3,
    "lr_end": 3e-5,
}

# "small" with attention instead of convolutions, and well under half its weights (303,889).
_ATTENTION = {**_SMALL, "network": "attention", "network_width": 1.0, "layer_norm": False}

# python train.py --preset <name>. "hint-free-points" is for comparison: the
# same network and learning settings, but scored by the game's points.
PRESETS = {
    "published": _PUBLISHED,
    "small": _SMALL,
    "attention": _ATTENTION,
    "hint-free": _HINT_FREE,
    "hint-free-points": {**_HINT_FREE, "value_target": "afterstate", "reward_scale": 1 / 1000},
}


# Settings the v1–v10 checkpoints were trained with. Old checkpoints carry no
# config, so inference rebuilds it from these values.
LEGACY_OVERRIDES = {
    "value_target": "legacy",
    "reward_mode": "loglog",
    "lr_total_steps": 250_000,
}


def legacy_config() -> Config:
    return Config(**LEGACY_OVERRIDES)
