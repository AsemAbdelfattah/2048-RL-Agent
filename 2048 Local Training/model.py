"""
DQN / Afterstate V-network and board-encoding helper.

Supports two architectures, selected by use_afterstate in Config:

1. Dueling QR-DQN (use_afterstate=False)
   Maps a board state to Q-values for all 4 actions:
   Q(s, a) = V(s) + A(s, a) − mean(A)   per quantile

2. Afterstate V-network (use_afterstate=True)
   Maps a single *afterstate* (board after deterministic slide/merge,
   before random tile spawn) to its value:
   V(afterstate)   scalar or N quantiles
   For action selection, all 4 afterstates are evaluated and the best is chosen.
   Removes the Dueling decomposition — a single value stream suffices.

Shared Architecture
-------------------
Input:  (batch, 16, 4, 4)  — one-hot encoded board
Conv2d  16 → 128, kernel 2           → (batch, 128, 3, 3) + LayerNorm + ReLU
Conv2d 128 → 128, kernel 2           → (batch, 128, 2, 2) + LayerNorm + ReLU
Conv2d 128 → 128, kernel 2, pad 1    → (batch, 128, 3, 3) + LayerNorm + ReLU
Flatten                               → (batch, 1152)

Dueling mode:
    ┌─ Value stream:     NoisyLinear 1152 → 128 → 64 → N      → V(s)  [N quantiles]
    └─ Advantage stream: NoisyLinear 1152 → 128 → 64 → 4·N    → A(s, a)  [N quantiles per action]

Afterstate mode:
    └─ Value stream:     NoisyLinear 1152 → 128 → 64 → N      → V(afterstate)

NoisyNets (Fortunato et al., 2018)
----------------------------------
All Linear layers in the value/advantage streams are replaced with
NoisyLinear — layers with learned parametric noise.  During training,
weights are perturbed by σ · ε (where σ is learned and ε is sampled
fresh each forward pass).  This provides *state-dependent* exploration:
the network explores more in unfamiliar states (where σ stays large)
and less in well-understood states (where gradients have shrunk σ).
Replaces ε-greedy entirely — no more uniform random actions.

QR-DQN (Dabney et al., 2018)
-----------------------------
Instead of learning E[Q(s, a)] (a single number), the network learns
N quantiles of the return distribution.  Each quantile targets a
different part of the distribution: the 10th percentile, median, 90th
percentile, etc.  This captures multi-modal outcomes common in 2048
(e.g. "50% chance of building to 1024, 50% chance of collapse") and
gives richer gradient signals for rare high-value transitions.

State Encoding
--------------
Each cell on the 4×4 board holds a value in {0, 2, 4, 8, …, 32768}.
We convert this to a *one-hot channel* representation:

    channel 0  — binary mask where cell == 0  (empty)
    channel 1  — binary mask where cell == 2
    channel 2  — binary mask where cell == 4
    …
    channel k  — binary mask where cell == 2^k

This gives 16 channels (supporting tiles up to 2^15 = 32768).
Each channel is a 4×4 grid of 0s and 1s.

Why?  Raw tile values span 4 orders of magnitude (2 → 32768).
Neural networks struggle with that.  One-hot channels put every tile
on equal footing and let the CNN learn spatial patterns *per tile value*.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


# ── GPU-side one-hot encoding ──────────────────────────────────────────

_GPU_LOG2_TABLES: dict[torch.device, torch.Tensor] = {}


def _get_gpu_log2_table(device: torch.device) -> torch.Tensor:
    """Get or create a log2 lookup table on the given device (cached)."""
    if device not in _GPU_LOG2_TABLES:
        table = torch.zeros(32769, dtype=torch.long, device=device)
        for v in range(16):
            table[1 << v] = v
        _GPU_LOG2_TABLES[device] = table
    return _GPU_LOG2_TABLES[device]


def encode_boards_gpu_log2(boards_log2: torch.Tensor, num_channels: int = 16) -> torch.Tensor:
    """
    One-hot encode boards already in log2 representation (from GPU game engine).

    Skips the log2 lookup entirely — values ARE channel indices.

    Parameters
    ----------
    boards_log2 : torch.Tensor, shape (batch, 4, 4), dtype long, on GPU
        Board values in log2: 0=empty, 1=tile 2, 2=tile 4, ..., 15=tile 32768
    num_channels : int

    Returns
    -------
    torch.Tensor, shape (batch, num_channels, 4, 4), dtype float32, on GPU
    """
    batch = boards_log2.shape[0]
    encoded = torch.zeros(batch, num_channels, 4, 4,
                           device=boards_log2.device, dtype=torch.float32)
    encoded.scatter_(1, boards_log2.unsqueeze(1), 1.0)
    return encoded


def encode_boards_gpu(boards: torch.Tensor, num_channels: int = 16) -> torch.Tensor:
    """
    One-hot encode raw int64 board tensors directly on GPU via scatter_.

    8x less CPU→GPU transfer than encoding on CPU first:
    raw int64 boards (128 bytes/board) vs float32 one-hot (1024 bytes/board).

    Parameters
    ----------
    boards : torch.Tensor, shape (batch, 4, 4), dtype long, on GPU
    num_channels : int

    Returns
    -------
    torch.Tensor, shape (batch, num_channels, 4, 4), dtype float32, on GPU
    """
    table = _get_gpu_log2_table(boards.device)
    channels = table[boards]  # (batch, 4, 4) long

    batch = boards.shape[0]
    encoded = torch.zeros(batch, num_channels, 4, 4,
                           device=boards.device, dtype=torch.float32)
    encoded.scatter_(1, channels.unsqueeze(1), 1.0)
    return encoded


def encode_board(board: np.ndarray, num_channels: int = 16) -> torch.Tensor:
    """
    Convert a raw 4×4 int board to a one-hot tensor of shape (num_channels, 4, 4).

    Parameters
    ----------
    board : np.ndarray, shape (4, 4), dtype int
        Raw board from the game engine.  Values are 0, 2, 4, 8, …
    num_channels : int
        Number of one-hot channels (default 16 → supports up to 2^15).

    Returns
    -------
    torch.Tensor, shape (num_channels, 4, 4), dtype float32
    """
    encoded = np.zeros((num_channels, 4, 4), dtype=np.float32)

    for r in range(4):
        for c in range(4):
            val = board[r, c]
            if val == 0:
                channel = 0
            else:
                # log2(2)=1, log2(4)=2, …, log2(32768)=15
                channel = int(np.log2(val))
            encoded[channel, r, c] = 1.0

    return torch.from_numpy(encoded)


def encode_boards_batch(boards: np.ndarray, num_channels: int = 16) -> torch.Tensor:
    """
    Vectorized encoding for a batch of boards — much faster than calling
    encode_board() in a loop.

    Instead of Python loops over every cell, this uses NumPy array operations
    to encode all boards at once.

    Parameters
    ----------
    boards : np.ndarray, shape (batch, 4, 4), dtype int
    num_channels : int

    Returns
    -------
    torch.Tensor, shape (batch, num_channels, 4, 4), dtype float32
    """
    batch = boards.shape[0]
    encoded = np.zeros((batch, num_channels, 4, 4), dtype=np.float32)

    # Convert tile values → channel indices: 0→0, 2→1, 4→2, 8→3, …
    channels = np.zeros_like(boards, dtype=np.int64)
    nonzero = boards > 0
    channels[nonzero] = np.log2(boards[nonzero]).astype(np.int64)

    # Advanced indexing: set the one-hot bit for every cell in one shot
    b_idx = np.arange(batch)[:, None, None]
    r_idx = np.arange(4)[None, :, None]
    c_idx = np.arange(4)[None, None, :]
    encoded[b_idx, channels, r_idx, c_idx] = 1.0

    return torch.from_numpy(encoded)


# Pre-compute log2 lookup table for tile values (avoids np.log2 per batch)
_LOG2_TABLE = np.zeros(32769, dtype=np.int64)
for _v in range(16):
    _LOG2_TABLE[1 << _v] = _v  # _LOG2_TABLE[2]=1, [4]=2, ..., [32768]=15


def encode_boards_batch_fast(boards: np.ndarray, num_channels: int = 16) -> torch.Tensor:
    """
    Faster batch encoding using a lookup table instead of np.log2.

    Avoids the overhead of np.log2 + float→int cast on every sample.
    """
    batch = boards.shape[0]
    encoded = np.zeros((batch, num_channels, 4, 4), dtype=np.float32)

    # Lookup table: tile value → channel index (0 stays 0, 2→1, 4→2, ...)
    channels = _LOG2_TABLE[boards]

    b_idx = np.arange(batch)[:, None, None]
    r_idx = np.arange(4)[None, :, None]
    c_idx = np.arange(4)[None, None, :]
    encoded[b_idx, channels, r_idx, c_idx] = 1.0

    return torch.from_numpy(encoded)


# ── NoisyLinear (Factorized Gaussian Noise) ───────────────────────────

class NoisyLinear(nn.Module):
    """
    Linear layer with learned parametric noise for exploration.

    Replaces nn.Linear in the value/advantage streams.  During training,
    weights and biases are perturbed: w = μ_w + σ_w · ε_w.  The network
    learns *how much* noise to add per weight (σ), while ε is sampled
    fresh each forward pass via reset_noise().

    Uses **factorized Gaussian noise** (Fortunato et al., 2018 §3.2):
    for a layer with p inputs and q outputs, this uses p + q noise
    variables instead of p × q, saving memory and compute.

    In eval() mode, noise is zeroed out — the layer behaves as a
    standard Linear layer using only the μ parameters.  This gives
    deterministic inference for play/replay/evaluation.
    """

    def __init__(self, in_features: int, out_features: int, sigma_init: float = 0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.sigma_init = sigma_init

        # Learnable parameters (optimized by Adam)
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))

        # Noise buffers (not optimized — move with model via .to(device))
        self.register_buffer("weight_epsilon", torch.empty(out_features, in_features))
        self.register_buffer("bias_epsilon", torch.empty(out_features))

        self._init_parameters()
        self.reset_noise()

    def _init_parameters(self):
        """Initialize μ and σ following the paper's prescription."""
        mu_range = 1.0 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.bias_mu.data.uniform_(-mu_range, mu_range)

        sigma_val = self.sigma_init / math.sqrt(self.in_features)
        self.weight_sigma.data.fill_(sigma_val)
        self.bias_sigma.data.fill_(sigma_val)

    @staticmethod
    def _scale_noise(size: int) -> torch.Tensor:
        """Factorized noise function: f(x) = sgn(x) · √|x|."""
        x = torch.randn(size)
        return x.sign() * x.abs().sqrt()

    def reset_noise(self):
        """Sample fresh factorized noise (call once per forward pass)."""
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)
        # Outer product: (out, in) from two small vectors
        self.weight_epsilon.copy_(epsilon_out.outer(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(x, weight, bias)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"sigma_init={self.sigma_init}")


# ── Dueling QR-DQN ───────────────────────────────────────────────────

class DQN(nn.Module):
    """
    CNN that maps a one-hot board encoding to values.

    Three 2×2 conv layers with layer normalisation.  The 2×2 kernels are
    a natural fit for the 4×4 grid: they look at every pair of adjacent
    cells, which is exactly where merges happen.

    Two modes, controlled by use_afterstate:

    **Dueling Q-network** (use_afterstate=False):
        Two separate streams compute V(s) and A(s, a), recombined as:
        Q(s, a) = V(s) + A(s, a) − mean(A)   (per quantile)

    **Afterstate V-network** (use_afterstate=True):
        A single value stream outputs V(afterstate).  The Dueling
        decomposition is unnecessary because action selection is done
        by evaluating V on each of the 4 afterstates externally.

    When use_noisy_nets=True: Linear layers become NoisyLinear, Dropout removed.
    When use_qr_dqn=True: outputs N quantiles instead of point estimates.
    """

    def __init__(self, cfg: Config | None = None):
        super().__init__()
        cfg = cfg or Config()
        self.use_afterstate = getattr(cfg, "use_afterstate", False)

        # ── Shared convolutional backbone ─────────────────────────
        self.conv = nn.Sequential(
            nn.Conv2d(cfg.num_channels, cfg.conv_filters, kernel_size=2),
            nn.LayerNorm([cfg.conv_filters, 3, 3]),
            nn.ReLU(),
            nn.Conv2d(cfg.conv_filters, cfg.conv_filters, kernel_size=2),
            nn.LayerNorm([cfg.conv_filters, 2, 2]),
            nn.ReLU(),
            # 3rd conv with padding=1 to preserve 2×2 spatial dims
            nn.Conv2d(cfg.conv_filters, cfg.conv_filters, kernel_size=2, padding=1),
            nn.LayerNorm([cfg.conv_filters, 3, 3]),
            nn.ReLU(),
        )

        # After three 2×2 convs: 4→3→2→3 (last one has padding=1), spatial = 3×3
        conv_out_size = cfg.conv_filters * 3 * 3  # 128 * 9 = 1152

        # ── Output dimensions ────────────────────────────────────
        self.num_quantiles = cfg.num_quantiles if cfg.use_qr_dqn else 1
        self.num_actions = 4
        value_out = self.num_quantiles                   # 1 or N

        # ── Layer factory: NoisyLinear vs standard Linear ─────────
        use_noisy = cfg.use_noisy_nets
        if use_noisy:
            sigma = cfg.noisy_sigma
            def make_linear(in_f, out_f):
                return NoisyLinear(in_f, out_f, sigma_init=sigma)
        else:
            def make_linear(in_f, out_f):
                return nn.Linear(in_f, out_f)

        # ── Value stream: "how good is this board position?" ──────
        value_layers = [make_linear(conv_out_size, cfg.fc_hidden), nn.ReLU()]
        if not use_noisy:
            value_layers.append(nn.Dropout(cfg.fc_dropout))
        value_layers += [make_linear(cfg.fc_hidden, cfg.fc_hidden_2), nn.ReLU()]
        if not use_noisy:
            value_layers.append(nn.Dropout(cfg.fc_dropout))
        value_layers.append(make_linear(cfg.fc_hidden_2, value_out))
        self.value_stream = nn.Sequential(*value_layers)

        if self.use_afterstate:
            # ── Afterstate mode: no advantage stream needed ───────
            # Action selection is done externally by evaluating V
            # on all 4 afterstates and picking the best.
            self.advantage_stream = None
        else:
            # ── Dueling mode: advantage stream ───────────────────
            advantage_out = self.num_actions * self.num_quantiles  # 4 or 4·N
            adv_layers = [make_linear(conv_out_size, cfg.fc_hidden), nn.ReLU()]
            if not use_noisy:
                adv_layers.append(nn.Dropout(cfg.fc_dropout))
            adv_layers += [make_linear(cfg.fc_hidden, cfg.fc_hidden_2), nn.ReLU()]
            if not use_noisy:
                adv_layers.append(nn.Dropout(cfg.fc_dropout))
            adv_layers.append(make_linear(cfg.fc_hidden_2, advantage_out))
            self.advantage_stream = nn.Sequential(*adv_layers)

        # ── Quantile midpoints τ̂ᵢ = (2i+1)/(2N) for QR-DQN ─────
        if self.num_quantiles > 1:
            taus = torch.arange(0, self.num_quantiles, dtype=torch.float32)
            taus = (2 * taus + 1) / (2 * self.num_quantiles)
            self.register_buffer("taus", taus)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, 16, 4, 4)

        Returns
        -------
        Afterstate mode:
            If num_quantiles == 1:  (batch, 1)
            If num_quantiles > 1:   (batch, N)   — N quantiles of V(afterstate)

        Dueling mode:
            If num_quantiles == 1:  (batch, 4)   — Q-values
            If num_quantiles > 1:   (batch, 4, N) — quantile Q-values
        """
        x = self.conv(x)
        x = x.flatten(start_dim=1)  # (batch, 1152)

        value = self.value_stream(x)  # (batch, N) or (batch, 1)

        if self.use_afterstate:
            # Afterstate V-network: return value directly
            return value  # (batch, N) or (batch, 1)

        # ── Dueling Q-network ─────────────────────────────────────
        advantage = self.advantage_stream(x)  # (batch, 4·N) or (batch, 4)

        if self.num_quantiles > 1:
            N = self.num_quantiles
            value = value.view(-1, 1, N)          # (batch, 1, N)
            advantage = advantage.view(-1, 4, N)  # (batch, 4, N)

            # Q = V + (A − mean(A))  per quantile
            q = value + advantage - advantage.mean(dim=1, keepdim=True)
            return q  # (batch, 4, N)
        else:
            # Original: Q = V + (A − mean(A))
            q = value + advantage - advantage.mean(dim=1, keepdim=True)
            return q  # (batch, 4)

    def reset_noise(self):
        """Reset noise in all NoisyLinear layers (call before each forward pass)."""
        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.reset_noise()
