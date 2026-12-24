"""
Afterstate value network, NoisyLinear layers and board encoding.

The network maps one *afterstate* (the board after the player's slide/merge,
before the random tile spawn) to N quantiles of its value. Moves are chosen
outside the network by evaluating every legal move's afterstate (policy.py).

Architecture
------------
Input:  (batch, 16, 4, 4)  — one-hot encoded board (channel k ⇔ tile 2^k, 0 = empty)
Conv2d  16 → 128, kernel 2           → (batch, 128, 3, 3) + LayerNorm + ReLU
Conv2d 128 → 128, kernel 2           → (batch, 128, 2, 2) + LayerNorm + ReLU
Conv2d 128 → 128, kernel 2, pad 1    → (batch, 128, 3, 3) + LayerNorm + ReLU
Flatten                               → (batch, 1152)
Value:  NoisyLinear 1152 → 128 → 64 → N quantiles (N = 1 without QR-DQN),
        or one output per mark with value_target="board_total" (see board_total.py)

NoisyNets (Fortunato et al., 2018): FC weights are μ + σ·ε with learned σ,
giving state-dependent exploration. In eval() mode the noise is off.

QR-DQN (Dabney et al., 2018): the output is N quantiles of the value
distribution instead of a single expectation; action selection uses the mean.

Versions before v4 used a Dueling Q-network; that code lives in git history
(the "Baseline" commit).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import board_total
from config import Config


# ── One-hot encoding ──────────────────────────────────────────────────

def encode_boards_gpu_log2(boards_log2: torch.Tensor, num_channels: int = 16) -> torch.Tensor:
    """
    One-hot encode (batch, 4, 4) boards in log2 form (0=empty, 1=tile 2, …)
    into (batch, num_channels, 4, 4) float32, on whatever device they are on.
    """
    batch = boards_log2.shape[0]
    encoded = torch.zeros(batch, num_channels, 4, 4,
                          device=boards_log2.device, dtype=torch.float32)
    encoded.scatter_(1, boards_log2.long().unsqueeze(1), 1.0)
    return encoded


def one_view(boards_log2: torch.Tensor) -> torch.Tensor:
    """fast_game.one_view for (N, 4, 4) log2 boards: the same one of the 8 turned and mirrored views for all of them."""
    sides = (boards_log2.long(), boards_log2.long().transpose(1, 2))
    views = torch.stack([torch.rot90(side, k, (1, 2)) for side in sides for k in range(4)], dim=1).flatten(2)
    shifts = torch.arange(60, -4, -4, device=views.device)
    # Packed as in fast_game.py. Those codes have no sign; flipping the top bit gives signed numbers the same order.
    codes = (views << shifts).sum(dim=2) ^ torch.iinfo(torch.int64).min
    return views[torch.arange(len(views), device=views.device), codes.argmax(dim=1)].reshape(-1, 4, 4)


# ── NoisyLinear (Factorized Gaussian Noise) ───────────────────────────

class NoisyLinear(nn.Module):
    """
    Linear layer with learned parametric noise for exploration.

    Replaces nn.Linear in the value stream.  During training,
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

    def reset_noise(self):
        """Sample fresh factorized noise (call once per forward pass)."""
        resample_noise([self])

    def set_noise(self, epsilon_in: torch.Tensor, epsilon_out: torch.Tensor):
        # Outer product: (out, in) from two small vectors
        self.weight_epsilon = epsilon_out.outer(epsilon_in)
        self.bias_epsilon = epsilon_out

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


def resample_noise(layers: list[NoisyLinear]):
    """
    Fresh factorized noise f(x) = sgn(x)·√|x| for all layers, drawn in one
    call on the device they live on (one draw per layer costs several times
    as much on a GPU).
    """
    if not layers:
        return
    sizes = [n for layer in layers for n in (layer.in_features, layer.out_features)]
    x = torch.randn(sum(sizes), device=layers[0].weight_mu.device)
    noise = (x.sign() * x.abs().sqrt()).split(sizes)
    for layer, epsilon_in, epsilon_out in zip(layers, noise[::2], noise[1::2]):
        layer.set_noise(epsilon_in, epsilon_out)


# ── Afterstate value network ──────────────────────────────────────────

class BoardAttention(nn.Module):
    """
    A value network in which every cell looks at all 16 cells and learns which
    of them matter to it.

    A cell starts as "what tile is here" + "which cell is this", each a learned
    list of numbers. The meaning of a tile is shared by all cells: with a list of
    its own for every tile in every cell, the network learned far worse. Then,
    twice: each cell mixes in what it finds in the others, in 4 different ways,
    and works on the result by itself. At the end every cell passes on a few
    numbers, and two linear layers turn those into the value.

    How much cell a looks at cell b depends on both tiles and on a learned habit
    for that pair of cells, which starts at "no preference".
    """

    HEADS, ROUNDS, CELLS = 4, 2, 16

    def __init__(self, cfg: Config):
        super().__init__()
        d, kept, hidden = cfg.attention_sizes()
        cells = self.CELLS

        def matrix(rows, columns, std):
            return nn.Parameter(torch.randn(rows, columns) * std)

        def zeros(*shape):
            return nn.Parameter(torch.zeros(shape))

        def he(rows, columns):
            return matrix(rows, columns, math.sqrt(2 / columns))

        self.tile, self.place = matrix(cfg.num_channels, d, 1), matrix(cells, d, 1)
        self.rounds = nn.ModuleList()
        for _ in range(self.ROUNDS):  # each round starts by changing nothing
            self.rounds.append(nn.ParameterList([
                matrix(d, d, d ** -0.5), matrix(d, d, d ** -0.5), matrix(d, d, d ** -0.5), zeros(d, d),
                zeros(self.HEADS, cells * cells), he(2 * d, d), zeros(2 * d), zeros(d, 2 * d)]))
        self.ending = nn.ParameterList([he(kept, d), zeros(kept), he(hidden, cells * kept), zeros(hidden),
                                        he(1, hidden), zeros(1)])

    def forward(self, one_hot: torch.Tensor) -> torch.Tensor:
        """(batch, 16, 4, 4) → (batch, 1)."""
        def norm(x):
            return F.layer_norm(x, x.shape[-1:])

        x = one_hot.flatten(2).transpose(1, 2) @ self.tile + self.place  # (batch, 16 cells, d)
        for query, key, value, out, habit, widen, bias, narrow in self.rounds:
            q, k, v = (F.linear(norm(x), w).unflatten(2, (self.HEADS, -1)).transpose(1, 2) for w in (query, key, value))
            seen = F.scaled_dot_product_attention(norm(q), norm(k), v, attn_mask=habit.view(self.HEADS, self.CELLS, self.CELLS))
            x = x + F.linear(seen.transpose(1, 2).flatten(2), out)
            x = x + F.linear(F.linear(norm(x), widen, bias).relu(), narrow)
        keep, keep_bias, w1, b1, w2, b2 = self.ending
        x = F.linear(norm(x), keep, keep_bias).relu().flatten(1)
        return F.linear(F.linear(norm(x), w1, b1).relu(), w2, b2)


class DQN(nn.Module):
    """
    CNN mapping a one-hot afterstate to its value quantiles.

    The 2×2 kernels fit the 4×4 grid: they look at every pair of adjacent
    cells, which is exactly where merges happen.

    use_noisy_nets=True → NoisyLinear layers, no dropout.
    use_qr_dqn=True     → N quantile outputs instead of one value.
    value_target="board_total" → one logit per mark of the board total.
    """

    def __init__(self, cfg: Config | None = None):
        super().__init__()
        cfg = cfg or Config()
        self.attention = BoardAttention(cfg) if cfg.network == "attention" else None
        if self.attention is not None:
            self.num_quantiles = 1
            return
        if cfg.network == "cnn22":
            self._build_cnn22(cfg)
            return

        self.conv = nn.Sequential(
            nn.Conv2d(cfg.num_channels, cfg.conv_filters, kernel_size=2),
            nn.LayerNorm([cfg.conv_filters, 3, 3]),
            nn.ReLU(),
            nn.Conv2d(cfg.conv_filters, cfg.conv_filters, kernel_size=2),
            nn.LayerNorm([cfg.conv_filters, 2, 2]),
            nn.ReLU(),
            # padding=1 grows the map back to 3×3: 4→3→2→3
            nn.Conv2d(cfg.conv_filters, cfg.conv_filters, kernel_size=2, padding=1),
            nn.LayerNorm([cfg.conv_filters, 3, 3]),
            nn.ReLU(),
        )
        conv_out_size = cfg.conv_filters * 3 * 3  # 1152

        predicts_total = cfg.value_target == "board_total"
        self.num_quantiles = cfg.num_quantiles if cfg.use_qr_dqn and not predicts_total else 1

        use_noisy = cfg.use_noisy_nets
        use_dropout = not use_noisy and cfg.fc_dropout > 0
        if use_noisy:
            def make_linear(in_f, out_f):
                return NoisyLinear(in_f, out_f, sigma_init=cfg.noisy_sigma)
        else:
            def make_linear(in_f, out_f):
                return nn.Linear(in_f, out_f)

        layers = [make_linear(conv_out_size, cfg.fc_hidden), nn.ReLU()]
        if use_dropout:
            layers.append(nn.Dropout(cfg.fc_dropout))
        layers += [make_linear(cfg.fc_hidden, cfg.fc_hidden_2), nn.ReLU()]
        if use_dropout:
            layers.append(nn.Dropout(cfg.fc_dropout))
        layers.append(make_linear(cfg.fc_hidden_2, board_total.OUTPUTS if predicts_total else self.num_quantiles))
        self.value_stream = nn.Sequential(*layers)
        if predicts_total:
            # Start from the same chances on every board
            last = layers[-1]
            weight, bias = (last.weight_mu, last.bias_mu) if use_noisy else (last.weight, last.bias)
            nn.init.zeros_(weight)
            bias.data.copy_(board_total.START_LOGITS)

        # Quantile midpoints τ̂ᵢ = (2i+1)/(2N)
        if self.num_quantiles > 1:
            taus = torch.arange(0, self.num_quantiles, dtype=torch.float32)
            self.register_buffer("taus", (2 * taus + 1) / (2 * self.num_quantiles))

    def _build_cnn22(self, cfg: Config):
        """The network of Matsuzaki (2021): two convolutions, 4→3→2, and three linear layers."""
        a, b, c, d = cfg.published_sizes()
        outputs = board_total.OUTPUTS if cfg.value_target == "board_total" else 1
        self.num_quantiles = 1
        self.conv = nn.Sequential(nn.Conv2d(cfg.num_channels, a, kernel_size=2), nn.ReLU(),
                                  nn.Conv2d(a, b, kernel_size=2), nn.ReLU())
        if cfg.layer_norm:
            self.value_stream = nn.Sequential(
                nn.LayerNorm(4 * b, elementwise_affine=False), nn.Linear(4 * b, c), nn.ReLU(),
                nn.LayerNorm(c, elementwise_affine=False), nn.Linear(c, d), nn.ReLU(), nn.Linear(d, outputs))
            for p in self.parameters():
                nn.init.kaiming_normal_(p, nonlinearity="relu") if p.dim() > 1 else nn.init.zeros_(p)
            return
        self.value_stream = nn.Sequential(nn.Linear(4 * b, c), nn.ReLU(), nn.Linear(c, d), nn.ReLU(),
                                          nn.Linear(d, outputs))
        for p in self.parameters():
            nn.init.trunc_normal_(p, std=0.1, a=-0.2, b=0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, 16, 4, 4) → (batch, N) outputs: quantiles, one value, or one per mark."""
        if self.attention is not None:
            return self.attention(x)
        features = self._conv_as_matmul(x) if x.device.type == "cpu" else self.conv(x)
        return self.value_stream(features.flatten(start_dim=1))

    def _conv_as_matmul(self, x: torch.Tensor) -> torch.Tensor:
        """
        self.conv(x) computed with matrix multiplies: same weights, same output.

        A 2×2 convolution is one matrix multiply over all 2×2 patches. On an
        M1 Pro CPU this is 15–20× faster than PyTorch's Conv2d; on the GPU
        Conv2d is faster.
        """
        x = x.permute(0, 2, 3, 1)  # channels last
        for layer in self.conv:
            if isinstance(layer, nn.Conv2d):
                if layer.padding[0]:
                    x = F.pad(x, (0, 0, 1, 1, 1, 1))
                patches = torch.cat([x[:, :-1, :-1], x[:, :-1, 1:], x[:, 1:, :-1], x[:, 1:, 1:]], dim=-1)
                x = F.linear(patches, layer.weight.permute(0, 2, 3, 1).flatten(1), layer.bias)
            elif isinstance(layer, nn.LayerNorm):
                x = F.layer_norm(x, x.shape[1:], layer.weight.permute(1, 2, 0),
                                 layer.bias.permute(1, 2, 0), layer.eps)
            else:
                x = x.relu()
        return x.permute(0, 3, 1, 2)

    def noisy_layers(self) -> list[NoisyLinear]:
        return [m for m in self.modules() if isinstance(m, NoisyLinear)]

    def reset_noise(self):
        """Resample noise in all NoisyLinear layers."""
        resample_noise(self.noisy_layers())
