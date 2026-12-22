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
        or 16 outputs with value_target="tile_chances" (see tile_chances.py)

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

import tile_chances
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

class DQN(nn.Module):
    """
    CNN mapping a one-hot afterstate to its value quantiles.

    The 2×2 kernels fit the 4×4 grid: they look at every pair of adjacent
    cells, which is exactly where merges happen.

    use_noisy_nets=True → NoisyLinear layers, no dropout.
    use_qr_dqn=True     → N quantile outputs instead of one value.
    value_target="tile_chances" → one logit per tile plus the points to come.
    """

    def __init__(self, cfg: Config | None = None):
        super().__init__()
        cfg = cfg or Config()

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

        predicts_tiles = cfg.value_target == "tile_chances"
        self.num_quantiles = cfg.num_quantiles if cfg.use_qr_dqn and not predicts_tiles else 1

        use_noisy = cfg.use_noisy_nets
        if use_noisy:
            def make_linear(in_f, out_f):
                return NoisyLinear(in_f, out_f, sigma_init=cfg.noisy_sigma)
        else:
            def make_linear(in_f, out_f):
                return nn.Linear(in_f, out_f)

        layers = [make_linear(conv_out_size, cfg.fc_hidden), nn.ReLU()]
        if not use_noisy:
            layers.append(nn.Dropout(cfg.fc_dropout))
        layers += [make_linear(cfg.fc_hidden, cfg.fc_hidden_2), nn.ReLU()]
        if not use_noisy:
            layers.append(nn.Dropout(cfg.fc_dropout))
        layers.append(make_linear(cfg.fc_hidden_2, tile_chances.OUTPUTS if predicts_tiles else self.num_quantiles))
        self.value_stream = nn.Sequential(*layers)
        if predicts_tiles:
            # Start from the same small chances and zero points on every board
            last = layers[-1]
            weight, bias = (last.weight_mu, last.bias_mu) if use_noisy else (last.weight, last.bias)
            nn.init.zeros_(weight)
            nn.init.zeros_(bias)
            bias.data[:tile_chances.TILES] = tile_chances.START_LOGIT

        # Quantile midpoints τ̂ᵢ = (2i+1)/(2N)
        if self.num_quantiles > 1:
            taus = torch.arange(0, self.num_quantiles, dtype=torch.float32)
            self.register_buffer("taus", (2 * taus + 1) / (2 * self.num_quantiles))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, 16, 4, 4) → (batch, N) outputs: quantiles, one value, or tile chances."""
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
        for conv, norm in zip(self.conv[0::3], self.conv[1::3]):
            if conv.padding[0]:
                x = F.pad(x, (0, 0, 1, 1, 1, 1))
            patches = torch.cat([x[:, :-1, :-1], x[:, :-1, 1:], x[:, 1:, :-1], x[:, 1:, 1:]], dim=-1)
            x = F.linear(patches, conv.weight.permute(0, 2, 3, 1).flatten(1), conv.bias)
            x = F.layer_norm(x, x.shape[1:], norm.weight.permute(1, 2, 0),
                             norm.bias.permute(1, 2, 0), norm.eps).relu()
        return x.permute(0, 3, 1, 2)

    def noisy_layers(self) -> list[NoisyLinear]:
        return [m for m in self.modules() if isinstance(m, NoisyLinear)]

    def reset_noise(self):
        """Resample noise in all NoisyLinear layers."""
        resample_noise(self.noisy_layers())
