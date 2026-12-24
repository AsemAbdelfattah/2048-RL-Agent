"""
Rewards and the corner-strategy potential Φ.

Everything here works on batched torch tensors of boards in log2 form
(0 = empty, 1 = tile 2, …, 15 = tile 32768), so the same code runs on the
GPU during training and on the CPU in evaluation and the web app.
"""

import numpy as np
import torch

# Tile value → log2 index (0 stays 0). Covers tiles up to 2^15.
MAX_TILE = 1 << 15
_LOG2_TABLE = np.zeros(MAX_TILE + 1, dtype=np.int64)
for _v in range(1, 16):
    _LOG2_TABLE[1 << _v] = _v


def to_log2(boards: np.ndarray) -> np.ndarray:
    """Raw tile values → log2 indices. Values must be 0 or powers of two ≤ 2^15."""
    return _LOG2_TABLE[boards]


def to_raw(boards_log2: np.ndarray) -> np.ndarray:
    """log2 indices → raw tile values."""
    return np.where(boards_log2 > 0, np.left_shift(1, boards_log2), 0).astype(np.int64)


# ── Move rewards ─────────────────────────────────────────────────────

def merge_reward(merge_scores: torch.Tensor, actions_up: torch.Tensor, cfg) -> torch.Tensor:
    """
    Reward for a move, from its raw merge score.

    merge_scores : any shape, raw merge points (e.g. 2048 for two 1024s)
    actions_up   : same shape, bool — True where the move is UP
    """
    s = merge_scores.to(torch.float32)
    positive = s > 0
    if cfg.reward_mode == "linear":
        r = s * cfg.reward_scale
    elif cfg.reward_mode == "log":
        r = torch.log2(s + 1.0)
    elif cfg.reward_mode == "loglog":
        r = torch.log2(torch.log2(s + 1.0) + 1.0)
    else:
        raise ValueError(f"unknown reward_mode {cfg.reward_mode!r}")
    r = torch.where(positive, r, torch.zeros_like(r))
    if cfg.merge_up_bonus:
        r = r + cfg.merge_up_bonus * (positive & actions_up).to(r.dtype)
    return r


def all_action_rewards(merge_scores: torch.Tensor, cfg) -> torch.Tensor:
    """(N, 4) raw merge scores for every action → (N, 4) rewards."""
    up = torch.zeros_like(merge_scores, dtype=torch.bool)
    up[:, 0] = True
    return merge_reward(merge_scores, up, cfg)


# ── Corner-strategy potential Φ ──────────────────────────────────────

def board_quality(boards_log2: torch.Tensor, cfg) -> torch.Tensor:
    """
    Φ(board) for a batch of (N, 4, 4) log2 boards → (N,) float tensor.

    1. Top-row ordering — the top row should be non-decreasing left to right
       (skipping empties) so the largest tile sits at [0,3]. Score ≤ 0.
    2. Corner max — +log2(max) when the max tile is at [0,3]; −(log2(max)+1)
       when it is not and max ≥ 128; 0 otherwise.
    3. Top-row dominance — penalise tiles below row 0 that exceed the
       smallest significant (≥ 8) tile in row 0.
    """
    n = boards_log2.shape[0]
    device = boards_log2.device
    if not (cfg.shape_order_weight or cfg.shape_corner_weight or cfg.shape_dominance_weight):
        return torch.zeros(n, device=device)
    b = boards_log2.float()
    zeros = torch.zeros(n, device=device)

    top = b[:, 0, :]
    order = zeros.clone()
    prev = zeros.clone()
    for c in range(4):
        v = top[:, c]
        nonzero = v > 0
        violation = nonzero & (prev > v)
        order = order - torch.where(violation, prev - v, zeros)
        prev = torch.where(nonzero, v, prev)

    max_vals = b.reshape(n, 16).max(dim=1).values
    corner_vals = b[:, 0, 3]
    is_corner_max = (corner_vals == max_vals) & (max_vals > 0)
    is_big_not_corner = (~is_corner_max) & (max_vals >= 7)  # tile 128
    corner = torch.where(is_corner_max, max_vals,
                         torch.where(is_big_not_corner, -(max_vals + 1.0), zeros))

    top_sig = torch.where(top >= 3.0, top, torch.full_like(top, 99.0))
    top_threshold = top_sig.min(dim=1).values  # 99 when no significant tiles
    excess = (b[:, 1:, :] - top_threshold.view(n, 1, 1)).clamp(min=0)
    dominance = -excess.sum(dim=(1, 2))

    return (cfg.shape_order_weight * order
            + cfg.shape_corner_weight * corner
            + cfg.shape_dominance_weight * dominance)


# ── Hand-coded move rules ────────────────────────────────────────────

def action_prior(legal_masks: torch.Tensor, cfg) -> torch.Tensor:
    """
    Additive score per action from the hand-coded rules: −inf for illegal
    moves, −1e6 for DOWN when another move is legal, +bias for UP/RIGHT.

    legal_masks : (N, 4) float/bool, 1 where the move changes the board
    """
    legal = legal_masks > 0
    prior = torch.where(legal, torch.zeros_like(legal_masks, dtype=torch.float32),
                        torch.full_like(legal_masks, float("-inf"), dtype=torch.float32))
    if cfg.move_bias_strength:
        prior[:, 0] += cfg.move_bias_strength
        prior[:, 1] += cfg.move_bias_strength
    if cfg.block_down:
        others = legal[:, 0] | legal[:, 1] | legal[:, 3]
        prior[:, 2] = torch.where(others & legal[:, 2], prior[:, 2] - 1e6, prior[:, 2])
    return prior
