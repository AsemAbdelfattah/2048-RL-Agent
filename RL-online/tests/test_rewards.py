import math

import numpy as np
import pytest
import torch

from config import Config, legacy_config
from conftest import random_board
from rewards import action_prior, board_quality, merge_reward, to_log2


def reference_board_quality(board: np.ndarray, cfg) -> float:
    """The original NumPy Φ from agent.py (baseline commit), kept as a reference."""
    log = np.where(board > 0, np.log2(np.maximum(board, 1)), 0.0)
    order, prev = 0.0, 0.0
    for v in log[0]:
        if v > 0:
            if prev > v:
                order -= prev - v
            prev = v
    max_val = board.max()
    log_max = math.log2(max_val) if max_val > 0 else 0.0
    if board[0, 3] == max_val and max_val > 0:
        corner = log_max
    elif max_val >= 128:
        corner = -(log_max + 1.0)
    else:
        corner = 0.0
    top_sig = log[0][log[0] >= 3.0]
    if len(top_sig):
        below = log[1:]
        dominance = -(below[below > top_sig.min()] - top_sig.min()).sum()
    else:
        dominance = 0.0
    return (cfg.shape_order_weight * order + cfg.shape_corner_weight * corner
            + cfg.shape_dominance_weight * dominance)


def test_board_quality_matches_reference(rng):
    cfg = Config()
    boards = np.stack([random_board(rng, max_log2=12) for _ in range(500)])
    got = board_quality(torch.from_numpy(to_log2(boards)), cfg).numpy()
    expected = np.array([reference_board_quality(b, cfg) for b in boards])
    np.testing.assert_allclose(got, expected, atol=1e-4)


@pytest.mark.parametrize("mode,score,expected", [
    ("linear", 2048, 2048 / 16),
    ("log", 4, math.log2(5)),
    ("loglog", 4, math.log2(math.log2(5) + 1)),
    ("linear", 0, 0.0),
])
def test_merge_reward(mode, score, expected):
    cfg = Config(reward_mode=mode, merge_up_bonus=0.0)
    r = merge_reward(torch.tensor([score]), torch.tensor([False]), cfg)
    assert r.item() == pytest.approx(expected, rel=1e-6)


def test_up_bonus_only_on_merging_up_moves():
    cfg = legacy_config()
    r = merge_reward(torch.tensor([4, 4, 0]), torch.tensor([True, False, True]), cfg)
    base = math.log2(math.log2(5) + 1)
    assert r.tolist() == pytest.approx([base + 1.0, base, 0.0])


def test_linear_reward_keeps_merge_sizes_apart():
    cfg = Config(merge_up_bonus=0.0)
    r = merge_reward(torch.tensor([4, 2048]), torch.tensor([False, False]), cfg)
    assert r[1] / r[0] == pytest.approx(512)


def test_action_prior_rules():
    cfg = Config()
    prior = action_prior(torch.tensor([[1., 1., 1., 1.], [0., 0., 1., 0.], [1., 0., 1., 0.]]), cfg)
    assert prior[0].tolist() == [2.0, 2.0, -1e6, 0.0]
    assert prior[1, 2] == 0.0 and torch.isinf(prior[1, [0, 1, 3]]).all()   # DOWN when forced
    assert prior[2, 2] < -1e5 and torch.isinf(prior[2, 1])

    free = Config(block_down=False, move_bias_strength=0.0)
    assert action_prior(torch.tensor([[1., 1., 1., 1.]]), free).tolist() == [[0, 0, 0, 0]]
