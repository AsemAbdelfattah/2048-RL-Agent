import numpy as np
import pytest
import torch

from conftest import CHECKPOINT, random_board
from game import Game2048
from model import encode_boards_gpu_log2
from policy import Policy
from rewards import to_log2


@pytest.fixture(scope="module")
def legacy():
    return Policy.load(CHECKPOINT)


def original_inference(policy: Policy, board: np.ndarray) -> int:
    """The move rule web/inference.py used before the fixes."""
    legal = [a for a in range(4) if not np.array_equal(Game2048._move(board, a)[0], board)]
    pool = [a for a in legal if a != 2] or legal
    afters = np.stack([Game2048._move(board, a)[0] for a in pool])
    with torch.no_grad():
        v = policy.net(encode_boards_gpu_log2(torch.from_numpy(to_log2(afters)))).mean(1)
    v = v + torch.tensor([2.0 if a in (0, 1) else 0.0 for a in pool])
    return pool[int(v.argmax())]


def test_legacy_checkpoint_loads_with_legacy_rules(legacy):
    assert legacy.cfg.value_target == "legacy"
    assert legacy.cfg.reward_mode == "loglog"


def test_depth0_matches_original_web_inference(legacy, rng):
    for _ in range(200):
        board = random_board(rng)
        if not any(not np.array_equal(Game2048._move(board, a)[0], board) for a in range(4)):
            continue
        assert legacy.select_action(board) == original_inference(legacy, board)


def test_no_legal_move_returns_minus_one(legacy):
    stuck = np.array([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
    assert legacy.select_action(stuck) == -1
    assert legacy.select_action(stuck, depth=1) == -1


def test_depth1_picks_a_legal_move(legacy, rng):
    for _ in range(10):
        board = random_board(rng, fill=0.5)
        legal = [a for a in range(4) if not np.array_equal(Game2048._move(board, a)[0], board)]
        if legal:
            assert legacy.select_action(board, depth=1) in legal


def test_down_only_when_forced(legacy):
    only_down = np.array([[2, 4, 8, 16], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    # LEFT/RIGHT/UP do nothing here, so DOWN is the only legal move
    assert legacy.select_action(only_down) == 2
