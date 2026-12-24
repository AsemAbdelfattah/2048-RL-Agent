import numpy as np
import pytest
import torch

from conftest import CHECKPOINT, RELAY, random_board
from game import Game2048
from model import encode_boards_gpu_log2
from policy import Policy, RelayPolicy, load_policy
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


# ── The deployed relay ────────────────────────────────────────

@pytest.fixture(scope="module")
def relay():
    return load_policy(RELAY)


def test_relay_changes_network_exactly_at_the_cuts(relay):
    assert isinstance(relay, RelayPolicy) and len(relay.policies) == 7
    for i, cut in enumerate(relay.cuts):
        board = np.zeros((4, 4), np.int64)
        for at, total in ((i, cut - 2), (i + 1, cut)):
            board.flat[:15] = [total >> k & 1 and 1 << k for k in range(1, 16)]   # any total, written in binary
            assert board.sum() == total and relay.turn(board) == at
            assert relay.explain(board) == {"network": at + 1, "networks": 7}


def test_relay_scores_are_points_and_every_way_of_asking_agrees(relay, rng):
    boards = [b for b in (random_board(rng, max_log2=14) for _ in range(300))
              if any(not np.array_equal(Game2048._move(b, a)[0], b) for a in range(4))]
    moves = relay.best_moves(np.stack([to_log2(b) for b in boards]))
    assert len({relay.turn(b) for b in boards}) >= 5
    for board, move in zip(boards, moves):
        scores, policy = relay.move_scores(board), relay.policies[relay.turn(board)]
        assert scores[move] == pytest.approx(max(scores.values()), abs=0.5)    # ties may fall either way
        a = relay.select_action(board)
        after, points = Game2048._move(board, a)
        value = policy.values(torch.from_numpy(to_log2(after))[None]).item() / policy.cfg.reward_scale
        assert scores[a] == pytest.approx(points + value, abs=0.5)


def test_relay_has_no_lookahead_no_rules_and_an_end(relay):
    with pytest.raises(ValueError):
        relay.select_action(np.eye(4, dtype=np.int64) * 2, depth=1)
    with pytest.raises(ValueError):
        load_policy(RELAY, block_down=False)
    assert relay.select_action(np.array([[2, 4, 2, 4], [4, 2, 4, 2]] * 2)) == -1
