import numpy as np
import torch

from conftest import random_board
from game import Game2048
from gpu_game import _SCORE_TABLE_NP, _SLIDE_TABLE_NP, compute_afterstates
from rewards import to_log2, to_raw


def test_slide_examples():
    board = np.array([[2, 2, 2, 2], [4, 0, 4, 8], [0, 0, 0, 2], [8, 8, 16, 16]])
    left, score = Game2048._move(board, 3)
    assert left.tolist() == [[4, 4, 0, 0], [8, 8, 0, 0], [2, 0, 0, 0], [16, 32, 0, 0]]
    assert score == 4 + 4 + 8 + 16 + 32
    up, _ = Game2048._move(board, 0)
    assert up[:, 0].tolist() == [2, 4, 8, 0]


def test_gpu_tables_match_cpu_engine(rng):
    slide, score = torch.from_numpy(_SLIDE_TABLE_NP), torch.from_numpy(_SCORE_TABLE_NP)
    boards = np.stack([random_board(rng) for _ in range(300)])
    after, scores = compute_afterstates(torch.from_numpy(to_log2(boards)), slide, score)
    for i, b in enumerate(boards):
        for a in range(4):
            expected, expected_score = Game2048._move(b, a)
            assert np.array_equal(to_raw(after[i, a].numpy()), expected)
            assert scores[i, a].item() == expected_score


def test_seeded_games_are_reproducible():
    def run(seed):
        env = Game2048(rng=np.random.RandomState(seed))
        board = env.reset()
        for a in [0, 1, 3, 0, 1, 3] * 5:
            if a in env.get_legal_actions():
                board, *_ = env.step(a)
        return board

    assert np.array_equal(run(7), run(7))
    assert not np.array_equal(run(7), run(8))
