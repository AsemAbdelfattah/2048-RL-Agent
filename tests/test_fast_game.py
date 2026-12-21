import numpy as np
import torch

from conftest import random_board
from fast_game import FastGame2048, expand, pack, unpack
from game import Game2048
from gpu_game import _SCORE_TABLE_NP, _SLIDE_TABLE_NP, compute_afterstates
from rewards import to_log2, to_raw


def random_log2_boards(rng, n, max_log2=14):
    """Boards of every fullness, half of them with few distinct tiles so merges are common."""
    boards = rng.randint(1, max_log2 + 1, size=(n, 4, 4))
    boards[::2] = rng.randint(1, 4, size=boards[::2].shape)
    boards[rng.random_sample(boards.shape) < rng.random_sample((n, 1, 1))] = 0
    return boards


def test_pack_round_trip(rng):
    boards = random_log2_boards(rng, 500, max_log2=15)
    assert np.array_equal(unpack(pack(boards)), boards)


def test_moves_match_the_tensor_engine(rng):
    boards = random_log2_boards(rng, 20_000)
    after, scores = expand(pack(boards))
    ref_after, ref_scores = compute_afterstates(
        torch.from_numpy(boards), torch.from_numpy(_SLIDE_TABLE_NP), torch.from_numpy(_SCORE_TABLE_NP))
    assert np.array_equal(unpack(after).reshape(-1, 4, 4, 4), ref_after.numpy())
    assert np.array_equal(scores, ref_scores.numpy())


def test_moves_match_the_reference_game(rng):
    raw = np.stack([random_board(rng) for _ in range(300)])
    after, scores = expand(pack(to_log2(raw)))
    after = to_raw(unpack(after).astype(np.int64)).reshape(-1, 4, 4, 4)
    for i, board in enumerate(raw):
        for a in range(4):
            expected, expected_score = Game2048._move(board, a)
            assert np.array_equal(after[i, a], expected)
            assert scores[i, a] == expected_score


def test_spawns_are_uniform_with_ten_percent_fours():
    n = 100_000
    game = FastGame2048(n, seed=1)
    board = np.array([[1, 2, 3, 4], [2, 3, 4, 5], [0, 0, 3, 4], [0, 1, 0, 2]])
    game.boards[:] = pack(board[None])[0]
    game.afterstates, game.merge_scores = expand(game.boards)
    reached, _, _ = game.step(np.full(n, 3))  # LEFT
    before, now = unpack(reached), unpack(game.boards)
    changed = now != before
    assert (changed.sum(axis=(1, 2)) == 1).all() and (before[changed] == 0).all()
    empty = before[0] == 0
    share = changed.mean(axis=0)[empty]
    assert np.abs(share - 1 / empty.sum()).max() < 0.01
    assert abs((now[changed] == 2).mean() - 0.1) < 0.005


def test_full_games_keep_score_and_end_when_stuck(rng):
    game = FastGame2048(64, seed=3)
    assert ((unpack(game.boards) > 0).sum(axis=(1, 2)) == 2).all()
    total, finished = np.zeros(64, dtype=np.int64), 0
    for _ in range(400):
        actions = np.where(game.legal, rng.random_sample((64, 4)), -1).argmax(axis=1)
        reached, merged, dones = game.step(actions)
        total += merged
        assert np.array_equal(game.scores, total)
        assert (reached != game.boards).all()
        for i in np.flatnonzero(dones):
            raw = to_raw(unpack(game.boards[i:i + 1])[0].astype(np.int64))
            assert all(np.array_equal(Game2048._move(raw, a)[0], raw) for a in range(4))
        if dones.any():
            finished += dones.sum()
            others = game.boards[~dones].copy()
            game.reset(np.flatnonzero(dones))
            total[dones] = 0
            assert np.array_equal(game.boards[~dones], others)
            assert ((unpack(game.boards[dones]) > 0).sum(axis=(1, 2)) == 2).all()
        assert game.legal.any(axis=1).all()
    assert finished > 64


def test_same_seed_same_games():
    def play(seed):
        game = FastGame2048(8, seed=seed)
        for _ in range(30):
            game.step(game.legal.argmax(axis=1))
        return game.boards.copy()
    assert np.array_equal(play(7), play(7))
    assert not np.array_equal(play(7), play(8))
