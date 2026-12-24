"""
The shortcuts of the MLX trainer give the same moves, targets and steps as the
plain way: shared_corners.py against one forward pass per board, and
gram_direction() against muon_direction().
"""

import numpy as np
import pytest
import torch

import published
import shared_corners
from config import PRESETS, Config
from fast_game import FastGame2048, expand, next_boards, one_view, unpack
from published import PublishedAgent, gram_direction, muon_direction

mx = published.mx
pytestmark = pytest.mark.skipif(mx is None or not mx.metal.is_available(), reason="needs Apple Silicon and mlx")


def make_agent(**overrides):
    torch.manual_seed(0)
    return PublishedAgent(Config(**{**PRESETS["small"], **dict(device="mlx", network_width=1 / 8, num_envs=64, batch_size=64,
                                                               train_freq=64, seed=1), **overrides}))


def play(agent, game, moves, learn=True):
    for _ in range(moves):
        after, _, dones = game.step(agent.select_actions(game))
        agent.store_batch(after, None, game.boards, dones)
        game.reset(np.flatnonzero(dones))
        while learn and len(agent.replay_buffer) >= agent.cfg.batch_size:
            agent.start_train_step()
            agent.finish_train_step()


def test_the_listing_holds_every_board_that_can_follow():
    agent, game = make_agent(), FastGame2048(64, seed=3)
    play(agent, game, 90, learn=False)
    after, dones = game.step(agent.select_actions(game))[::2]
    keep = np.flatnonzero(~dones)
    previous, current, single = after[keep[5:]], game.boards[keep[5:]], game.boards[keep[:5]]
    listing = shared_corners.Listing(64)
    for _ in range(2):  # a second list must not see anything of the first
        listing.list(previous, current, single)
    boards, chances, first = next_boards(previous)
    assert listing.rows == len(boards) + 5
    np.testing.assert_array_equal(listing.first[:len(keep)], [*first, *range(len(boards), len(boards) + 5)])
    np.testing.assert_allclose(listing.chance[:len(boards)], chances, rtol=1e-12)
    rows = np.concatenate([boards, single])
    np.testing.assert_array_equal(rows[listing.played[:len(keep)]], np.concatenate([current, single]))

    moved, points = expand(rows)
    legal = moved != rows[:, None]
    ids = listing.ids[:listing.rows]
    np.testing.assert_array_equal(ids >= 0, legal)
    np.testing.assert_array_equal(listing.points[:listing.rows][legal], points[legal])
    views = one_view(moved[legal])
    assert listing.boards == len(np.unique(views))
    # every board, put together again from its corners and blocks
    seen = np.zeros((listing.boards, 4, 4), np.int64)
    for c in range(4):
        parts = listing.blocks_of[c][listing.corners[:listing.boards, c]]
        for place in range(4):
            assert (parts[:, place] % 4 == place).all()
            block, row, column = listing.blocks[parts[:, place] // 4], (c >> 1) + (place >> 1), (c & 1) + (place & 1)
            for i, shift in enumerate((12, 8, 4, 0)):
                seen[:, row + (i >> 1), column + (i & 1)] = (block >> shift) & 15
    np.testing.assert_array_equal(seen[ids[legal]], unpack(views))


@pytest.mark.parametrize("cpu_share", [0.0, 0.6])
def test_values_are_those_of_the_forward_pass(cpu_share):
    agent, game = make_agent(), FastGame2048(64, seed=3)
    play(agent, game, 200)
    listing = shared_corners.Listing(64)
    listing.list(game.boards[:0], game.boards[:0], game.boards)
    ours = shared_corners.values(agent.learner._state[0], listing, cpu_share)
    moved = game.afterstates[game.legal]
    plain = agent.learner.values(unpack(one_view(moved)))
    np.testing.assert_allclose(ours[listing.ids[:64][game.legal]], plain, rtol=2e-5, atol=2e-5)


def test_unused_room_in_the_lists_is_empty():
    """The GPU works through whole lists, so numbers left from a longer list could point outside its data."""
    array = np.arange(1, 2 * shared_corners.PADDING + 1)
    padded = shared_corners._padded(array, 3)
    assert len(padded) == shared_corners.PADDING and padded[:3].tolist() == [1, 2, 3] and not padded[3:].any()


@pytest.mark.parametrize("full_width", [False, True])
def test_moves_and_targets_are_those_of_the_plain_way(full_width):
    """Two agents in the same games; one of them has to do without the shortcut."""
    fast, plain = make_agent(full_width=full_width), make_agent(full_width=full_width)
    assert fast._listing is not None
    plain._listing = None
    game, ended = FastGame2048(64, seed=5), 0
    for _ in range(250):
        moves, wanted = fast.select_actions(game), plain.select_actions(game)
        np.testing.assert_allclose(fast._best, plain._best, rtol=1e-4, atol=1e-4)
        assert (moves == wanted).mean() > 0.95  # moves that look equally good may be swapped
        after, _, dones = game.step(wanted)
        for agent in (fast, plain):
            agent.store_batch(after, None, game.boards, dones)
        assert len(fast.replay_buffer) == len(plain.replay_buffer)
        if len(fast.replay_buffer):  # nothing is ready after the very first move
            (x, y), (x2, y2) = (agent.replay_buffer.take(len(agent.replay_buffer))[:2] for agent in (fast, plain))
            np.testing.assert_array_equal(x, x2)
            np.testing.assert_allclose(y, y2, rtol=1e-4, atol=1e-4)
        game.reset(np.flatnonzero(dones))
        ended += dones.sum()
    assert ended > 20


def test_games_that_do_not_follow_are_refused():
    agent, game = make_agent(full_width=True), FastGame2048(64, seed=5)
    play(agent, game, 10)
    with pytest.raises(ValueError):
        agent.select_actions(FastGame2048(64, seed=6))
    with pytest.raises(ValueError):
        shared_corners.Listing(10).list(game.boards[:0], game.boards[:0], game.boards)


@pytest.mark.parametrize("other", [dict(PRESETS["published"]), dict(PRESETS["attention"]), dict(practice_average=True),
                                   dict(one_view=False), dict(network_width=1 / 64)])
def test_other_settings_keep_the_plain_way(other):
    agent = make_agent(**{**other, "network_width": other.get("network_width", 1 / 8) / (8 if "network" in other else 1),
                          "num_envs": 64, "batch_size": 64, "train_freq": 64, "full_width": True})
    assert agent._listing is None
    play(agent, FastGame2048(64, seed=5), 5)


def test_gram_direction_is_muon_direction():
    rng = np.random.default_rng(0)
    for shape in ((16, 40), (40, 16), (24, 6, 2, 2), (128, 2, 2, 16), (64, 512)):
        m, grad = (rng.normal(size=shape).astype(np.float32) for _ in range(2))
        plain = muon_direction(torch.from_numpy(m).double(), torch.from_numpy(grad).double()).numpy()
        for stream in (None, mx.cpu):
            ours = np.array(gram_direction(mx.array(m), mx.array(grad), stream))
            assert np.linalg.norm(ours - plain) < 1e-4 * np.linalg.norm(plain)
