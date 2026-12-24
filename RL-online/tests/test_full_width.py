"""
full_width: the target of an afterstate is the average over every tile that
could come next, so the luck of the one tile that did come plays no part.
"""

import json

import numpy as np
import pytest
import torch

import published
import train as trainer
from config import PRESETS, Config
from fast_game import FastGame2048, expand, next_boards, one_view, pack, unpack
from model import encode_boards_gpu_log2
from published import PublishedAgent

LEARNERS = ["cpu"] + (["mlx"] if published.mx is not None and published.mx.metal.is_available() else [])
TINY = dict(network_width=1 / 8, num_envs=8, batch_size=32, train_freq=32, seed=1, full_width=True)


def make_agent(device, preset, **overrides):
    torch.manual_seed(0)
    return PublishedAgent(Config(**{**PRESETS[preset], **TINY, "device": device, **overrides}))


def play(agent, moves, seed=2):
    """Play without learning; returns the afterstates of every move and which games ended with it."""
    game, rows = FastGame2048(agent.cfg.num_envs, seed), []
    for _ in range(moves):
        after, _, dones = game.step(agent.select_actions(game))
        agent.store_batch(after, np.zeros(len(after), np.float32), game.boards, dones)
        rows.append((after.copy(), dones.copy()))
        game.reset(np.flatnonzero(dones))
    return [np.stack(column) for column in zip(*rows)]


def written_out(agent, afterstate):
    """The target of one afterstate, cell by cell and tile by tile."""
    board, total = unpack(np.array([afterstate], np.uint64))[0], 0.0
    empty = np.argwhere(board == 0)
    for row, column in empty:
        for tile, chance in ((1, 0.9), (2, 0.1)):
            following = board.copy()
            following[row, column] = tile
            state = pack(following[None])
            after, points = expand(state)
            moves = [a for a in range(4) if after[0, a] != state[0]]
            if not moves:
                continue  # the game is over: nothing more to win
            seen = one_view(after[0, moves]) if agent.cfg.one_view else after[0, moves]
            with torch.no_grad():
                value = agent.acting_net(encode_boards_gpu_log2(torch.from_numpy(unpack(seen))))[:, 0].numpy()
            total += chance / len(empty) * float((points[0, moves] * agent.cfg.reward_scale + value).max())
    return total


def test_next_boards_are_all_the_tiles_that_can_come():
    boards = np.random.default_rng(0).integers(0, 12, (200, 4, 4))
    boards[np.arange(200), np.arange(200) % 4, 1] = 0  # at least one empty cell
    after = pack(boards)
    following, chances, first = next_boards(after)
    ends = [*first[1:], len(following)]
    for board, start, end in zip(boards, first, ends):
        expected = {}
        for row, column in np.argwhere(board == 0):
            for tile, chance in ((1, 0.9), (2, 0.1)):
                b = board.copy()
                b[row, column] = tile
                expected[int(pack(b[None])[0])] = chance / (board == 0).sum()
        found = dict(zip(following[start:end].tolist(), chances[start:end].tolist()))
        assert found.keys() == expected.keys() and end - start == len(expected)
        assert all(abs(found[b] - expected[b]) < 1e-12 for b in expected)
        assert abs(sum(found.values()) - 1) < 1e-9


@pytest.mark.parametrize("preset", ["published", "small", "attention"])
@pytest.mark.parametrize("device", LEARNERS)
def test_targets_follow_the_definition(device, preset):
    """Every afterstate counts once, also the last one of a game, whose other tiles might have let it go on."""
    agent = make_agent(device, preset)
    after, over = play(agent, 250)
    assert over.any()
    due = np.concatenate([after[:-1].ravel(), after[-1][over[-1]]])
    boards, targets = agent.replay_buffer.take(len(due))[:2]
    assert len(agent.replay_buffer) == 0 and sorted(boards.tolist()) == sorted(due.tolist())
    last = np.isin(boards, after[over])
    pick = np.concatenate([np.flatnonzero(last)[:20], np.flatnonzero(~last)[:: len(boards) // 60]])
    expected = [written_out(agent, boards[i]) for i in pick]
    np.testing.assert_allclose(targets[pick], expected, rtol=2e-4, atol=2e-4 if agent.cfg.reward_scale < 1 else 0.05)
    assert np.any(np.abs(targets[last]) > 1e-3)  # the plain target of those would be 0


def test_the_plain_target_is_right_on_average():
    """Many plain targets of one afterstate, each after a random tile, average to the full-width one."""
    agent = make_agent("cpu", "small")
    after, _ = play(agent, 60)
    x = after[40, :1]
    boards, chances, _ = next_boards(x)
    drawn = np.random.default_rng(1).choice(len(boards), 20_000, p=chances)
    following, points = expand(boards)
    _, best = agent._play(following, points, following != boards[:, None])
    best = np.where((following != boards[:, None]).any(axis=1), best, 0)
    error = best[drawn].std() / len(drawn) ** 0.5
    assert abs(best[drawn].mean() - agent._full_width(x)[0]) < 5 * error + 1e-6


@pytest.mark.parametrize("device", LEARNERS)
def test_training_run(tmp_path, device):
    cfg = Config(**{**PRESETS["attention"], **TINY, "device": device, "max_moves": 6000, "eval_games": 0, "save_freq": 20,
                    "log_freq": 10, "network_width": 0.25})
    trainer.train(cfg, run_dir=str(tmp_path))
    assert (tmp_path / "checkpoints" / "dqn_final.pt").exists()
    assert json.loads((tmp_path / "config.json").read_text())["full_width"] is True


def test_it_needs_the_published_way():
    with pytest.raises(ValueError):
        Config(full_width=True).check()
