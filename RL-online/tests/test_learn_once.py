"""
Training without a replay memory (replay_buffer_size=0): every move is learned
from exactly once, in batches of fresh moves from many games.
"""

import json

import numpy as np
import pytest
import torch

import mlx_learner
import train as trainer
from agent import DQNAgent, FreshMoves
from config import PRESETS, Config
from fast_game import FastGame2048, unpack

LEARNERS = ["cpu"] + (["mlx"] if mlx_learner.why_not(Config(**PRESETS["hint-free"])) is None else [])


def once_config(**overrides):
    return Config(**{**PRESETS["hint-free"], **dict(device="cpu", replay_buffer_size=0, batch_size=32, train_freq=32,
                                                    num_envs=8, seed=1), **overrides})


def test_moves_leave_in_the_order_they_came():
    fresh, rng, given = FreshMoves(), np.random.default_rng(0), []
    taken = []
    for _ in range(200):
        n = int(rng.integers(0, 9))
        columns = tuple(rng.integers(0, 2**62, n) for _ in range(4))
        given.append(columns)
        fresh.push(*columns)
        while len(fresh) >= 16:
            taken.append(fresh.take(16))
            assert all(len(c) == 16 for c in taken[-1])
    taken.append(fresh.take(len(fresh)))
    assert len(fresh) == 0
    for before, after in zip(zip(*given), zip(*taken)):
        np.testing.assert_array_equal(np.concatenate(before), np.concatenate(after))


@pytest.mark.parametrize("device", LEARNERS)
def test_every_move_is_learned_from_exactly_once(tmp_path, monkeypatch, device):
    stored, learned = [], []
    push, make_batch = FreshMoves.push, DQNAgent.make_batch
    monkeypatch.setattr(FreshMoves, "push", lambda self, *t: (stored.append(t[0].copy()), push(self, *t))[1])

    def spy(self, indices, afterstates, returns, boot_boards, dones, weights):
        learned.append(afterstates.copy())
        assert (weights == 1).all()
        return make_batch(self, indices, afterstates, returns, boot_boards, dones, weights)
    monkeypatch.setattr(DQNAgent, "make_batch", spy)

    cfg = once_config(device=device, max_moves=4000, eval_games=2, save_freq=10, log_freq=10, replay_freq=1000)
    trainer.train(cfg, run_dir=str(tmp_path / "run"))
    came, went = np.concatenate(stored), np.concatenate(learned)
    assert 0 <= len(came) - len(went) < 32                           # the rest did not fill a batch
    np.testing.assert_array_equal(went, came[:len(went)])
    stats = json.loads((tmp_path / "run" / "training_stats.json").read_text())
    assert stats["train_steps"] == len(went) // 32
    assert not (tmp_path / "run" / "checkpoints" / "memory.npz").exists()

    cfg.max_moves = 5000
    trainer.train(cfg, run_dir=str(tmp_path / "run"), resume=True)
    assert json.loads((tmp_path / "run" / "training_stats.json").read_text())["total_steps"] >= 5000


@pytest.mark.skipif("mlx" not in LEARNERS, reason="needs Apple Silicon and mlx")
def test_the_gpu_picks_the_same_moves_as_the_cpu():
    agent = DQNAgent(once_config(device="mlx", num_envs=256, batch_size=256, train_freq=256, learning_rate=1e-3))
    game = FastGame2048(256, seed=3)
    while agent.train_steps < 150:
        after, _, dones = game.step(agent.select_actions(game))
        agent.store_batch(after, np.zeros(256, np.float32), game.boards, dones)
        game.reset(np.flatnonzero(dones))
        while len(agent.replay_buffer) >= 256:
            agent.train_step()
    on_gpu = agent.mlx.best_moves(unpack(game.afterstates), game.legal)
    agent.mlx = None                                                 # the CPU path
    on_cpu = agent.select_actions(game)
    assert (on_gpu == on_cpu).mean() > 0.98                          # rounding may decide a tie
    assert game.legal[np.arange(256), on_gpu].all() and len(set(on_gpu)) > 1


def test_learning_once_needs_matching_settings():
    with pytest.raises(ValueError, match="train_freq"):
        once_config(train_freq=8).check()
