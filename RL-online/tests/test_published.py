"""
The published setup (published.py): the network has the paper's sizes, targets
follow its equation (1), and MLX and PyTorch learn the same.
"""

import json

import numpy as np
import pytest
import torch

import published
import train as trainer
from config import PRESETS, Config
from fast_game import FastGame2048, pack, unpack
from model import DQN, encode_boards_gpu_log2
from policy import Policy
from published import PublishedAgent

LEARNERS = ["cpu"] + (["mlx"] if published.mx is not None and published.mx.metal.is_available() else [])


def small(**overrides):
    """The published settings with a network of 1/16 the width."""
    return Config(**{**PRESETS["published"], **dict(device="cpu", network_width=1 / 16, num_envs=8, batch_size=32,
                                                    train_freq=32, seed=1), **overrides})


def make_agent(device="cpu", **overrides):
    torch.manual_seed(0)
    return PublishedAgent(small(device=device, **overrides))


def play(agent, moves, seed=2, learn=True):
    """Play on; returns every (afterstate, points, game over) in order, one row per move."""
    game, rows = FastGame2048(agent.cfg.num_envs, seed), []
    for _ in range(moves):
        after, merged, dones = game.step(agent.select_actions(game))
        agent.store_batch(after, np.zeros(len(after), np.float32), game.boards, dones)
        rows.append((after.copy(), merged.copy(), dones.copy()))
        game.reset(np.flatnonzero(dones))
        while learn and len(agent.replay_buffer) >= agent.cfg.batch_size:
            agent.start_train_step(with_loss=True)
            agent.finish_train_step()
    return rows


@pytest.mark.parametrize("width, weights", [(1, 2_902_273), (0.75, 1_636_033), (0.5, 730_241), (0.25, 184_897)])
def test_network_sizes_are_those_of_the_paper(width, weights):
    net = DQN(Config(**{**PRESETS["published"], "network_width": width}))   # table 2
    values = torch.cat([p.detach().flatten() for p in net.parameters()])
    assert len(values) == weights
    assert values.abs().max() <= 0.2 and abs(values.std() - 0.088) < 0.002  # normal(0, 0.1) cut off at ±0.2


def test_cpu_matmul_equals_the_convolutions():
    net = make_agent()._net
    x = encode_boards_gpu_log2(torch.randint(0, 16, (64, 4, 4)))
    assert torch.allclose(net.conv(x), net._conv_as_matmul(x), atol=1e-5)


@pytest.mark.parametrize("device", LEARNERS)
def test_targets_follow_the_definition(device):
    """V(x_t) should become points_{t+1} + V(x_{t+1}), or 0 at the end; each afterstate counts once."""
    agent = make_agent(device)
    rows = play(agent, 300, learn=False)
    after, points, over = (np.stack(column) for column in zip(*rows))
    assert over.any()
    with torch.no_grad():
        value = agent.acting_net(encode_boards_gpu_log2(torch.from_numpy(unpack(after))))[:, 0].numpy().reshape(after.shape)
    expected = {}
    for g in range(after.shape[1]):
        for t in range(len(after)):
            if over[t, g] or t + 1 < len(after):
                goal = 0.0 if over[t, g] else points[t + 1, g] + value[t + 1, g]
                expected.setdefault(int(after[t, g]), []).append(float(goal))
    count = sum(map(len, expected.values()))
    assert len(agent.replay_buffer) == count
    found = {}
    for x, y in zip(*agent.replay_buffer.take(count)[:2]):
        found.setdefault(int(x), []).append(float(y))
    assert found.keys() == expected.keys()
    for x in expected:
        np.testing.assert_allclose(sorted(found[x]), sorted(expected[x]), rtol=1e-4, atol=1e-2)


@pytest.mark.parametrize("device", LEARNERS)
def test_moves_are_the_best_by_points_plus_value(device):
    agent = make_agent(device)
    play(agent, 200)
    game = FastGame2048(8, seed=5)
    chosen, looked = agent.select_actions(game), agent._best
    with torch.no_grad():
        value = agent.acting_net(encode_boards_gpu_log2(torch.from_numpy(unpack(game.afterstates))))[:, 0].numpy()
    q = np.where(game.legal, game.merge_scores + value.reshape(8, 4), -np.inf)
    np.testing.assert_allclose(looked, q.max(axis=1), rtol=1e-4)
    np.testing.assert_allclose(q[np.arange(8), chosen], q.max(axis=1), rtol=1e-4)


@pytest.mark.parametrize("device", LEARNERS)
def test_every_direction_is_treated_the_same(device):
    """With a network that says 0 everywhere, only the points of a move count."""
    agent, game = make_agent(device, num_envs=300), FastGame2048(300, seed=1)
    assert agent.cfg.hints() == []
    nothing = np.zeros_like(agent.learner.state()[0]) if device == "mlx" else np.zeros(len(agent._flat), np.float32)
    agent.learner.load(nothing, nothing, nothing, 0)
    for _ in range(40):
        moves = agent.select_actions(game)
        np.testing.assert_array_equal(agent._best, np.where(game.legal, game.merge_scores, -1).max(axis=1))
        assert game.legal[np.arange(300), moves].all()
        game.reset(np.flatnonzero(game.step(moves)[2]))


@pytest.mark.parametrize("device", LEARNERS)
def test_updates_are_adam_on_the_mean_squared_error(device):
    """Against PyTorch's own autograd and Adam on layers built from scratch."""
    agent, rng = make_agent(device), np.random.default_rng(0)
    a, b, c, d = agent.cfg.published_sizes()
    net = torch.nn.Sequential(torch.nn.Conv2d(16, a, 2), torch.nn.ReLU(), torch.nn.Conv2d(a, b, 2), torch.nn.ReLU(),
                              torch.nn.Flatten(), torch.nn.Linear(4 * b, c), torch.nn.ReLU(), torch.nn.Linear(c, d),
                              torch.nn.ReLU(), torch.nn.Linear(d, 1))
    for mine, theirs in zip(net.parameters(), agent.acting_net.parameters()):
        mine.data.copy_(theirs)
    before = torch.cat([p.detach().flatten().clone() for p in net.parameters()])
    adam = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-7)
    for _ in range(30):
        boards, targets = rng.integers(0, 12, (32, 4, 4)).astype(np.uint8), rng.uniform(0, 5000, 32).astype(np.float32)
        agent._push(pack(boards), targets)
        agent.start_train_step(with_loss=True)
        x = torch.nn.functional.one_hot(torch.from_numpy(boards).long(), 16).permute(0, 3, 1, 2).float()
        loss = torch.nn.functional.mse_loss(net(x)[:, 0], torch.from_numpy(targets))
        adam.zero_grad()
        loss.backward()
        adam.step()
        assert agent.finish_train_step() == pytest.approx(loss.item(), rel=1e-3)
    mine = torch.cat([p.detach().flatten() for p in net.parameters()])
    ours = torch.cat([p.detach().flatten() for p in agent.acting_net.parameters()])
    assert (ours - mine).norm() < 0.01 * (mine - before).norm()
    assert agent.current_lr == 1e-3                                          # it never decays


@pytest.mark.skipif("mlx" not in LEARNERS, reason="needs Apple Silicon and mlx")
@pytest.mark.parametrize("first, second", [("cpu", "mlx"), ("mlx", "cpu")])
def test_a_run_can_switch_learners(tmp_path, first, second):
    one, two, path = make_agent(first), make_agent(second), str(tmp_path / "ckpt.pt")
    play(one, 120)
    one.save(path)
    two.load(path)
    assert two.train_steps == one.train_steps > 20
    for a, b in zip(one.learner.state(), two.learner.state()):
        np.testing.assert_array_equal(a, b)
    boards, targets = np.random.default_rng(1).integers(0, 9, (32, 4, 4)).astype(np.uint8), np.full(32, 900, np.float32)
    for agent in (one, two):
        agent.learner.learn(boards, targets, 1e-3)
    for a, b in zip(one.learner.state(), two.learner.state()):
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-3 * np.abs(a).max())


@pytest.mark.parametrize("device", LEARNERS)
def test_training_run(tmp_path, monkeypatch, device):
    """A short run through train.py: every move is learned from once, and checkpoints play the same."""
    learned = []
    start = PublishedAgent.start_train_step
    take = published.FreshMoves.take
    monkeypatch.setattr(published.FreshMoves, "take",
                        lambda self, n: (learned.append(n), take(self, n))[1])
    cfg = small(device=device, max_moves=4000, eval_games=40, save_freq=5, log_freq=5, replay_freq=10)
    run = tmp_path / "run"
    trainer.train(cfg, run_dir=str(run))
    assert PublishedAgent.start_train_step is start
    stats = json.loads((run / "training_stats.json").read_text())
    assert stats["train_steps"] == len(learned) and 0 <= 4000 - sum(learned) < 32 + 8
    assert stats["evals"][0]["games"] == 40 and "16384" in stats["evals"][0]["rates"]
    assert list((run / "replays").glob("replay_ep*.json"))

    cfg.max_moves = 5000
    trainer.train(cfg, run_dir=str(run), resume=True)
    assert json.loads((run / "training_stats.json").read_text())["total_steps"] >= 5000

    path = str(run / "checkpoints" / "dqn_final.pt")
    agent = make_agent(device)
    agent.load(path)
    boards = unpack(FastGame2048(37, seed=4).boards)                         # not a power of two
    np.testing.assert_array_equal(agent.best_moves(boards), Policy.load(path).best_moves(boards))


@pytest.mark.parametrize("bad", [dict(gamma=0.99), dict(n_step_returns=5), dict(replay_buffer_size=1000),
                                 dict(block_down=True), dict(merge_up_bonus=1.0), dict(network="conv3"),
                                 dict(max_grad_norm=10.0), dict(use_qr_dqn=True), dict(network="other")])
def test_settings_that_differ_from_the_paper_are_refused(bad):
    with pytest.raises(ValueError):
        small(**bad).check()
