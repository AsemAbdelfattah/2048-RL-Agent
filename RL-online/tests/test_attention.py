"""
The preset "attention": the small recipe with a network in which every cell looks
at all the others. The network is checked against one written out cell by cell.
"""

import json

import numpy as np
import pytest
import torch

import train as trainer
from config import PRESETS, Config
from fast_game import FastGame2048, expand, pack, unpack
from model import DQN
from policy import Policy
from published import PublishedAgent, uses_muon
from test_published import LEARNERS


def tiny(**overrides):
    """The preset with a network of 1/8 the width."""
    return Config(**{**PRESETS["attention"], **dict(device="cpu", network_width=1 / 8, num_envs=8, batch_size=32,
                                                    train_freq=32, seed=1), **overrides})


def make_agent(device="cpu", **overrides):
    """An agent whose weights are all away from 0, so that every part of the network matters."""
    torch.manual_seed(0)
    agent = PublishedAgent(tiny(device=device, **overrides))
    flat = agent._flat.detach() + 0.2 * torch.randn(len(agent._flat))
    zeros = np.zeros(len(flat), np.float32)
    agent.learner.load(flat.numpy(), zeros, zeros, 0)
    return agent


def some_boards(n, seed=0):
    return np.random.default_rng(seed).integers(0, 16, (n, 4, 4)).astype(np.uint8)


def test_preset():
    cfg = Config(**PRESETS["attention"])
    cfg.check()
    assert cfg.hints() == [] and cfg.published
    assert sum(p.numel() for p in DQN(cfg).parameters()) == 303_889
    different = {name for name in PRESETS["small"] if PRESETS["attention"][name] != PRESETS["small"][name]}
    assert different == {"network", "network_width", "layer_norm"}              # the same recipe otherwise


def by_hand(w, board):
    """The value of one board, one cell and one way of looking at a time."""
    def norm(x):
        return (x - x.mean()) / np.sqrt(x.var() + 1e-5)
    cells = [w[0][tile] + w[1][place] for place, tile in enumerate(board.flatten())]
    size = len(cells[0]) // 4
    for r in range(2):
        query, key, value, out, habit, widen, bias, narrow = w[2 + 8 * r:10 + 8 * r]
        new = []
        for a in range(16):
            found = []
            for h in range(4):
                part = slice(h * size, (h + 1) * size)
                wanted = norm((query @ norm(cells[a]))[part])
                match = np.array([wanted @ norm((key @ norm(cells[b]))[part]) / size ** 0.5 + habit[h, 16 * a + b] for b in range(16)])
                share = np.exp(match - match.max())
                share /= share.sum()
                found.append(sum(share[b] * (value @ norm(cells[b]))[part] for b in range(16)))
            new.append(cells[a] + out @ np.concatenate(found))
        cells = [c + narrow @ np.maximum(widen @ norm(c) + bias, 0) for c in new]
    kept = np.concatenate([np.maximum(w[18] @ norm(c) + w[19], 0) for c in cells])
    return (w[22] @ np.maximum(w[20] @ norm(kept) + w[21], 0) + w[23])[0]


@pytest.mark.parametrize("device", LEARNERS)
def test_values_match_a_network_written_out(device):
    agent, boards = make_agent(device), some_boards(12)
    weights = [p.detach().double().numpy().copy() for p in agent.acting_net.parameters()]
    expected = np.array([by_hand(weights, board) for board in boards])
    assert expected.std() > 0.1
    points, legal = np.zeros((3, 4), np.float32), np.eye(4, dtype=bool)
    for i in range(4):                                                          # one legal move: its value comes out
        best = agent.learner.play(boards, points, np.tile(legal[i], (3, 1)))[1]
        np.testing.assert_allclose(best, expected.reshape(3, 4)[:, i], rtol=1e-3, atol=1e-3)


def test_tables_are_not_updated_as_matrices():
    cfg = tiny(network_width=1.0)
    shapes = [tuple(p.shape) for p in DQN(cfg).parameters()]
    with_muon = [i for i, shape in enumerate(shapes) if uses_muon(cfg, i, shape, len(shapes))]
    assert with_muon == [2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 15, 17, 18, 20]       # not tile, place, habits, biases or the output


@pytest.mark.skipif("mlx" not in LEARNERS, reason="needs MLX")
def test_both_learners_take_the_same_steps():
    agents = [make_agent(device) for device in ("cpu", "mlx")]
    start, rng = agents[0].learner.state()[0], np.random.default_rng(0)
    for t in range(20):
        boards, targets = some_boards(32, seed=t), rng.uniform(0, 80, 32).astype(np.float32)
        for agent in agents:
            agent.learner.learn(boards, targets, 3e-3)
    one, two = (agent.learner.state() for agent in agents)
    for i in (0, 3):                                                            # the latest weights and their average
        assert np.linalg.norm(one[i] - two[i]) < 0.02 * np.linalg.norm(one[i] - start)


def test_every_weight_learns():
    agent = make_agent()
    agent.learner.learn(some_boards(200), np.linspace(0, 80, 200, dtype=np.float32), 3e-3)
    m = torch.from_numpy(agent.learner.state()[1])
    sizes = [p.numel() for p in agent.acting_net.parameters()]
    assert all(part.abs().max() > 0 for part in m.split(sizes))


def assert_equally_good_moves(agent, policy, boards):
    """Two moves often lead to the same board, turned: then either may be picked."""
    values = policy.move_values(torch.from_numpy(boards.astype(np.int64))).numpy()
    np.testing.assert_allclose(values[np.arange(len(boards)), agent.best_moves(boards)], values.max(1), rtol=1e-4, atol=1e-4)
    return values


@pytest.mark.parametrize("device", LEARNERS)
def test_a_checkpoint_plays_like_the_agent(tmp_path, device):
    """On boards from the middle of a game, where the moves clearly differ."""
    agent, path = make_agent(device), str(tmp_path / "ckpt.pt")
    agent.save(path)
    boards = np.random.default_rng(1).integers(0, 9, (300, 4, 4)).astype(np.uint8)
    boards = boards[(expand(pack(boards))[0] != pack(boards)[:, None]).sum(1) > 1]
    values = np.sort(assert_equally_good_moves(agent, Policy.load(path), boards), axis=1)
    assert len(boards) > 100 and ((values[:, -1] - values[:, -2]) > 0.01).mean() > 0.8


@pytest.mark.parametrize("device", LEARNERS)
def test_training_run(tmp_path, device):
    """A short run through train.py; its checkpoint plays like the agent, and a turned board has the same value."""
    cfg = tiny(device=device, max_moves=5000, eval_games=20, save_freq=5, log_freq=5, replay_freq=10)
    run = tmp_path / "run"
    trainer.train(cfg, run_dir=str(run))
    assert json.loads((run / "training_stats.json").read_text())["evals"][0]["games"] == 20
    path = str(run / "checkpoints" / "dqn_final.pt")
    agent = make_agent(device)
    agent.load(path)
    policy = Policy.load(path)
    assert_equally_good_moves(agent, policy, unpack(FastGame2048(37, seed=4).boards))
    boards = torch.from_numpy(some_boards(20).astype(np.int64))
    assert torch.equal(policy.values(boards), policy.values(torch.rot90(boards, 1, (1, 2))))


@pytest.mark.parametrize("bad", [dict(published=False), dict(layer_norm=True), dict(network_width=0.05), dict(use_qr_dqn=True)])
def test_contradictions_are_refused(bad):
    with pytest.raises(ValueError):
        tiny(**bad).check()
