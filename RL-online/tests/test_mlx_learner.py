"""
The MLX learner next to the PyTorch one: a run must be able to move between
them and go on as if nothing had happened. test_board_total.py checks its
updates against the definition.
"""

import warnings

import numpy as np
import pytest
import torch

import mlx_learner
from agent import DQNAgent
from config import PRESETS, Config
from fast_game import FastGame2048

HINT_FREE = Config(**PRESETS["hint-free"])
needs_mlx = pytest.mark.skipif(mlx_learner.why_not(HINT_FREE) is not None, reason="needs Apple Silicon and mlx")


def make_agent(device, **overrides):
    torch.manual_seed(0)
    np.random.seed(0)
    return DQNAgent(Config(**{**PRESETS["hint-free"], **dict(device=device, replay_buffer_size=2048, batch_size=64,
                                                             num_envs=4, lr_total_steps=40), **overrides}))


def play(agent, moves):
    game = FastGame2048(agent.cfg.num_envs, seed=2)
    for _ in range(moves):
        reached, _, dones = game.step(agent.select_actions(game))
        agent.store_batch(reached, np.zeros(len(dones), np.float32), game.boards, dones)
        game.reset(np.flatnonzero(dones))


def flat(net):
    return torch.cat([p.detach().flatten().cpu() for p in net.parameters()])


def learn(agent, memory, updates, seed):
    """Updates on batches that depend only on the seed."""
    rng = np.random.RandomState(seed)
    for _ in range(updates):
        i = rng.randint(0, len(memory), agent.cfg.batch_size)
        agent._next_batch = agent.make_batch(i, memory.afterstates[i], memory.returns[i], memory.boot_boards[i],
                                             memory.dones[i], np.linspace(0.3, 1, len(i), dtype=np.float32))
        agent.replay_buffer.size = len(memory)
        loss = agent.train_step()
    return loss


@needs_mlx
@pytest.mark.parametrize("first, second", [("cpu", "mlx"), ("mlx", "cpu"), ("mlx", "mlx")])
def test_a_run_can_switch_learners(tmp_path, first, second):
    """Ten updates, a checkpoint and ten more give the same network as twenty updates in PyTorch."""
    straight = make_agent("cpu")
    play(straight, 300)
    memory = straight.replay_buffer
    before = flat(straight.online_net)
    learn(straight, memory, 10, seed=1)
    halfway = flat(straight.online_net)
    expected_loss = learn(straight, memory, 10, seed=2)

    one, path = make_agent(first), str(tmp_path / "ckpt.pt")
    learn(one, memory, 10, seed=1)
    one.save(path)
    two = make_agent(second)
    two.load(path)
    assert two.train_steps == 10 and two.current_lr == pytest.approx(one.current_lr)
    assert torch.equal(flat(two.acting_net), flat(one.online_net))
    loss = learn(two, memory, 10, seed=2)
    two.sync_networks()

    assert loss == pytest.approx(expected_loss, rel=1e-3)
    assert two.current_lr == pytest.approx(straight.current_lr)
    ours, theirs = flat(two.online_net), flat(straight.online_net)
    assert (ours - theirs).norm() < 0.02 * (theirs - before).norm()
    assert (ours - theirs).norm() < 0.05 * (theirs - halfway).norm()     # an empty Adam state would fail this
    a, b = (agent.optimizer.state_dict()["state"][0] for agent in (two, straight))
    assert float(a["step"]) == float(b["step"]) == 20
    for name in ("exp_avg", "exp_avg_sq"):
        assert (a[name] - b[name]).norm() < 0.02 * b[name].norm()


@needs_mlx
def test_updates_run_in_the_background():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        agent = make_agent("mlx")
        play(agent, 60)
        before, priorities = flat(agent.acting_net), agent.replay_buffer.tree.tree.copy()
        agent.start_train_step(with_loss=True)
        assert agent.train_steps == 1
        assert torch.equal(flat(agent.acting_net), before)      # moves still use the old weights
        agent.prepare_next_batch()
        assert np.isfinite(agent.finish_train_step())
        assert not torch.equal(flat(agent.acting_net), before)
        assert not np.array_equal(agent.replay_buffer.tree.tree, priorities)
        agent.start_train_step()                                # loss is not read back every step
        assert agent.finish_train_step() is None and agent.finish_train_step() is None
        agent.sync_networks()
        assert torch.equal(flat(agent.acting_net), flat(agent.online_net))


@needs_mlx
def test_weights_survive_the_change_of_layout():
    layout = mlx_learner.Layout(HINT_FREE)
    weights = np.arange(sum(int(np.prod(shape)) for _, shape in layout.parts), dtype=np.float32)
    assert len(weights) == len(flat(make_agent("cpu").online_net))
    np.testing.assert_array_equal(np.array(layout.join(layout.split(mlx_learner.mx.array(weights)))), weights)


def test_auto_uses_mlx_only_where_it_fits(monkeypatch):
    fits = mlx_learner.why_not(HINT_FREE) is None
    assert (make_agent("auto").learns_on == "mlx") == fits
    points = Config(**{**PRESETS["hint-free-points"], "device": "auto"})
    assert DQNAgent(points).learns_on != "mlx"
    with pytest.raises(ValueError, match="mlx"):
        DQNAgent(Config(**{**PRESETS["hint-free-points"], "device": "mlx"}))
    monkeypatch.setattr(mlx_learner, "mx", None)                # a computer without MLX
    assert make_agent("auto").learns_on != "mlx"
    with pytest.raises(ValueError, match="needs Apple Silicon"):
        make_agent("mlx")
