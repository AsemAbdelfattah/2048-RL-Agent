from copy import deepcopy

import numpy as np
import pytest
import torch

import reference
from agent import DQNAgent, NStepBuffer, ReplayBuffer, quantile_huber
from config import Config
from conftest import random_board
from fast_game import FastGame2048, expand, pack, unpack
from policy import Policy
from rewards import action_prior, all_action_rewards, to_log2

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


# ── n-step returns ───────────────────────────────────────────────────

def push(buf, i, done=False):
    """A fake move of a single game whose afterstate/reward/board encode its index."""
    after, ret, boot, dones = buf.push(np.array([i], np.uint64), np.array([float(i)]),
                                       np.array([i + 100], np.uint64), np.array([done]))
    return list(zip(after.tolist(), ret.tolist(), boot.tolist(), dones.tolist()))


def test_nstep_excludes_the_reward_that_produced_the_afterstate():
    buf = NStepBuffer(1, n=3, gamma=0.5)
    assert push(buf, 1) == [] and push(buf, 2) == []
    # r_{t+1} + γ r_{t+2}; r_t = 1 excluded; bootstrap from s_{t+3}
    assert push(buf, 3) == [(1, pytest.approx(2 + 0.5 * 3), 103, False)]


def test_nstep_one_step_has_no_return():
    assert push(NStepBuffer(1, n=1, gamma=0.9), 5) == [(5, 0.0, 105, False)]


def test_nstep_flush_at_game_end():
    buf = NStepBuffer(1, n=5, gamma=0.5)
    push(buf, 1)
    push(buf, 2)
    out = push(buf, 3, done=True)
    assert [t[1] for t in out] == pytest.approx([2 + 0.5 * 3, 3, 0])
    assert all(t[2] == 103 and t[3] for t in out)
    assert push(buf, 4) == []  # nothing left over from the finished game


@pytest.mark.parametrize("n", [1, 2, 5])
def test_nstep_matches_the_reference(rng, n):
    games, gamma = 6, 0.995
    buf = NStepBuffer(games, n, gamma)
    ref = [reference.NStepAccumulator(n, gamma) for _ in range(games)]
    for _ in range(200):
        after, boards = (rng.randint(0, 2**62, games).astype(np.uint64) for _ in range(2))
        rewards, dones = rng.random_sample(games) * 50, rng.random_sample(games) < 0.1
        got = list(zip(*(c.tolist() for c in buf.push(after, rewards, boards, dones))))
        expected = [(t[0], t[2], t[3], t[4]) for i in range(games) for t in ref[i].push(
            int(after[i]), 0, rewards[i], int(boards[i]), bool(dones[i]), None)]
        assert [(g[0], g[2], g[3]) for g in got] == [(e[0], e[2], e[3]) for e in expected]
        assert [g[1] for g in got] == pytest.approx([e[1] for e in expected])


# ── Replay ───────────────────────────────────────────────────────────

def test_replay_overwrites_the_oldest_and_samples_by_priority():
    np.random.seed(0)
    buf = ReplayBuffer(8, alpha=1.0)
    for start in (0, 5, 10):
        ids = np.arange(start, start + 5, dtype=np.uint64)
        buf.push(ids, ids.astype(float), ids + np.uint64(100), np.zeros(5, bool))
    assert len(buf) == 8 and sorted(buf.afterstates.tolist()) == list(range(7, 15))
    assert (buf.boot_boards == buf.afterstates + np.uint64(100)).all()

    buf.update_priorities(np.arange(8), np.array([0, 0, 0, 3.0, 0, 1.0, 0, 0]))
    counts = np.bincount(np.concatenate([buf.sample(32)[0] for _ in range(100)]), minlength=8)
    assert counts[3] / counts.sum() == pytest.approx(0.75, abs=0.02)
    assert counts[5] / counts.sum() == pytest.approx(0.25, abs=0.02)


# ── Learning ─────────────────────────────────────────────────────────

SETUPS = {
    "default": {},
    "loglog rewards, no move rules": dict(reward_mode="loglog", block_down=False, move_bias_strength=0.0),
    "one value, no noise": dict(use_qr_dqn=False, use_noisy_nets=False, fc_dropout=0.0, n_step_returns=1),
    "clipped gradient": dict(max_grad_norm=0.01),
}


def make_agent(device="cpu", **overrides):
    torch.manual_seed(0)
    np.random.seed(0)
    return DQNAgent(Config(device=device, **{**dict(replay_buffer_size=2048, batch_size=64, num_envs=4),
                                             **overrides}))


def random_batch(rng, size):
    """Packed afterstates and bootstrap boards with matching done flags."""
    after, boot = (pack(to_log2(np.stack([random_board(rng) for _ in range(size)]))) for _ in range(2))
    game = FastGame2048(size)
    game.boards[:] = boot
    game.afterstates, game.merge_scores = expand(boot)
    dones = ~game.legal.any(axis=1) | (rng.random_sample(size) < 0.1)
    return (after, rng.random_sample(size).astype(np.float32) * 20, boot,
            dones.astype(np.float32), rng.random_sample(size).astype(np.float32))


def as_reference(after, returns, boot, dones, weights):
    boards = [torch.from_numpy(unpack(b).astype(np.int64)) for b in (after, boot)]
    return boards[0], torch.from_numpy(returns), boards[1], torch.from_numpy(dones), torch.from_numpy(weights)


def weights_of(net):
    return torch.cat([p.detach().flatten().cpu() for p in net.parameters()])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("setup", SETUPS)
def test_train_step_matches_the_reference(rng, monkeypatch, device, setup):
    """Three updates with the same batches and noise end at the same weights."""
    monkeypatch.setattr("agent.resample_noise", lambda layers: None)
    agent = make_agent(device, **SETUPS[setup])
    ref = reference.ReferenceLearner(deepcopy(agent.online_net), deepcopy(agent.target_net),
                                     agent.cfg, agent.device)
    start, start_target = weights_of(agent.online_net), weights_of(agent.target_net)
    agent.replay_buffer.push(*random_batch(rng, 64)[:4])
    seen = {}
    monkeypatch.setattr(agent.replay_buffer, "update_priorities", lambda i, td: seen.update(td=td))

    for _ in range(3):
        batch = random_batch(rng, 64)
        agent._next_batch = agent.make_batch(np.arange(64), *batch)
        loss = agent.train_step()
        ref_loss, ref_td = ref.train_step(*as_reference(*batch))
        assert loss == pytest.approx(ref_loss, rel=1e-4)
        np.testing.assert_allclose(seen["td"], ref_td, rtol=1e-3, atol=1e-3)

    for net, ref_net, before in ((agent.online_net, ref.online_net, start),
                                 (agent.target_net, ref.target_net, start_target)):
        moved = (weights_of(ref_net) - before).norm()
        assert moved > 0
        assert (weights_of(net) - weights_of(ref_net)).norm() < 0.01 * moved


def test_written_out_gradient_equals_autograd():
    torch.manual_seed(0)
    predicted = (torch.randn(16, 51) * 3).requires_grad_()
    target, weights = torch.randn(16, 51) * 3, torch.rand(16)
    taus = (2 * torch.arange(51.0) + 1) / 102
    per_sample, ref_td = reference.quantile_huber_loss(predicted, target, taus)
    (weights * per_sample).mean().backward()
    grad, td, loss = quantile_huber(predicted.detach(), target, taus, weights)
    assert torch.allclose(grad, predicted.grad, atol=1e-7)
    assert torch.allclose(td, ref_td) and torch.allclose(loss, (weights * per_sample).mean())


def test_td_target_terminal_is_return_only(rng):
    agent = make_agent(num_quantiles=5)
    after, _, boot, _, weights = random_batch(rng, 3)
    returns = np.array([1.0, 2.0, 3.0], np.float32)
    targets = agent.td_targets(agent.make_batch(None, after, returns, boot, np.ones(3), weights))
    assert torch.allclose(targets, torch.from_numpy(returns).unsqueeze(1).expand(3, 5))


def test_batch_of_only_stuck_boards(rng):
    agent = make_agent(num_quantiles=5)
    stuck = pack(np.array([[[1, 2, 1, 2], [2, 1, 2, 1]] * 2]).reshape(1, 4, 4))
    targets = agent.td_targets(agent.make_batch(None, stuck, np.array([4.0]), stuck, np.ones(1), np.ones(1)))
    assert torch.allclose(targets, torch.full((1, 5), 4.0))


def test_td_target_follows_the_playing_rules(rng):
    agent = make_agent(use_noisy_nets=False, fc_dropout=0.0, num_quantiles=5, n_step_returns=2)
    cfg = agent.cfg
    boot = pack(to_log2(np.stack([random_board(rng) for _ in range(16)])))
    after, scores = expand(boot)
    legal = torch.from_numpy(after != boot[:, None]).float()
    playable = legal.sum(1).numpy() > 0
    boot, after, scores, legal = boot[playable], after[playable], scores[playable], legal[playable]
    n = len(boot)
    targets = agent.td_targets(agent.make_batch(None, boot, np.zeros(n), boot, np.zeros(n), np.ones(n)))

    with torch.no_grad():
        r = all_action_rewards(torch.from_numpy(scores), cfg)
        for i in range(n):
            x = torch.from_numpy(unpack(after[i]))
            v = reference.value_quantiles(agent.online_net, x, cfg).mean(1)
            best = int((r[i] + cfg.gamma * v + action_prior(legal[i:i + 1], cfg)[0]).argmax())
            if legal[i].sum() > 1:
                assert best != 2 or legal[i, [0, 1, 3]].sum() == 0
            expected = r[i, best] + cfg.gamma * reference.value_quantiles(agent.target_net, x[best:best + 1], cfg)[0]
            assert torch.allclose(targets[i], cfg.gamma * expected, atol=1e-5)   # γ^(n-1), n=2


# ── Acting ───────────────────────────────────────────────────────────

def test_select_actions_matches_the_reference(monkeypatch):
    agent = make_agent()
    game = FastGame2048(200, seed=5)
    monkeypatch.setattr(agent.acting_net, "reset_noise", lambda: None)
    for _ in range(20):
        boards = torch.from_numpy(unpack(game.boards).astype(np.int64))
        actions = agent.select_actions(game)
        with torch.no_grad():
            expected = reference.greedy_actions(agent.acting_net, boards, agent.cfg)
        assert np.array_equal(actions, expected.numpy())
        _, _, dones = game.step(actions)
        game.reset(np.flatnonzero(dones))


def test_epsilon_greedy_plays_legal_moves_and_avoids_down():
    agent = make_agent(use_noisy_nets=False)
    assert agent.epsilon == 1.0
    game = FastGame2048(100, seed=5)
    seen = np.zeros(4, dtype=int)
    for _ in range(40):
        actions = agent.select_actions(game)
        legal = game.legal
        assert legal[np.arange(100), actions].all()
        assert not legal[actions == 2][:, [0, 1, 3]].any()
        seen += np.bincount(actions, minlength=4)
        _, _, dones = game.step(actions)
        game.reset(np.flatnonzero(dones))
    assert seen[0] > 1.5 * seen[3] and seen[1] > 1.5 * seen[3]


# ── Whole workflow ───────────────────────────────────────────────────

def play(agent, moves):
    game = FastGame2048(agent.cfg.num_envs, seed=2)
    for _ in range(moves):
        actions = agent.select_actions(game)
        reached, merged, dones = game.step(actions)
        agent.store_batch(reached, merged / 16, game.boards, dones)
        game.reset(np.flatnonzero(dones))


@pytest.mark.parametrize("device", DEVICES)
def test_updates_run_in_the_background(device):
    agent = make_agent(device)
    play(agent, 60)
    before = weights_of(agent.acting_net)
    priorities = agent.replay_buffer.tree.tree.copy()

    agent.start_train_step(with_loss=True)
    assert agent.train_steps == 1
    assert torch.equal(weights_of(agent.acting_net), before)      # moves still use the old weights
    agent.prepare_next_batch()
    loss = agent.finish_train_step()
    assert np.isfinite(loss) and agent.last_loss == loss
    assert not torch.equal(weights_of(agent.acting_net), before)
    assert torch.equal(weights_of(agent.acting_net), weights_of(agent.online_net))
    assert not np.array_equal(agent.replay_buffer.tree.tree, priorities)

    agent.start_train_step()                                      # loss is not read back every step
    assert agent.finish_train_step() is None and agent.finish_train_step() is None


@pytest.mark.parametrize("device", DEVICES)
def test_save_load_and_keep_training(device, tmp_path, rng):
    agent = make_agent(device)
    play(agent, 60)
    for _ in range(3):
        agent.train_step()
    path = str(tmp_path / "ckpt.pt")
    agent.start_train_step()
    agent.save(path)                                              # waits for the update in progress

    other = make_agent(device)
    other.load(path)
    assert (other.total_steps, other.train_steps) == (240, 4)
    for name in ("online_net", "target_net", "acting_net"):
        assert torch.equal(weights_of(getattr(other, name)), weights_of(getattr(agent, name)))
    saved = weights_of(other.online_net)
    play(other, 60)
    other.train_step()
    assert not torch.equal(weights_of(other.online_net), saved)   # loading kept the weights trainable

    policy = Policy.load(path)
    assert policy.cfg.num_quantiles == 51 and policy.cfg.value_target == "afterstate"
    board = random_board(rng)
    assert policy.select_action(board) in range(4)
    assert policy.select_action(board) == agent.select_action(board)
