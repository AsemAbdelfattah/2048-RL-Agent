import numpy as np
import pytest
import torch

from agent import DQNAgent, NStepAccumulator
from config import Config
from conftest import random_board
from rewards import action_prior, all_action_rewards, to_log2


def step(i, done=False):
    """A fake step whose state/reward encode its index."""
    s = np.full((4, 4), i)
    return (s, i % 4, float(i), s + 100, done, np.ones(4))


def test_nstep_excludes_the_reward_that_produced_the_afterstate():
    acc = NStepAccumulator(n=3, gamma=0.5)
    assert acc.push(*step(1)) == []
    assert acc.push(*step(2)) == []
    (out,) = acc.push(*step(3))
    state, action, ret, boot, done, _ = out
    assert state[0, 0] == 1 and action == 1
    assert ret == pytest.approx(2 + 0.5 * 3)   # r_{t+1} + γ r_{t+2}; r_t = 1 excluded
    assert boot[0, 0] == 103 and not done      # bootstrap from s_{t+3}


def test_nstep_one_step_has_no_return():
    acc = NStepAccumulator(n=1, gamma=0.9)
    (out,) = acc.push(*step(5))
    assert out[2] == 0.0 and out[3][0, 0] == 105


def test_nstep_flush_at_game_end():
    acc = NStepAccumulator(n=5, gamma=0.5)
    acc.push(*step(1))
    acc.push(*step(2))
    out = acc.push(*step(3, done=True))
    assert [t[2] for t in out] == pytest.approx([2 + 0.5 * 3, 3, 0])
    assert all(t[4] for t in out)
    assert acc.buffer == []


@pytest.fixture
def agent():
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = Config(device="cpu", use_noisy_nets=False, fc_dropout=0.0, num_quantiles=5,
                 replay_buffer_size=512, batch_size=32, num_envs=4, n_step_returns=2)
    return DQNAgent(cfg)


def test_td_target_terminal_is_return_only(agent):
    boards = torch.from_numpy(np.stack([to_log2(random_board(np.random.RandomState(i))) for i in range(3)]))
    returns = torch.tensor([1.0, 2.0, 3.0])
    targets = agent.td_targets(returns, boards, torch.ones(3), torch.ones(3, 4))
    assert torch.allclose(targets, returns.unsqueeze(1).expand(3, 5))


def test_td_target_follows_the_playing_rules(agent):
    cfg = agent.cfg
    rng = np.random.RandomState(1)
    boards = torch.from_numpy(np.stack([to_log2(random_board(rng)) for _ in range(16)]))
    after, scores = agent.slide_table, agent.score_table
    from gpu_game import compute_afterstates
    all_after, all_scores = compute_afterstates(boards, after, scores)
    legal = (all_after != boards.unsqueeze(1)).flatten(2).any(2).float()
    keep = legal.sum(1) > 0
    boards, all_after, all_scores, legal = boards[keep], all_after[keep], all_scores[keep], legal[keep]

    targets = agent.td_targets(torch.zeros(len(boards)), boards, torch.zeros(len(boards)), legal)

    with torch.no_grad():
        r = all_action_rewards(all_scores, cfg)
        for i in range(len(boards)):
            v = agent._value_quantiles(agent.online_net, all_after[i]).mean(1)
            best = int((r[i] + cfg.gamma * v + action_prior(legal[i:i + 1], cfg)[0]).argmax())
            if legal[i].sum() > 1:
                assert best != 2 or legal[i, [0, 1, 3]].sum() == 0
            expected = r[i, best] + cfg.gamma * agent._value_quantiles(agent.target_net, all_after[i, best:best + 1])[0]
            assert torch.allclose(targets[i], cfg.gamma * expected, atol=1e-5)   # γ^(n-1), n=2


def test_train_step_runs_and_saves(agent, tmp_path):
    rng = np.random.RandomState(2)
    n = agent.cfg.num_envs
    for _ in range(40):
        states = np.stack([to_log2(random_board(rng)) for _ in range(n)])
        nxt = np.stack([to_log2(random_board(rng)) for _ in range(n)])
        agent.store_batch(states, rng.randint(0, 4, n), rng.random_sample(n), nxt,
                          rng.random_sample(n) < 0.05, np.ones((n, 4), dtype=np.float32))
    for _ in range(3):
        agent.train_step()
    assert np.isfinite(agent.last_loss)

    path = tmp_path / "ckpt.pt"
    agent.save(str(path))
    from policy import Policy
    policy = Policy.load(str(path))
    assert policy.cfg.num_quantiles == 5 and policy.cfg.value_target == "afterstate"
    assert policy.select_action(random_board(rng)) in range(4)
