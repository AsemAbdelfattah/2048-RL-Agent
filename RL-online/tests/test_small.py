"""
The preset "small": the published recipe with a quarter of the weights and five
changes. Each change is checked against a version written separately here.
"""

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import train as trainer
from config import PRESETS, Config
from fast_game import FastGame2048, expand, one_view, pack, reseed, unpack
from model import DQN
from model import one_view as one_view_torch
from policy import Policy
from published import PublishedAgent, muon_direction
from test_published import LEARNERS, play


def tiny(**overrides):
    """The preset with a network of 1/8 the width."""
    return Config(**{**PRESETS["small"], **dict(device="cpu", network_width=1 / 8, num_envs=8, batch_size=32,
                                                train_freq=32, seed=1), **overrides})


def make_agent(device="cpu", **overrides):
    torch.manual_seed(0)
    return PublishedAgent(tiny(device=device, **overrides))


def some_boards(n, seed=0):
    return np.random.default_rng(seed).integers(0, 16, (n, 4, 4)).astype(np.uint8)


def test_preset():
    cfg = Config(**PRESETS["small"])
    cfg.check()
    assert cfg.hints() == [] and cfg.published
    assert sum(p.numel() for p in DQN(cfg).parameters()) == 730_241            # a quarter of the paper's 2,902,273


# ── Turned and mirrored boards ───────────────────────────────────────

def test_one_view_is_the_largest_of_the_eight():
    boards = some_boards(500)
    views = np.stack([np.rot90(side, k, (1, 2)) for side in (boards, boards[:, :, ::-1]) for k in range(4)])
    codes = np.stack([pack(v) for v in views])
    expected = codes.max(axis=0)
    for code in codes:                                                         # whichever view comes in
        np.testing.assert_array_equal(one_view(code), expected)
    np.testing.assert_array_equal(one_view(codes), np.tile(expected, (8, 1)))  # and in any shape
    np.testing.assert_array_equal(one_view_torch(torch.from_numpy(boards)).numpy(), unpack(expected))


@pytest.mark.parametrize("device", LEARNERS)
def test_a_turned_board_has_the_same_value(device):
    agent = make_agent(device)
    play(agent, 100)
    policy, boards = Policy.from_agent_net(agent.acting_net, agent.cfg), torch.from_numpy(some_boards(50).astype(np.int64))
    value = policy.values(boards)
    for turned in (torch.rot90(boards, 1, (1, 2)), boards.flip(2)):
        assert torch.equal(policy.values(turned), value)


# ── Starting over from the middle ────────────────────────────────────

def test_restarts_begin_in_the_middle_of_the_last_play():
    game, rng = FastGame2048(40, seed=3, restart_share=0.25), np.random.default_rng(0)
    played, late, opening = [[] for _ in range(40)], 0, 0
    for _ in range(3000):
        for i, board in enumerate(game.boards):
            played[i].append(int(board))
        moves = np.array([rng.choice(np.flatnonzero(legal)) for legal in game.legal])
        over = np.flatnonzero(game.step(moves)[2])
        game.reset(over)
        for i in over:
            tiles = (unpack(game.boards[[i]]) > 0).sum()
            if i >= 30 and len(played[i]) > 10:
                late += 1
                assert game.boards[i] == played[i][len(played[i]) // 2] and not game.from_opening[i]
            else:
                opening += 1
                assert tiles == 2 and game.from_opening[i]
            assert game.scores[i] == 0
            played[i] = []
        np.testing.assert_array_equal(game.legal.any(axis=1), True)
    assert late > 100 and opening > 100


def test_long_games_can_restart_too():
    """The record of a play grows when it gets longer than expected."""
    game = FastGame2048(4, seed=0, restart_share=0.5)
    game._played = game._played[:4]
    boards = []
    for _ in range(50):
        boards.append(game.boards.copy())
        game._remember_boards()
        game.boards = game.boards + np.uint64(1)
    assert len(game._played) >= 50
    game.reset(np.array([0, 3]))
    assert game.boards[3] == boards[25][3] and (unpack(game.boards[[0]]) > 0).sum() == 2


def test_games_can_be_saved_and_continued(tmp_path):
    def advance(game, moves):
        for _ in range(moves):
            over = game.step(game.legal.argmax(axis=1))[2]
            game.reset(np.flatnonzero(over))
    one, path = FastGame2048(20, seed=3, restart_share=0.5), str(tmp_path / "games.npz")
    advance(one, 700)
    one.save(path)
    two = FastGame2048(20, seed=8, restart_share=0.5)
    two.load(path)
    for game in (one, two):
        reseed(5)
        advance(game, 700)
    np.testing.assert_array_equal(one.boards, two.boards)
    np.testing.assert_array_equal(one.scores, two.scores)
    np.testing.assert_array_equal(one.from_opening, two.from_opening)
    with pytest.raises(ValueError):
        FastGame2048(20, seed=0).load(path)


def test_a_resumed_run_goes_on_with_its_games(tmp_path, monkeypatch):
    """Learning from new games only made the network forget the late positions."""
    cfg, run, seen = tiny(max_moves=4000, eval_games=0, num_envs=16), tmp_path / "run", []
    trainer.train(cfg, run_dir=str(run))
    with np.load(run / "checkpoints" / trainer.GAMES_FILE) as file:
        saved = dict(file)                                                     # the next run writes over it
    restore = trainer._restore_games
    monkeypatch.setattr(trainer, "_restore_games", lambda agent, cfg, game: (restore(agent, cfg, game), seen.append(game.boards.copy())))
    monkeypatch.setattr(trainer, "WARM_UP_MOVES", 150)
    cfg.max_moves = 4500
    trainer.train(cfg, run_dir=str(run), resume=True)
    alive = saved["boards"][:, None] != expand(saved["boards"])[0]
    np.testing.assert_array_equal(seen[0][alive.any(axis=1)], saved["boards"][alive.any(axis=1)])
    (run / "checkpoints" / trainer.GAMES_FILE).unlink()                        # saved before games were kept
    cfg.max_moves = 5000
    trainer.train(cfg, run_dir=str(run), resume=True)
    totals = np.where(unpack(seen[1]) > 0, 2.0 ** unpack(seen[1]), 0).sum((1, 2))
    assert totals.max() > 3 * totals.min()                                     # at different stages


# ── Learning ─────────────────────────────────────────────────────────

def test_muon_evens_out_the_steps():
    rng = np.random.default_rng(0)
    for shape in ((16, 40), (40, 16), (24, 6, 2, 2)):
        m, grad = (torch.from_numpy(rng.normal(size=shape)) for _ in range(2))
        step = muon_direction(m, grad)
        matrix, momentum = step.reshape(shape[0], -1), (0.9 * m + 0.1 * grad).reshape(shape[0], -1)
        rows, columns = matrix.shape
        u, s, vt = torch.linalg.svd(momentum, full_matrices=False)
        sizes = torch.diagonal(u.T @ matrix @ vt.T) / max(1, rows / columns) ** 0.5
        big = s > 0.1 * s.max()
        assert sizes[big].min() > 0.6 and sizes.max() < 1.3                     # same directions, all about equally strong
        assert torch.allclose(u @ torch.diag(torch.diagonal(u.T @ matrix @ vt.T)) @ vt, matrix, atol=1e-6)


@pytest.mark.parametrize("device", LEARNERS)
def test_updates_follow_the_recipe(device):
    """Against PyTorch's autograd, with the network and both optimizers written out."""
    agent = make_agent(device, lr_total_steps=40)
    params = [p.detach().clone().requires_grad_() for p in agent.acting_net.parameters()]
    m, v = [torch.zeros_like(p) for p in params], [torch.zeros_like(p) for p in params]
    average, start = [p.detach().clone() for p in params], torch.cat([p.detach().flatten() for p in params])
    boards, rng = some_boards(32 * 30, seed=4), np.random.default_rng(0)
    for t in range(1, 31):
        batch, targets = boards[32 * (t - 1):32 * t], rng.uniform(0, 80, 32).astype(np.float32)
        x = F.one_hot(torch.from_numpy(unpack(one_view(pack(batch)))).long(), 16).permute(0, 3, 1, 2).float()
        for i in (0, 2):
            x = F.conv2d(x, params[i], params[i + 1]).relu()
        x = x.flatten(1)
        for i in (4, 6):
            x = (x - x.mean(1, keepdim=True)) / (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()
            x = (x @ params[i].T + params[i + 1]).relu()
        loss = ((x @ params[8].T + params[9])[:, 0] - torch.from_numpy(targets)).square().mean()
        grads = torch.autograd.grad(loss, params)
        share = agent.current_lr / 3e-3                                         # the schedule, before this update
        keep = min(0.999, t / (t + 10))
        with torch.no_grad():
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i], v[i] = 0.9 * m[i] + 0.1 * g, 0.999 * v[i] + 0.001 * g * g
                if i in (0, 2, 4, 6):
                    p -= 0.02 * share * muon_direction(m[i], g)
                else:
                    p -= 3e-3 * share * (m[i] / (1 - 0.9 ** t)) / ((v[i] / (1 - 0.999 ** t)).sqrt() + 1e-7)
                average[i] = keep * average[i] + (1 - keep) * p
        agent._push(pack(batch), targets)
        agent.start_train_step(with_loss=True)
        assert agent.finish_train_step() == pytest.approx(loss.item(), rel=2e-3)
    assert agent.current_lr < 1e-3                                              # eased down
    latest, _, _, played = (torch.from_numpy(x) for x in agent.learner.state())
    for ours, theirs in ((latest, params), (played, average)):
        theirs = torch.cat([p.detach().flatten() for p in theirs])
        assert (ours - theirs).norm() < 0.01 * (theirs - start).norm()
    assert torch.equal(played, torch.cat([p.flatten() for p in agent.acting_net.parameters()]))
    assert not torch.allclose(played, latest, atol=1e-4)


@pytest.mark.parametrize("device", LEARNERS)
def test_practice_uses_the_latest_weights_and_tests_the_average(device):
    agent = make_agent(device)
    play(agent, 300)
    latest, m, v, average = agent.learner.state()
    game = FastGame2048(200, seed=9)
    nets = {}
    for name, flat in (("latest", latest), ("average", average)):
        net = DQN(agent.cfg)
        torch.nn.utils.vector_to_parameters(torch.from_numpy(flat), net.parameters())
        nets[name] = Policy(net, agent.cfg)
    moves = {name: p.move_values(torch.from_numpy(unpack(game.boards).astype(np.int64))).numpy() for name, p in nets.items()}
    practice = agent._play(game.afterstates, game.merge_scores, game.legal)
    np.testing.assert_allclose(practice[1], moves["latest"].max(1), rtol=1e-3, atol=1e-3)
    tested = agent.best_moves(unpack(game.boards))
    np.testing.assert_allclose(moves["average"][np.arange(200), tested], moves["average"].max(1), rtol=1e-3, atol=1e-3)
    assert not np.allclose(moves["latest"].max(1), moves["average"].max(1), rtol=1e-3)


@pytest.mark.parametrize("first, second", [(a, b) for a in LEARNERS for b in LEARNERS])
def test_a_run_continues_where_it_stopped(tmp_path, first, second):
    one, two, path = make_agent(first), make_agent(second), str(tmp_path / "ckpt.pt")
    play(one, 120)
    one.save(path)
    two.load(path)
    for a, b in zip(one.learner.state(), two.learner.state()):
        np.testing.assert_array_equal(a, b)
    boards, targets = some_boards(32), np.full(32, 0.9, np.float32)
    for agent in (one, two):
        agent.learner.learn(boards, targets, 1e-3)
    for a, b in zip(one.learner.state(), two.learner.state()):
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=2e-3 * np.abs(a).max())


@pytest.mark.parametrize("device", LEARNERS)
def test_training_run(tmp_path, device):
    """A short run through train.py: only games from the opening are counted, and checkpoints play like the agent."""
    cfg = tiny(device=device, max_moves=6000, eval_games=40, save_freq=5, log_freq=5, replay_freq=10)
    run = tmp_path / "run"
    trainer.train(cfg, run_dir=str(run))
    stats = json.loads((run / "training_stats.json").read_text())
    assert stats["evals"][0]["games"] == 40 and min(stats["scores"]) > 0
    path = str(run / "checkpoints" / "dqn_final.pt")
    agent = make_agent(device)
    agent.load(path)
    boards = unpack(FastGame2048(37, seed=4).boards)
    np.testing.assert_array_equal(agent.best_moves(boards), Policy.load(path).best_moves(boards))


@pytest.mark.parametrize("bad", [dict(optimizer="sgd"), dict(average_decay=1.0), dict(restart_share=1.5),
                                 dict(published=False), dict(gamma=0.99), dict(block_down=True)])
def test_contradictions_are_refused(bad):
    with pytest.raises(ValueError):
        tiny(**bad).check()
