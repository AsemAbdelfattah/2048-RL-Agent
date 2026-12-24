"""
The hint-free version, checked against slow code written straight from the
definitions in board_total.py, with moves played by game.py.
"""

import json
import math
from copy import deepcopy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import board_total
import mlx_learner
import train as trainer
from agent import DQNAgent
from config import PRESETS, Config
from conftest import random_board
from fast_game import FastGame2048, expand, pack, unpack
from game import Game2048
from model import encode_boards_gpu_log2
from policy import Policy
from rewards import to_log2, to_raw

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
LEARNERS = DEVICES + (["mlx"] if mlx_learner.why_not(Config(**PRESETS["hint-free"])) is None else [])
MARKS = [32 * 2 ** (j / 16) for j in range(177)]  # 32 … 65,536


# ── The definitions, one board at a time ─────────────────────────────

def network(net, board):
    device = next(net.parameters()).device
    with torch.no_grad():
        x = torch.from_numpy(to_log2(board))[None].to(device)
        return net(encode_boards_gpu_log2(x))[0].cpu().double().tolist()


def plain_chances(out, board):
    return [1.0 if board.sum() >= m - 1e-6 else 1 / (1 + math.exp(-o)) for m, o in zip(MARKS, out)]


def plain_score(chances):
    """Expected final total in thousands: each mark's chance times its distance from the one before."""
    return sum(p * (m - before) for p, m, before in zip(chances, MARKS, [0] + MARKS)) / 1000


def plain_value(net, board):
    return plain_score(plain_chances(network(net, board), board))


def plain_moves(board):
    """{action: afterstate} for the legal moves of a raw board."""
    moves = {a: Game2048._move(board, a)[0] for a in range(4)}
    return {a: after for a, after in moves.items() if not np.array_equal(after, board)}


def plain_target(online, target, board):
    moves = plain_moves(board)
    if not moves:
        return [float(board.sum() >= m - 1e-6) for m in MARKS]
    after = moves[max(moves, key=lambda a: plain_value(online, moves[a]))]
    return plain_chances(network(target, after), after)


def plain_loss(outputs, targets, boards, weights):
    """Mean over the batch of weight × cross-entropy of the marks not reached yet / 16."""
    total = 0
    for out, target, board, weight in zip(outputs, targets, boards, weights):
        ahead = torch.tensor([board.sum() < m - 1e-6 for m in MARKS], device=out.device)
        total = total + weight * F.binary_cross_entropy_with_logits(out[ahead], target[ahead], reduction="sum") / 16
    return total / len(outputs)


# ── Helpers ──────────────────────────────────────────────────────────

def make_agent(preset="hint-free", device="cpu", **overrides):
    torch.manual_seed(0)
    np.random.seed(0)
    return DQNAgent(Config(**{**PRESETS[preset], **dict(device=device, replay_buffer_size=2048, batch_size=32,
                                                        num_envs=4), **overrides}))


def play(agent, moves):
    game = FastGame2048(agent.cfg.num_envs, seed=2)
    for _ in range(moves):
        reached, merged, dones = game.step(agent.select_actions(game))
        agent.store_batch(reached, merged * agent.cfg.reward_scale, game.boards, dones)
        game.reset(np.flatnonzero(dones))


def raw(packed):
    return to_raw(unpack(packed).astype(np.int64))


def spread_out(net):
    """Give the outputs very different values so that errors in any of them would show."""
    with torch.no_grad():
        net.value_stream[-1].weight.normal_(0, 0.3)
        net.value_stream[-1].bias[:] = torch.linspace(3, -6, 177)


# ── Marks, chances and scores ────────────────────────────────────────

@pytest.mark.parametrize("device", DEVICES)
def test_marks_count_from_exactly_their_total(device):
    for power in range(5, 16):
        exact = np.zeros((4, 4), dtype=np.int64)
        exact[1, 2] = 2 ** power
        below = np.zeros((4, 4), dtype=np.int64)
        below.flat[:power - 1] = [2 ** k for k in range(1, power)]  # 2 + 4 + … = 2^power − 2
        boards = torch.from_numpy(to_log2(np.stack([exact, below])).astype(np.uint8)).to(device)
        counts = board_total.reached(boards).sum(dim=1).tolist()
        assert counts == [sum(b.sum() >= m - 1e-6 for m in MARKS) for b in (exact, below)]
        assert counts[0] == 16 * (power - 5) + 1 > counts[1]


def test_score_is_the_final_total_when_the_future_is_certain():
    board = torch.zeros(1, 4, 4, dtype=torch.uint8)
    board[0, 0, 0] = 6  # 64
    for last in (40, 96, 176):
        out = torch.where(torch.arange(177) <= last, 50.0, -50.0)[None]
        assert board_total.score(out, board).item() == pytest.approx(MARKS[last] / 1000, rel=1e-5)
    assert board_total.final_score(board).item() == pytest.approx(0.064)


def test_new_network_halves_its_hopes_with_every_doubling():
    agent = make_agent()
    boards = torch.zeros(50, 4, 4, dtype=torch.long)
    boards[:, 0] = torch.randint(0, 3, (50, 4))
    p = board_total.chances(agent.online_net(encode_boards_gpu_log2(boards)), boards)
    np.testing.assert_allclose(p.detach(), np.tile([1 / (1 + m / 32) for m in MARKS], (50, 1)), rtol=1e-4)


def test_moves_match_the_definition():
    agent = make_agent()
    agent.train_steps = 1  # before the first update moves are random
    spread_out(agent.acting_net)
    game = FastGame2048(30, seed=5)
    for _ in range(4):
        actions = agent.select_actions(game)
        best = Policy.from_agent_net(agent.acting_net, agent.cfg).best_moves(unpack(game.boards))
        for board, action, other in zip(raw(game.boards), actions, best):
            scores = {a: plain_value(agent.acting_net, after) for a, after in plain_moves(board).items()}
            assert scores[action] == pytest.approx(max(scores.values()), rel=1e-5)
            assert scores[other] == pytest.approx(max(scores.values()), rel=1e-5)
        for _ in range(12):
            _, _, dones = game.step(game.legal.argmax(axis=1))
            game.reset(np.flatnonzero(dones))


# ── Learning ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("device", LEARNERS)
def test_updates_match_the_definition(device, monkeypatch):
    """Targets, loss, priorities and weights after each of three updates on self-play data."""
    agent = make_agent(device=device)
    device = agent.device
    play(agent, 200)
    spread_out(agent.online_net)
    cfg, buf = agent.cfg, agent.replay_buffer
    online, target = deepcopy(agent.online_net), deepcopy(agent.target_net)
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg.learning_rate)
    seen = {}
    monkeypatch.setattr(buf, "update_priorities", lambda i, td: seen.update(td=td))
    finished = np.flatnonzero(buf.dones[:len(buf)])
    assert len(finished) >= 8
    unchanged = deepcopy(online), deepcopy(target)

    for step in range(3):
        i = np.concatenate([finished[step:step + 4], np.arange(step, 700, 25)])
        weights = np.linspace(0.2, 1, len(i), dtype=np.float32)
        agent._next_batch = agent.make_batch(i, buf.afterstates[i], buf.returns[i], buf.boot_boards[i],
                                             buf.dones[i], weights)
        loss = agent.train_step()

        t = torch.tensor([plain_target(online, target, board) for board in raw(buf.boot_boards[i])],
                         dtype=torch.float32, device=device)
        boards = raw(buf.afterstates[i])
        out = online(encode_boards_gpu_log2(torch.from_numpy(to_log2(boards)).to(device)))
        expected = plain_loss(out, t, boards, torch.from_numpy(weights).to(device))
        optimizer.zero_grad()
        expected.backward()
        torch.nn.utils.clip_grad_norm_(online.parameters(), cfg.max_grad_norm)
        optimizer.step()
        for tp, op in zip(target.parameters(), online.parameters()):
            tp.data.lerp_(op.data, cfg.tau)

        assert loss == pytest.approx(expected.item(), rel=1e-4)
        p = np.array([plain_chances(o, b) for o, b in zip(out.detach().cpu().double().tolist(), boards)])
        priorities = [plain_score(row) for row in np.abs(p - t.cpu().numpy())]
        np.testing.assert_allclose(seen["td"], priorities, rtol=1e-3, atol=1e-4)

    agent.sync_networks()
    for net, expected in ((agent.online_net, online), (agent.target_net, target), (agent.acting_net, online)):
        ours, theirs, before = (torch.cat([p.detach().flatten().cpu() for p in n.parameters()])
                                for n in (net, expected, unchanged[expected is target]))
        assert (theirs - before).norm() > 0
        assert (ours - theirs).norm() < 0.01 * (theirs - before).norm()


def test_a_finished_game_teaches_exactly_the_marks_it_reached():
    agent = make_agent()
    stuck = np.array([[2, 4, 2, 4], [4, 64, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
    packed = pack(to_log2(stuck)[None])
    batch = agent.make_batch(None, packed, np.zeros(1), packed, np.ones(1), np.ones(1))
    assert agent.td_targets(batch)[0].tolist() == [float(stuck.sum() >= m) for m in MARKS]


# ── No hints, no noise ───────────────────────────────────────────────

@pytest.mark.parametrize("preset", ["hint-free", "hint-free-points"])
def test_every_direction_is_treated_the_same(preset):
    """With a network that sees no difference, legal moves differ only by their points, if those count."""
    agent = make_agent(preset)
    assert agent.cfg.hints() == []
    game = FastGame2048(300, seed=1)
    for _ in range(40):
        _, _, dones = game.step(game.legal.argmax(axis=1))
        game.reset(np.flatnonzero(dones))
    batch = agent.make_batch(None, game.boards, np.zeros(300), game.boards, np.zeros(300), np.ones(300))
    points = game.merge_scores / 1000 if preset == "hint-free-points" else np.zeros((300, 4))
    np.testing.assert_allclose(batch.numbers[:, :4], np.where(game.legal, points, -np.inf), rtol=1e-6)


def test_moves_are_random_until_the_first_update_and_repeatable_after_it():
    agent = make_agent(num_envs=20_000)
    game = FastGame2048(20_000, seed=1)
    game.boards[:] = game.boards[np.flatnonzero(game.legal.all(axis=1))[0]]
    game.afterstates, game.merge_scores = expand(game.boards)
    share = np.bincount(agent.select_actions(game), minlength=4) / 20_000
    assert np.abs(share - 0.25).max() < 0.02  # no favourite direction

    agent.train_steps = 1
    spread_out(agent.acting_net)
    assert len(set(agent.select_actions(game))) == 1  # the same board always gets the same move


@pytest.mark.parametrize("bad", [dict(block_down=True), dict(shape_corner_weight=0.5), dict(gamma=0.99),
                                 dict(reward_scale=0.001), dict(reward_mode="log")])
def test_hints_and_contradictions_are_refused(bad):
    with pytest.raises(ValueError):
        DQNAgent(Config(**{**PRESETS["hint-free"], "device": "cpu", **bad}))


# ── Playing ──────────────────────────────────────────────────────────

def test_lookahead_matches_the_definition(rng):
    agent = make_agent()
    spread_out(agent.online_net)
    policy = Policy.from_agent_net(agent.online_net, agent.cfg)
    net, ended = policy.net, 0
    for _ in range(12):
        board = random_board(rng, max_log2=9, fill=1.0)  # full, so the game can end next move
        moves = plain_moves(board)
        if not moves:
            continue
        scores = policy._depth1_scores(torch.from_numpy(to_log2(board)))
        for a in range(4):
            if a not in moves:
                assert scores[a] == -math.inf
                continue
            expected, empty = 0.0, np.argwhere(moves[a] == 0)
            for r, c in empty:
                for tile, chance in ((2, 0.9), (4, 0.1)):
                    nxt = moves[a].copy()
                    nxt[r, c] = tile
                    replies = [plain_value(net, x) for x in plain_moves(nxt).values()]
                    ended += not replies
                    over = plain_score([float(nxt.sum() >= m - 1e-6) for m in MARKS])
                    expected += chance / len(empty) * (max(replies) if replies else over)
            assert scores[a].item() == pytest.approx(expected, rel=1e-5)
    assert ended > 0  # some successors really were game over


def test_a_run_stops_at_its_move_limit_extends_and_plays_in_the_web_app(tmp_path):
    cfg = Config(**{**PRESETS["hint-free"], **dict(device="cpu", num_envs=4, max_moves=1200, min_replay_size=64,
                                                   batch_size=32, replay_buffer_size=1024, train_freq=32,
                                                   lr_total_steps=37, save_freq=4, eval_games=5, seed=1)})
    run = tmp_path / "run"
    trainer.train(cfg, run_dir=str(run))
    stats = json.loads((run / "training_stats.json").read_text())
    assert stats["total_steps"] == 1200 and stats["train_steps"] > 30 and np.isfinite(stats["losses"]).all()
    assert all(e["games"] == 5 for e in stats["evals"]) and stats["evals"]

    cfg.max_moves, cfg.lr_total_steps = 2000, 62
    trainer.train(cfg, run_dir=str(run), resume=True)
    assert json.loads((run / "training_stats.json").read_text())["total_steps"] == 2000
    saved = json.loads((run / "config.json").read_text())  # a later plain --resume keeps the new length
    assert (saved["max_moves"], saved["lr_total_steps"]) == (2000, 62)

    from inference import InferenceAgent
    for depth in (0, 1):
        web = InferenceAgent(str(run / "checkpoints" / "dqn_final.pt"), depth=depth)
        assert web.policy.cfg.value_target == "board_total"
        assert web.select_action(np.array([[2, 4, 8, 16], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])) == 2
