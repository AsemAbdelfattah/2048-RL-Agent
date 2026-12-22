"""
The hint-free version, checked against slow code written straight from the
definitions in tile_chances.py, with moves played by game.py.
"""

import json
import math
from copy import deepcopy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import tile_chances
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
TILE_VALUES = [2 ** k for k in range(1, 16)]


# ── The definitions, one board at a time ─────────────────────────────

def network(net, board):
    device = next(net.parameters()).device
    with torch.no_grad():
        x = torch.from_numpy(to_log2(board))[None].to(device)
        return net(encode_boards_gpu_log2(x))[0].cpu().double().tolist()


def plain_chances(out, board):
    return [1.0 if board.max() >= tile else 1 / (1 + math.exp(-out[k])) for k, tile in enumerate(TILE_VALUES)]


def plain_value(net, board, cfg):
    out = network(net, board)
    return (sum(plain_chances(out, board)) if cfg.learn_tiles else 0) + cfg.points_share * out[15]


def plain_moves(board):
    """{action: (afterstate, points)} for the legal moves of a raw board."""
    moves = {a: Game2048._move(board, a) for a in range(4)}
    return {a: (after, points) for a, (after, points) in moves.items() if not np.array_equal(after, board)}


def plain_target(online, target, board, points_so_far, cfg):
    moves = plain_moves(board)
    if not moves:
        return [float(board.max() >= t) for t in TILE_VALUES] + [points_so_far]
    scores = {a: cfg.points_share * points / 1000 + plain_value(online, after, cfg)
              for a, (after, points) in moves.items()}
    after, points = moves[max(scores, key=scores.get)]
    out = network(target, after)
    return plain_chances(out, after) + [points_so_far + points / 1000 + out[15]]


def plain_loss(outputs, targets, boards, weights, cfg):
    """Mean over the batch of weight × (cross-entropy of unreached tiles + share · ½ points error²)."""
    total = 0
    for out, target, board, weight in zip(outputs, targets, boards, weights):
        if cfg.learn_tiles:
            for k, tile in enumerate(TILE_VALUES):
                if board.max() < tile:
                    total = total + weight * F.binary_cross_entropy_with_logits(out[k], target[k])
        total = total + weight * cfg.points_share * 0.5 * (out[15] - target[15]) ** 2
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


def make_big_chances(net):
    """Spread the outputs out so that errors in any of them would show."""
    with torch.no_grad():
        net.value_stream[-1].weight_mu.normal_(0, 0.3)
        net.value_stream[-1].bias_mu[:15] = torch.linspace(3, -3, 15)
        net.value_stream[-1].bias_mu[15] = 0.7


# ── Chances and scores ───────────────────────────────────────────────

def test_reached_tiles_are_certain():
    boards = torch.zeros(2, 4, 4, dtype=torch.uint8)
    boards[0, 2, 1], boards[0, 0, 0] = 5, 3     # largest tile 32
    boards[1, 3, 3] = 15                        # 32768
    p = tile_chances.chances(torch.zeros(2, 16), boards)
    assert p[0].tolist() == [1.0] * 5 + [0.5] * 10
    assert p[1].tolist() == [1.0] * 15


def test_new_network_expects_few_tiles_beyond_the_board():
    net = make_agent().online_net
    boards = torch.randint(0, 5, (50, 4, 4))
    out = net.eval()(encode_boards_gpu_log2(boards))
    p = tile_chances.chances(out, boards)
    assert (p[tile_chances.reached(boards)] == 1).all() and p[~tile_chances.reached(boards)].max() < 0.02
    assert (out[:, 15] == 0).all()


@pytest.mark.parametrize("preset", PRESETS)
def test_moves_match_the_definition(preset, monkeypatch):
    agent = make_agent(preset)
    make_big_chances(agent.acting_net)
    monkeypatch.setattr(agent.acting_net, "reset_noise", lambda: None)
    game = FastGame2048(30, seed=5)
    for _ in range(4):
        actions = agent.select_actions(game)
        for board, action in zip(raw(game.boards), actions):
            scores = {a: agent.cfg.points_share * points / 1000 + plain_value(agent.acting_net, after, agent.cfg)
                      for a, (after, points) in plain_moves(board).items()}
            assert scores[action] == pytest.approx(max(scores.values()), abs=1e-5)
        for _ in range(12):
            _, _, dones = game.step(game.legal.argmax(axis=1))
            game.reset(np.flatnonzero(dones))


# ── Learning ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("preset", PRESETS)
def test_updates_match_the_definition(preset, device, monkeypatch):
    """Targets, loss, priorities and weights after each of three updates on self-play data."""
    monkeypatch.setattr("agent.resample_noise", lambda layers: None)
    agent = make_agent(preset, device)
    play(agent, 200)
    make_big_chances(agent.online_net)
    cfg, buf = agent.cfg, agent.replay_buffer
    online, target = deepcopy(agent.online_net), deepcopy(agent.target_net)
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg.learning_rate)
    seen = {}
    monkeypatch.setattr(buf, "update_priorities", lambda i, td: seen.update(td=td))
    finished = np.flatnonzero(buf.dones[:len(buf)])
    assert len(finished) >= 8
    start = torch.cat([p.detach().flatten() for p in online.parameters()])

    for step in range(3):
        i = np.concatenate([finished[step:step + 4], np.arange(step, 700, 25)])
        weights = np.linspace(0.2, 1, len(i), dtype=np.float32)
        agent._next_batch = agent.make_batch(i, buf.afterstates[i], buf.returns[i], buf.boot_boards[i],
                                             buf.dones[i], weights)
        loss = agent.train_step()

        targets = [plain_target(online, target, board, float(ret), cfg)
                   for board, ret in zip(raw(buf.boot_boards[i]), buf.returns[i])]
        t = torch.tensor(targets, dtype=torch.float32, device=device)
        boards = raw(buf.afterstates[i])
        out = online(encode_boards_gpu_log2(torch.from_numpy(to_log2(boards)).to(device)))
        expected = plain_loss(out, t, boards, torch.from_numpy(weights).to(device), cfg)
        optimizer.zero_grad()
        expected.backward()
        torch.nn.utils.clip_grad_norm_(online.parameters(), cfg.max_grad_norm)
        optimizer.step()
        for tp, op in zip(target.parameters(), online.parameters()):
            tp.data.lerp_(op.data, cfg.tau)

        assert loss == pytest.approx(expected.item(), rel=1e-4)
        p = np.array([plain_chances(o, b) + [o[15]] for o, b in zip(out.detach().cpu().double().tolist(), boards)])
        use = np.array([float(cfg.learn_tiles)] * 15 + [cfg.points_share])
        np.testing.assert_allclose(seen["td"], (np.abs(p - t.cpu().numpy()) * use).sum(1), rtol=1e-3, atol=1e-4)

    ours, theirs = (torch.cat([p.detach().flatten() for p in net.parameters()]) for net in (agent.online_net, online))
    assert (theirs - start).norm() > 0
    assert (ours - theirs).norm() < 0.01 * (theirs - start).norm()


def test_a_finished_game_teaches_exactly_the_tiles_it_reached():
    agent = make_agent()
    stuck = np.array([[2, 4, 2, 4], [4, 64, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
    packed = pack(to_log2(stuck)[None])
    batch = agent.make_batch(None, packed, np.array([0.25]), packed, np.ones(1), np.ones(1))
    assert agent.td_targets(batch)[0].tolist() == [1.0] * 6 + [0.0] * 9 + [0.25]


# ── No hints ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("preset", PRESETS)
def test_every_direction_is_treated_the_same(preset):
    """With a network that sees no difference, legal moves differ only by their points."""
    agent = make_agent(preset)
    assert agent.cfg.hints() == []
    game = FastGame2048(300, seed=1)
    for _ in range(40):
        _, _, dones = game.step(game.legal.argmax(axis=1))
        game.reset(np.flatnonzero(dones))
    batch = agent.make_batch(None, game.boards, np.zeros(300), game.boards, np.zeros(300), np.ones(300))
    expected = np.where(game.legal, agent.cfg.points_share * game.merge_scores / 1000, -np.inf)
    np.testing.assert_allclose(batch.numbers[:, :4], expected, rtol=1e-6)


def test_random_exploration_has_no_favourite_direction():
    agent = make_agent(use_noisy_nets=False, num_envs=20_000)
    game = FastGame2048(20_000, seed=1)
    game.boards[:] = game.boards[np.flatnonzero(game.legal.all(axis=1))[0]]
    game.afterstates, game.merge_scores = expand(game.boards)
    share = np.bincount(agent.select_actions(game), minlength=4) / 20_000
    assert np.abs(share - 0.25).max() < 0.02


@pytest.mark.parametrize("bad", [dict(block_down=True), dict(shape_corner_weight=0.5), dict(gamma=0.99),
                                 dict(points_share=0.0, learn_tiles=False), dict(reward_mode="log")])
def test_hints_and_contradictions_are_refused(bad):
    with pytest.raises(ValueError):
        DQNAgent(Config(**{**PRESETS["hint-free"], "device": "cpu", **bad}))


# ── Playing ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("preset", PRESETS)
def test_lookahead_matches_the_definition(preset, rng):
    agent = make_agent(preset)
    make_big_chances(agent.online_net)
    policy = Policy.from_agent_net(agent.online_net, agent.cfg)
    net, cfg, ended = policy.net, agent.cfg, 0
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
            after, points = moves[a]
            expected, empty = 0.0, np.argwhere(after == 0)
            for r, c in empty:
                for tile, chance in ((2, 0.9), (4, 0.1)):
                    nxt = after.copy()
                    nxt[r, c] = tile
                    replies = [cfg.points_share * pts / 1000 + plain_value(net, x, cfg)
                               for x, pts in plain_moves(nxt).values()]
                    ended += not replies
                    over = float(sum(nxt.max() >= t for t in TILE_VALUES)) if cfg.learn_tiles else 0.0
                    expected += chance / len(empty) * (max(replies) if replies else over)
            assert scores[a].item() == pytest.approx(cfg.points_share * points / 1000 + expected, abs=1e-4)
    assert ended > 0  # some successors really were game over


def test_a_run_stops_at_its_move_limit_resumes_and_plays_in_the_web_app(tmp_path):
    cfg = Config(**{**PRESETS["hint-free"], **dict(device="cpu", num_envs=4, max_moves=1200, min_replay_size=64,
                                                   batch_size=32, replay_buffer_size=1024, train_freq=32,
                                                   save_freq=4, eval_games=1, seed=1)})
    run = tmp_path / "run"
    trainer.train(cfg, run_dir=str(run))
    stats = json.loads((run / "training_stats.json").read_text())
    assert stats["total_steps"] == 1200 and stats["train_steps"] > 30 and np.isfinite(stats["losses"]).all()

    cfg.max_moves = 2000
    trainer.train(cfg, run_dir=str(run), resume=True)
    assert json.loads((run / "training_stats.json").read_text())["total_steps"] == 2000

    from inference import InferenceAgent
    for depth in (0, 1):
        web = InferenceAgent(str(run / "checkpoints" / "dqn_final.pt"), depth=depth)
        assert web.policy.cfg.value_target == "tile_chances"
        assert web.select_action(np.array([[2, 4, 8, 16], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])) == 2
