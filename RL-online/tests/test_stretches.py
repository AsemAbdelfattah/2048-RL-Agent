"""
The relay (stretches.py): the board total is an exact clock, every board is judged by
the network of its own stretch, practice only uses boards that were really reached,
and the values of the later network come back exactly.
"""

import json
import sys

import numpy as np
import pytest
import torch

import published
import stretches
from config import PRESETS, Config
from fast_game import FastGame2048, expand, next_boards, one_view, unpack
from model import encode_boards_gpu_log2
from policy import RelayPolicy
from published import PublishedAgent
from stretches import LIMIT, Relay, StretchAgent, StretchGames, board_totals, frozen, openings, play_on

LEARNERS = ["cpu"] + (["mlx"] if published.mx is not None and published.mx.metal.is_available() else [])
TINY = dict(network_width=1 / 8, num_envs=64, batch_size=64, train_freq=64, seed=1, full_width=True)


def config(device="cpu", **overrides):
    return Config(**{**PRESETS["small"], **TINY, "device": device, **overrides})


def make(kind, device="cpu", seed=0, *args, **overrides):
    torch.manual_seed(seed)
    return kind(config(device, **overrides), *args)


def random_play(game, moves, rng, stop=lambda game: np.zeros(len(game.boards), bool)):
    """Random legal moves; yields what step() returns, the boards before it and the games that were stopped."""
    for _ in range(moves):
        before = game.boards.copy()
        actions = (rng.random(game.legal.shape) * game.legal).argmax(axis=1)
        after, points, over = game.step(actions)
        stopped = over | stop(game)
        yield before, after, points, stopped
        game.reset(np.flatnonzero(stopped))


def value(agent, afterstates):
    """The network's forward pass in PyTorch, one board at a time."""
    seen = unpack(one_view(np.asarray(afterstates, np.uint64)))
    with torch.no_grad():
        return agent.acting_net(encode_boards_gpu_log2(torch.from_numpy(seen)))[:, 0].numpy()


# ── The clock ─────────────────────────────────────────────────────────

def test_the_total_grows_by_two_or_four_and_no_move_changes_it():
    game, rng = FastGame2048(64, 1), np.random.default_rng(0)
    for before, after, _, _ in random_play(game, 300, rng):
        np.testing.assert_array_equal(board_totals(after), board_totals(before))
        moved, _ = expand(before)
        assert (board_totals(moved.ravel()).reshape(moved.shape) == board_totals(before)[:, None]).all()
        assert np.isin(board_totals(game.boards) - board_totals(after), (2, 4)).all()
    boards = game.boards
    cells = unpack(boards).reshape(-1, 16).astype(np.int64)
    np.testing.assert_array_equal(board_totals(boards), np.where(cells > 0, 1 << cells, 0).sum(axis=1))


# ── Playing ───────────────────────────────────────────────────────────

class Always:
    def __init__(self, move):
        self.move = move

    def best_moves(self, boards):
        return np.full(len(boards), self.move)


def some_boards(count=400, seed=3):
    game, rng, found = FastGame2048(64, seed), np.random.default_rng(seed), []
    for before, *_ in random_play(game, 200, rng):
        found.append(before)
    return np.random.default_rng(0).choice(np.concatenate(found), count, replace=False)


def test_every_board_goes_to_the_network_of_its_stretch():
    boards = some_boards()
    totals, moves = board_totals(boards), Relay([Always(0), Always(1), Always(2)], [60, 150]).best_moves(boards)
    np.testing.assert_array_equal(moves, np.where(totals < 60, 0, np.where(totals < 150, 1, 2)))
    assert len(set(moves)) == 3
    for agents, cuts in (([Always(0)], [5]), ([Always(0)] * 3, [9, 5]), ([Always(0)] * 3, [5, 5])):
        with pytest.raises(ValueError):
            Relay(agents, cuts)


@pytest.mark.parametrize("device", LEARNERS)
def test_one_network_in_every_stretch_plays_like_that_network(device):
    agent, boards = make(PublishedAgent, device), some_boards()
    alone = agent.best_moves(unpack(boards))
    np.testing.assert_array_equal(Relay([agent, agent], [100]).best_moves(boards), alone)
    after, points = expand(boards)
    q = np.where(after != boards[:, None], points / 1000 + value(agent, after.ravel()).reshape(-1, 4), -np.inf)
    assert (np.take_along_axis(q, alone[:, None], 1)[:, 0] > q.max(axis=1) - 1e-3).all()


def test_play_on_stops_at_the_total_and_counts_the_points():
    relay, starts = Relay([make(PublishedAgent)], []), np.repeat(openings(5, 1), 20)
    last, points, there = play_on(relay, starts, stop_at=120, seed=4, lanes=16)
    totals = board_totals(last)
    assert 0 < there.sum() and np.isin(totals[there], (120, 122)).all() and (totals[~there] < 120).all()
    moved, _ = expand(last[~there])
    assert (moved == last[~there][:, None]).all()  # the others were really over

    def worth(boards):
        tiles = unpack(boards).reshape(-1, 16).astype(np.int64)
        return np.where(tiles > 0, (tiles - 1) << tiles, 0).sum(axis=1)
    gap = worth(last) - worth(starts) - points  # 4 for every 4 that came as a new tile, which pays no points
    assert (gap >= 0).all() and (gap % 4 == 0).all() and (gap <= totals - board_totals(starts)).all()
    again = play_on(relay, starts, stop_at=120, seed=4, lanes=16)
    np.testing.assert_array_equal(last, again[0])


# ── Practice ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("from_the_opening", [False, True])
def test_practice_uses_only_boards_that_were_reached(from_the_opening):
    boards = some_boards()
    starts = None if from_the_opening else boards[(board_totals(boards) >= 40) & (board_totals(boards) < 60)][:7]
    game, rng = StretchGames(64, starts, end=130, seed=2), np.random.default_rng(5)
    reached = set() if from_the_opening else set(starts.tolist())
    crossings = restarts = 0
    for before, _, _, stopped in random_play(game, 600, rng, StretchGames.crossed):
        fresh = game._moves == 1  # their first move: `before` is where they began
        new = before[fresh & ~np.isin(before, list(reached))]
        assert (board_totals(new) <= 8).all() if from_the_opening else not len(new)
        reached.update(before.tolist())
        crossings += int((board_totals(game.boards) >= 130).sum())
        restarts += int((fresh & ~game.from_opening).sum())
        assert (board_totals(before) < 130).all()
    assert crossings and restarts


def test_without_a_later_network_a_tenth_of_the_games_plays_on():
    start = some_boards()[:1]
    game = StretchGames(50, start, end=int(board_totals(start)[0]) + 10, seed=0, play_on=True)
    game.boards[:] = openings(50, 1) | np.uint64(9 << 60)
    assert game.crossed().sum() == 45 and not game.crossed()[::10].any()
    game.boards[:] = np.uint64(0xFE << 56 | 0xD << 52 | 0xC << 48 | 0xB << 44 | 0xA << 40)
    game.boards[0] = np.uint64(0xFE << 56 | 0xDD << 48)
    assert board_totals(game.boards[:1])[0] >= LIMIT and game.crossed()[0]


# ── Learning ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("device", LEARNERS)
def test_values_come_back_exactly(device):
    """Against the definition written out: which network judges a board depends on its total alone."""
    agent, later, end = make(StretchAgent, device, 0, 100), make(PublishedAgent, device, 7), 100
    boards = some_boards(2000)
    boards = boards[np.abs(board_totals(boards) - end) < 12]
    after = expand(boards)[0]
    after = after[after != boards[:, None]][:60]
    agent.later = agent
    np.testing.assert_allclose(agent.handed_back(after), agent._full_width(after), atol=1e-6)
    agent.later = later
    found = agent.handed_back(after)
    changed = np.abs(found - agent._full_width(after)) > 1e-4
    totals = board_totals(after)
    assert not changed[totals < end - 4].any() and changed[totals >= end - 4].mean() > 0.9
    for x, target in zip(after, found):
        expected = 0.0
        following, chances, _ = next_boards(np.array([x], np.uint64))
        for board, chance in zip(following, chances):
            moved, points = expand(np.array([board], np.uint64))
            legal = moved[0] != board
            if legal.any():
                judge = later if board_totals(np.array([board], np.uint64))[0] >= end else agent
                expected += chance * (points[0, legal] / 1000 + value(judge, moved[0, legal])).max()
        assert target == pytest.approx(expected, abs=2e-3)


@pytest.mark.parametrize("device", LEARNERS)
def test_only_the_last_targets_of_a_stretch_change(device):
    """Two agents with the same weights, one with a later network, watch the same games."""
    end, targets = 90, []
    for kind, args in ((PublishedAgent, ()), (StretchAgent, (end, make(PublishedAgent, device, 7)))):
        agent, game = make(kind, device, 0, *args), StretchGames(64, None, end, seed=3)
        for _ in range(150):
            after, _, over = game.step(agent.select_actions(game))
            stop = over | game.crossed()
            agent.store_batch(after, None, game.boards, stop)
            game.reset(np.flatnonzero(stop))
        targets.append(agent.replay_buffer.take(len(agent.replay_buffer))[:2])
    (boards, plain), (same, handed) = targets
    np.testing.assert_array_equal(boards, same)
    last = board_totals(boards) >= end - 4
    np.testing.assert_allclose(plain[~last], handed[~last], atol=1e-6)
    assert last.any() and (np.abs(plain[last] - handed[last]) > 1e-4).mean() > 0.9


def test_a_stretch_needs_full_width_targets():
    with pytest.raises(ValueError):
        StretchAgent(config(full_width=False))


# ── Whole runs ────────────────────────────────────────────────────────

@pytest.mark.parametrize("device", LEARNERS)
def test_two_stretches_from_the_command_line(tmp_path, monkeypatch, capsys, device):
    """Train the opening, collect arrivals, train the later stretch, hand its values back, play the relay."""
    monkeypatch.setitem(stretches.PRESETS, "small", {**PRESETS["small"], **TINY, "device": device})
    monkeypatch.setattr(stretches, "frozen", lambda path, _="": frozen(path, device))

    def run(*words):
        monkeypatch.setattr(sys, "argv", ["stretches.py", *map(str, words)])
        stretches.main()
    learn = ("--moves", 4000, "--width", 1 / 8)
    run("train", "--run-dir", tmp_path / "first", "--end", 100, *learn)
    run("collect", "--networks", tmp_path / "first/stretch.pt", "--at", 100, "--games", 200, "--out", tmp_path / "late.npz")
    starts = np.load(tmp_path / "late.npz")["boards"]
    assert len(starts) and np.isin(board_totals(starts), (100, 102)).all()
    run("train", "--run-dir", tmp_path / "late", "--starts", tmp_path / "late.npz", *learn)
    run("train", "--run-dir", tmp_path / "again", "--end", 100, "--later", tmp_path / "late/stretch.pt",
        "--begin", tmp_path / "first/stretch.pt", *learn)
    saved = json.loads((tmp_path / "again/config.json").read_text())
    assert saved["stretch"]["end"] == 100 and saved["full_width"] is True
    capsys.readouterr()
    run("play", "--networks", tmp_path / "again/stretch.pt", tmp_path / "late/stretch.pt", "--cuts", 100, "--games", 50)
    result = json.loads(capsys.readouterr().out.split("mlx\n")[-1].split("cpu\n")[-1])
    assert result["games"] == 50 and result["average"] > 0


@pytest.mark.parametrize("device", LEARNERS)
def test_a_finished_network_plays_with_its_average_weights(tmp_path, device):
    cfg = config(device, max_moves=4000)
    agent = stretches.train(cfg, str(tmp_path), None, LIMIT, say=lambda text: None)
    boards, done = some_boards(100), frozen(str(tmp_path / "stretch.pt"), device)
    np.testing.assert_allclose(done.learner.values(unpack(one_view(boards))), value(agent, boards), atol=2e-3)
    np.testing.assert_array_equal(done.best_moves(unpack(boards)), agent.best_moves(unpack(boards)))


def test_exported_relay_plays_like_the_relay(tmp_path):
    paths = []
    for seed in range(3):
        paths.append(str(tmp_path / f"trained{seed}.pt"))
        make(PublishedAgent, seed=seed).save(paths[-1])
    cuts = [100, 400]
    stretches.export(paths, cuts, str(tmp_path / "relay"))
    site = RelayPolicy.load(str(tmp_path / "relay"))
    boards = some_boards()
    boards = boards[(expand(boards)[0] != boards[:, None]).any(axis=1)]
    assert set(np.searchsorted(cuts, board_totals(boards), side="right")) == {0, 1, 2}
    np.testing.assert_array_equal(site.best_moves(unpack(boards)), Relay([frozen(p, "cpu") for p in paths], cuts).best_moves(boards))
    assert "adam_m" not in torch.load(tmp_path / "relay" / "1.pt", weights_only=True)
