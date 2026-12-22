import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import train as trainer
from agent import DQNAgent, ReplayBuffer
from config import PRESETS, Config
from evaluate import margin, play_games
from fast_game import FastGame2048
from policy import Policy


def tiny_config(**overrides):
    return Config(**{**dict(device="cpu", num_envs=4, num_episodes=6, min_replay_size=64, batch_size=32,
                            replay_buffer_size=1024, train_freq=32, log_freq=2, save_freq=3, replay_freq=4,
                            eval_games=1, seed=1), **overrides})


def test_loop_writes_a_run_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "TOP_MIN_SCORE", 0)  # exercise the best-game recorder too
    run = tmp_path / "run"
    trainer.train(tiny_config(), run_dir=str(run))

    stats = json.loads((run / "training_stats.json").read_text())
    assert len(stats["scores"]) == 6 and stats["train_steps"] > 0 and len(stats["evals"]) == 2
    # one update per train_freq moves, once the replay buffer has filled
    assert abs(stats["train_steps"] - stats["total_steps"] / 32) <= 2
    assert (run / "checkpoints" / "dqn_final.pt").exists() and (run / "replays" / "replay_ep4.json").exists()

    best = json.loads((run / "replays" / "best_1.json").read_text())
    boards = [np.array(s["board"]) for s in best["steps"]]
    assert best["total_moves"] == len(boards) - 1 > 10
    assert best["steps"][-1]["score"] == best["final_score"] and boards[-1].max() == best["final_max_tile"]
    # each move adds exactly one tile (2 or 4) to the total on the board
    assert set(np.diff([b.sum() for b in boards])) <= {2, 4}

    trainer.train(tiny_config(num_episodes=8), run_dir=str(run), resume=True)
    resumed = json.loads((run / "training_stats.json").read_text())
    assert len(resumed["scores"]) == 8 and resumed["scores"][:6] == stats["scores"]
    assert resumed["total_steps"] > stats["total_steps"]

    trainer.train(tiny_config(num_episodes=10), run_dir=str(run), resume=True)  # the game count must not drift
    again = json.loads((run / "training_stats.json").read_text())
    assert [s["last_episode"] for s in (stats, resumed, again)] == [6, 8, 10] and len(again["scores"]) == 10


def test_a_resumed_run_continues_the_same_wandb_run(tmp_path, monkeypatch):
    started, logged = [], []
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(
        init=lambda **kwargs: started.append(kwargs), finish=lambda: None,
        log=lambda values, step: logged.append((step, values))))
    run = str(tmp_path / "run")
    trainer.train(tiny_config(), run_dir=run, use_wandb=True)
    trainer.train(tiny_config(num_episodes=8), run_dir=run, resume=True, use_wandb=True)
    assert [k["project"] for k in started] == ["2048-dqn"] * 2 and started[0]["id"] == started[1]["id"]
    trainer.train(tiny_config(), run_dir=str(tmp_path / "other"), use_wandb=True)
    assert started[2]["id"] != started[0]["id"]
    tests = [values for _, values in logged if "eval_mean_score" in values]
    assert tests and all(0 <= values[f"eval_rate_ge_{t}"] <= 1 for values in tests for t in (1024, 2048, 4096))


# ── The saved replay memory ──────────────────────────────────────────

def filled_memory(moves, capacity=1000):
    rng = np.random.default_rng(3)
    memory = ReplayBuffer(capacity)
    for start in range(0, moves, 100):
        memory.push(rng.integers(0, 2**63, 100, dtype=np.uint64), rng.random(100),
                    rng.integers(0, 2**63, 100, dtype=np.uint64), rng.random(100) < 0.1)
        memory.update_priorities(rng.integers(0, len(memory), 50), rng.random(50) * 5)
    return memory


@pytest.mark.parametrize("moves", [300, 1000, 2700])  # part full, exactly full, overwritten
def test_memory_survives_saving(tmp_path, moves):
    memory, restored = filled_memory(moves), ReplayBuffer(1000)
    memory.save(str(tmp_path / "memory.npz"))
    restored.load(str(tmp_path / "memory.npz"))
    assert [p.name for p in tmp_path.iterdir()] == ["memory.npz"]

    for buffer in (memory, restored):  # both must go on in exactly the same way
        np.random.seed(0)
        buffer.push(np.arange(7, dtype=np.uint64), np.ones(7), np.arange(7, dtype=np.uint64), np.zeros(7))
        buffer.sampled = buffer.sample(256)
    assert len(memory) == len(restored) and memory.pos == restored.pos
    for name in ("afterstates", "returns", "boot_boards", "dones"):
        np.testing.assert_array_equal(getattr(memory, name), getattr(restored, name))
    np.testing.assert_allclose(restored.tree.tree, memory.tree.tree)
    for ours, theirs in zip(memory.sampled, restored.sampled):
        np.testing.assert_allclose(ours, theirs)


def test_memory_of_another_size_is_refused(tmp_path):
    filled_memory(300).save(str(tmp_path / "memory.npz"))
    with pytest.raises(ValueError):
        ReplayBuffer(2000).load(str(tmp_path / "memory.npz"))


def test_resuming_starts_with_the_memory_of_the_stopped_run(tmp_path, monkeypatch):
    run, seen = tmp_path / "run", []
    trainer.train(tiny_config(), run_dir=str(run))
    stopped = np.load(run / "checkpoints" / "memory.npz")["afterstates"]

    first_move = DQNAgent.select_actions
    monkeypatch.setattr(DQNAgent, "select_actions", lambda self, game: (
        seen.append(self.replay_buffer.afterstates[:len(self.replay_buffer)].copy()), first_move(self, game))[1])
    trainer.train(tiny_config(num_episodes=7), run_dir=str(run), resume=True)
    assert len(stopped) > 64
    np.testing.assert_array_equal(seen[0], stopped)


# ── The progress test ────────────────────────────────────────────────

def test_games_played_at_once_are_whole_games_and_repeatable():
    agent = DQNAgent(Config(**{**PRESETS["hint-free"], "device": "cpu", "num_envs": 1}))
    policy = Policy.from_agent_net(agent.online_net, agent.cfg)
    games = play_games(policy, 60, seed=4)
    assert games == play_games(policy, 60, seed=4) != play_games(policy, 60, seed=5)
    for g in games:
        # the final total is at least the largest tile; every move and the two first tiles add 2 or 4
        assert g["moves"] > 10 and g["max_tile"] <= 4 * (g["moves"] + 2) and g["score"] > g["max_tile"]


def test_evaluation_does_not_repeat_the_training_luck():
    cfg = Config(**{**PRESETS["hint-free"], "device": "cpu", "num_envs": 1, "eval_games": 3})
    agent, game, after = DQNAgent(cfg), FastGame2048(50, seed=0), []
    for _ in range(2):
        trainer._run_eval(agent, cfg, 1)
        game.reset(np.arange(50))  # new games without reseeding, as in the training loop
        after.append(game.boards.copy())
    assert not np.array_equal(*after)


def test_margin_of_a_rate():
    assert margin(0.4, 30) == pytest.approx(0.175, abs=0.001) and margin(0.4, 500) == pytest.approx(0.043, abs=0.001)


def test_settings_from_the_command_line():
    base = Config(**PRESETS["small"])
    cfg = trainer.with_settings(base, ["network_width=0.25", "optimizer=adam", "layer_norm=false"])
    assert (cfg.network_width, cfg.optimizer, cfg.layer_norm) == (0.25, "adam", False)
    assert {**base.to_dict(), "network_width": 0.25, "optimizer": "adam", "layer_norm": False} == cfg.to_dict()
    for bad in ("width=1", "network_width", "network_width=wide", "check=1", "optimizer=sgd", "gamma=0.9"):
        with pytest.raises(ValueError):
            trainer.with_settings(base, [bad])
