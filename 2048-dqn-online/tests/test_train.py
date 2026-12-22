import json

import numpy as np

import train as trainer
from config import Config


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
