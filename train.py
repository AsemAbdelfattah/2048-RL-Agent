"""
Training loop for the 2048 afterstate agent.

Run:  python train.py                              # new run in runs/<timestamp>/
      python train.py --run-dir runs/v11           # named run
      python train.py --run-dir runs/v11 --resume  # continue the latest checkpoint
      python train.py --run-dir runs/v11 --preset hint-free  # no strategy hints (board_total.py)
      python train.py --episodes 500 --wandb       # override length, log to Weights & Biases

Stop:  Ctrl+C (saves a checkpoint before exiting)

Each run directory gets:
    config.json          the exact Config used
    checkpoints/         dqn_ep<N>.pt every save_freq episodes, dqn_final.pt at the end;
                         memory.npz holds the latest replay memory, for --resume
    training_stats.json  per-episode scores/tiles, losses, and evaluation results
    replays/             milestone and top-5 replays for the web viewer

Every save_freq episodes the current network also plays cfg.eval_games
seeded games with exploration noise off; those are the numbers to compare
between runs (training scores include exploration).
"""

import argparse
import json
import os
import random
import time
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True

from agent import DQNAgent
from config import PRESETS, Config
from fast_game import FastGame2048, reseed, unpack
from game import ACTION_NAMES, Game2048
from published import PublishedAgent
from replay import record_replay
from rewards import merge_reward, to_raw


MEMORY_FILE = "memory.npz"  # in the checkpoint directory
GAMES_FILE = "games.npz"    # the same, for runs without a memory: the games in progress
WARM_UP_MOVES = 10_000      # moves per game played without learning when that file is missing
EVAL_TILES = ("1024", "2048", "4096", "8192", "16384")  # reported after every test
TOP_N = 5              # number of best-game replays to keep
TOP_MIN_SCORE = 40_000  # only start tracking once a game reaches this score
RECORDED_GAMES = 16    # parallel games that are recorded for this; recording is slow


# ── Training Loop Profiler ───────────────────────────────────────────

class TrainProfiler:
    """Lightweight profiler that accumulates wall-clock time per named section."""

    def __init__(self, enabled: bool = True, report_every: int = 500):
        self.enabled = enabled
        self.report_every = report_every
        self._totals: dict[str, float] = defaultdict(float)
        self._counts: dict[str, int] = defaultdict(int)
        self._iteration = 0
        self._t0 = 0.0

    def tick(self, name: str):
        """Mark the START of a named section (ends the previous one)."""
        if not self.enabled:
            return
        now = time.perf_counter()
        if self._t0 > 0 and hasattr(self, "_cur"):
            elapsed = now - self._t0
            self._totals[self._cur] += elapsed
            self._counts[self._cur] += 1
        self._cur = name
        self._t0 = now

    def end(self):
        """End the current section without starting a new one."""
        if not self.enabled or self._t0 == 0:
            return
        now = time.perf_counter()
        elapsed = now - self._t0
        self._totals[self._cur] += elapsed
        self._counts[self._cur] += 1
        self._t0 = 0.0

    def step(self):
        """Call once per training iteration. Prints report periodically."""
        if not self.enabled:
            return
        self._iteration += 1
        if self._iteration % self.report_every == 0:
            self.report()

    def report(self):
        """Print a timing breakdown."""
        if not self._totals:
            return
        total = sum(self._totals.values())
        tqdm.write(f"\n{'─'*60}")
        tqdm.write(f"  PROFILER — {self._iteration} iterations, {total*1000:.0f} ms total")
        tqdm.write(f"  {'Section':<25} {'Total ms':>10} {'Avg ms':>10} {'%':>7}")
        tqdm.write(f"  {'─'*55}")
        for name in self._totals:
            t = self._totals[name]
            c = self._counts[name]
            avg = (t / c * 1000) if c > 0 else 0
            pct = t / total * 100 if total > 0 else 0
            tqdm.write(f"  {name:<25} {t*1000:>10.1f} {avg:>10.3f} {pct:>6.1f}%")
        tqdm.write(f"{'─'*60}\n")


def _raw_boards(packed: np.ndarray) -> np.ndarray:
    """Packed boards → (N, 4, 4) raw tile values."""
    return to_raw(unpack(packed).astype(np.int64))


def _init_game_history(board):
    """Start recording a new game with the initial board state.

    Boards are stored as numpy arrays here (cheap copy).  The expensive
    numpy → Python-list conversion is deferred to _update_top_replays(),
    which only runs when a game qualifies for the top-N leaderboard.
    """
    return [{
        "board": board,  # already a copy from env.reset()
        "action": None,
        "action_name": "Start",
        "reward": 0,
        "score": 0,
        "max_tile": int(board.max()),
    }]


def _record_step(history, board, action, reward, score, max_tile):
    """Append one move to a game's history (numpy board, no conversion)."""
    history.append({
        "board": board,  # already a copy from env.step()
        "action": action,
        "action_name": ACTION_NAMES[action],
        "reward": float(reward),
        "score": score,
        "max_tile": max_tile,
    })


def _update_top_replays(top_replays, episode, score, max_tile, history, cfg):
    """
    Check if a finished game qualifies for the top-N leaderboard.

    top_replays is a sorted list of (score, episode, replay_data) tuples,
    highest score first.  If the new game qualifies, it's inserted and the
    lowest entry is evicted.  Updated replays are saved to disk.
    """
    if score < TOP_MIN_SCORE:
        return  # below minimum threshold

    min_score = top_replays[-1][0] if len(top_replays) == TOP_N else -1

    if score <= min_score:
        return  # doesn't qualify

    # Convert numpy boards → Python lists for JSON serialization.
    # This only runs when a game qualifies for the top-N, which becomes
    # increasingly rare as training progresses.
    serializable_steps = []
    for step in history:
        s = dict(step)
        s["board"] = s["board"].astype(int).tolist()
        serializable_steps.append(s)

    replay_data = {
        "episode": episode,
        "steps": serializable_steps,
        "final_score": score,
        "final_max_tile": max_tile,
        "total_moves": len(history) - 1,
    }

    # Insert and keep sorted (highest score first)
    top_replays.append((score, episode, replay_data))
    top_replays.sort(key=lambda x: x[0], reverse=True)

    # Evict the lowest if over capacity
    if len(top_replays) > TOP_N:
        top_replays.pop()

    # Save all top replays to disk (numbered by rank)
    replay_dir = Path(cfg.replay_dir)
    replay_dir.mkdir(parents=True, exist_ok=True)

    for rank, (s, ep, data) in enumerate(top_replays, start=1):
        path = replay_dir / f"best_{rank}.json"
        with open(path, "w") as f:
            json.dump(data, f)

    # Remove stale files if leaderboard shrank (e.g. first few games)
    for rank in range(len(top_replays) + 1, TOP_N + 1):
        stale = replay_dir / f"best_{rank}.json"
        if stale.exists():
            stale.unlink()

    tqdm.write(
        f"  ★ New top-{len(top_replays)} game! "
        f"Ep {episode}, score {score}, max tile {max_tile}"
    )


def _save_stats(cfg, all_scores, all_max_tiles, all_losses, all_epsilons,
                agent, start_time, episode, evals):
    """Write training stats to disk so plot.py can read them at any time."""
    stats = {
        "evals": evals,
        "scores": all_scores,
        "max_tiles": all_max_tiles,
        "losses": all_losses,
        "epsilons": all_epsilons,
        "total_steps": agent.total_steps,
        "train_steps": agent.train_steps,
        "elapsed_seconds": time.time() - start_time,
        "last_episode": episode,
    }
    with open(cfg.stats_path, "w") as f:
        json.dump(stats, f)


def _find_latest_checkpoint(checkpoint_dir: str) -> str | None:
    """Return the path to the most recent .pt file, or None."""
    if not os.path.isdir(checkpoint_dir):
        return None
    pts = [f for f in os.listdir(checkpoint_dir) if f.endswith(".pt")]
    if not pts:
        return None
    pts.sort(key=lambda f: os.path.getmtime(os.path.join(checkpoint_dir, f)))
    return os.path.join(checkpoint_dir, pts[-1])


def _save_checkpoint(agent, cfg, name, game) -> str:
    """Save the networks under this name, and the replay memory or the games in progress over the previous ones."""
    path = f"{cfg.checkpoint_dir}/{name}.pt"
    agent.save(path)
    if not agent.learns_once:
        agent.replay_buffer.save(f"{cfg.checkpoint_dir}/{MEMORY_FILE}")
    else:
        game.save(f"{cfg.checkpoint_dir}/{GAMES_FILE}")
    return path


def _restore_games(agent, cfg, game):
    """
    Give a resumed run without a memory games at every stage, as it had before.
    Learning from new games only, all at the same early stage, makes the network
    forget the late positions within minutes (8192 in 50% of games became 1%).
    """
    path = Path(cfg.checkpoint_dir) / GAMES_FILE
    if path.exists():
        game.load(str(path))
        print("Games in progress restored")
        return
    print(f"No {GAMES_FILE} saved with this run: playing {WARM_UP_MOVES:,} moves per game before learning goes on")
    for _ in tqdm(range(WARM_UP_MOVES), desc="Warming up"):
        game.reset(np.flatnonzero(game.step(agent.select_actions(game))[2]))


def _run_eval(agent, cfg, episode):
    """Noise-free evaluation of the current online net on cfg.eval_games games at once."""
    from evaluate import play_games, summarize
    from policy import Policy
    # On the CPU: fewer games are left with every move, and the GPU prepares new
    # kernels for each batch size, which made this take many times longer.
    # The published network is so large that the GPU wins all the same.
    policy = agent if cfg.published else Policy.from_agent_net(agent.acting_net, cfg, device="cpu")
    threads = torch.get_num_threads()
    torch.set_num_threads(max(threads, min(4, (os.cpu_count() or 2) - 2)))
    try:
        summary = summarize(play_games(policy, cfg.eval_games, seed=10_000))
    finally:
        torch.set_num_threads(threads)
    # Without this, training would see the same tile spawns after every evaluation
    reseed(np.random.randint(2**32))
    summary["episode"] = episode
    return summary


def _handle_episode_end(
    episode, score, max_tile, agent, cfg,
    all_scores, all_max_tiles, all_epsilons, all_losses,
    best_score, start_time, start_episode, evals, wandb, game,
):
    """Bookkeeping that runs whenever a single environment finishes its game."""
    all_scores.append(score)
    all_max_tiles.append(max_tile)
    all_epsilons.append(agent.epsilon)

    if score > best_score:
        best_score = score

    # ── Periodic logging ─────────────────────────────────────
    if episode % cfg.log_freq == 0:
        recent = min(cfg.log_freq, len(all_scores))
        avg_score = sum(all_scores[-recent:]) / recent
        avg_max = max(all_max_tiles[-recent:])
        avg_loss = (
            sum(all_losses[-100:]) / max(len(all_losses[-100:]), 1)
            if all_losses
            else 0.0
        )
        elapsed = time.time() - start_time
        mins = elapsed / 60

        recent_tiles = all_max_tiles[-recent:]
        # Show counts for the top tile and the tier below it
        top_tile = avg_max  # highest tile seen in this window
        prev_tile = top_tile // 2 if top_tile >= 4 else top_tile
        cnt_top = sum(1 for t in recent_tiles if t >= top_tile)
        cnt_prev = sum(1 for t in recent_tiles if t >= prev_tile)

        # ── Tile milestone rates for wandb ────────────────────
        tile_rates = {}
        for tile_val in [128, 256, 512, 1024, 2048, 4096, 8192, 16384]:
            count = sum(1 for t in recent_tiles if t >= tile_val)
            tile_rates[f"rate_ge_{tile_val}"] = count / recent

        eps_per_sec = (episode - start_episode) / elapsed if elapsed > 0 else 0.0

        if wandb is not None:
            wandb.log({
                "avg_score": avg_score,
                "best_score": best_score,
                "avg_loss": avg_loss,
                "window_max_tile": avg_max,
                **tile_rates,
                "epsilon": agent.epsilon,
                "learning_rate": agent.current_lr,
                "total_steps": agent.total_steps,
                "train_steps": agent.train_steps,
                "replay_buffer_size": len(agent.replay_buffer),
                "eps_per_sec": eps_per_sec,
                "elapsed_min": mins,
            }, step=episode)

        tqdm.write(
            f"Ep {episode:>6} | "
            f"Avg Score: {avg_score:>8.0f} | "
            f"Best: {best_score:>6} | "
            f"Max Tile: {avg_max:>5} | "
            f"≥{prev_tile}: {cnt_prev:>3}/{recent} | "
            f"≥{top_tile}: {cnt_top:>3}/{recent} | "
            f"ε: {agent.epsilon:.3f} | "
            f"LR: {agent.current_lr:.1e} | "
            f"Loss: {avg_loss:.4f} | "
            f"{eps_per_sec:.1f} ep/s | "
            f"Steps: {agent.total_steps:>8} | "
            f"{mins:.1f} min"
        )

    # ── Periodic checkpoint ──────────────────────────────────
    if episode % cfg.save_freq == 0:
        ckpt_path = _save_checkpoint(agent, cfg, f"dqn_ep{episode}", game)
        if cfg.eval_games > 0:
            from evaluate import margin
            ev = _run_eval(agent, cfg, episode)
            evals.append(ev)
            rates = " | ".join(f"≥{tile} {100 * ev['rates'][tile]:.0f}% ±{100 * margin(ev['rates'][tile], ev['games']):.0f}"
                               for tile in EVAL_TILES)
            tqdm.write(f"  → Eval ({ev['games']} games, no noise): mean {ev['mean_score']:.0f} "
                       f"± {ev['sem']:.0f} | median {ev['median_score']:.0f} | {rates}")
            if wandb is not None:
                wandb.log({"eval_mean_score": ev["mean_score"], "eval_median_score": ev["median_score"],
                           **{f"eval_rate_ge_{tile}": ev["rates"][tile] for tile in EVAL_TILES}},
                          step=episode)
        _save_stats(cfg, all_scores, all_max_tiles, all_losses,
                    all_epsilons, agent, start_time, episode, evals)
        tqdm.write(f"  → Saved checkpoint: {ckpt_path}")

    # ── Milestone replay recording ───────────────────────────
    if episode % cfg.replay_freq == 0:
        Path(cfg.replay_dir).mkdir(parents=True, exist_ok=True)
        replay_env = Game2048(size=cfg.board_size, rng=np.random.RandomState(episode))
        replay_data = record_replay(agent, replay_env, episode=episode)
        replay_path = f"{cfg.replay_dir}/replay_ep{episode}.json"
        with open(replay_path, "w") as f:
            json.dump(replay_data, f)
        tqdm.write(
            f"  → Recorded replay: {replay_path} "
            f"(score: {replay_data['final_score']}, "
            f"max tile: {replay_data['final_max_tile']})"
        )

    return best_score


def _wandb_id(run_path: Path) -> str:
    """This run's id on Weights & Biases, kept in its directory so that --resume continues the same run there."""
    path = run_path / "wandb_id"
    if not path.exists():
        path.write_text(uuid.uuid4().hex[:8])
    return path.read_text().strip()


def _prepare_run_dir(cfg: Config, run_dir: Path, resume: bool) -> Config:
    """Point cfg's paths into run_dir and record (or reload) its config.json."""
    config_path = run_dir / "config.json"
    if resume:
        if not config_path.exists():
            raise SystemExit(f"--resume: {config_path} not found")
        saved = Config.from_dict(json.loads(config_path.read_text()))
        saved.num_episodes = cfg.num_episodes  # allow extending a run
        saved.max_moves = cfg.max_moves
        saved.lr_total_steps = cfg.lr_total_steps
        cfg = saved
        config_path.write_text(json.dumps(cfg.to_dict(), indent=2))  # the next --resume needs them too
    else:
        if (run_dir / "checkpoints").exists() and any((run_dir / "checkpoints").iterdir()):
            raise SystemExit(f"{run_dir} already has checkpoints; use --resume or another --run-dir")
        run_dir.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(cfg.to_dict(), indent=2))
    cfg.checkpoint_dir = str(run_dir / "checkpoints")
    cfg.stats_path = str(run_dir / "training_stats.json")
    cfg.replay_dir = str(run_dir / "replays")
    return cfg


def with_settings(cfg: Config, settings: list[str]) -> Config:
    """The config with "name=value" settings applied; values are written as in JSON (0.5, true, "adam" or adam)."""
    changes = {}
    for setting in settings:
        name, _, text = setting.partition("=")
        if not text or not hasattr(cfg, name) or callable(getattr(cfg, name)):
            raise ValueError(f"--set {setting}: expected NAME=VALUE with a name from config.py")
        try:
            changes[name] = json.loads(text)
        except json.JSONDecodeError:
            changes[name] = text
        if isinstance(getattr(cfg, name), str) != isinstance(changes[name], str):
            raise ValueError(f"--set {setting}: {name} cannot be {changes[name]!r}")
    changed = Config.from_dict({**cfg.to_dict(), **changes})
    changed.check()
    return changed


def train(cfg: Config | None = None, run_dir: str | None = None,
          resume: bool = False, use_wandb: bool = False):
    cfg = cfg or Config()
    run_path = Path(run_dir or f"runs/{datetime.now():%Y%m%d-%H%M%S}")
    cfg = _prepare_run_dir(cfg, run_path, resume)
    n_envs = cfg.num_envs

    # ── Seed ──────────────────────────────────────────────────────
    seed = cfg.seed if cfg.seed is not None else random.randint(0, 2**31 - 1)
    cfg.seed = seed
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"Run directory: {run_path}")
    print(f"Random seed: {seed}")

    wandb = None
    if use_wandb:
        import wandb
        wandb.init(project="2048-dqn", name=run_path.name, config=cfg.to_dict(), dir=str(run_path),
                   id=_wandb_id(run_path), resume="allow")

    agent = PublishedAgent(cfg) if cfg.published else DQNAgent(cfg)
    # Choosing moves for a few dozen games is fastest on one or two threads;
    # only learning on the CPU gains from more. This leaves most cores free.
    torch.set_num_threads(2 if agent.learns_on != "cpu" else max(1, min(4, (os.cpu_count() or 2) - 2)))
    game = FastGame2048(n_envs, seed, cfg.restart_share)

    all_scores: list[float] = []
    all_max_tiles: list[int] = []
    all_losses: list[float] = []
    all_epsilons: list[float] = []
    evals: list[dict] = []
    start_episode = 0
    best_score = 0
    start_time = time.time()
    Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    if resume:
        ckpt_path = _find_latest_checkpoint(cfg.checkpoint_dir)
        if ckpt_path is None:
            raise SystemExit(f"--resume: no checkpoint in {cfg.checkpoint_dir}")
        agent.load(ckpt_path)
        print(f"Resumed from {ckpt_path} (env step {agent.total_steps}, train step {agent.train_steps})")
        memory_path = Path(cfg.checkpoint_dir) / MEMORY_FILE
        if agent.learns_once:
            _restore_games(agent, cfg, game)
        elif memory_path.exists():
            agent.replay_buffer.load(str(memory_path))
            print(f"Replay memory restored: {len(agent.replay_buffer):,} moves")
        else:
            print(f"No {MEMORY_FILE} saved with this run: starting with an empty replay memory")
        if os.path.exists(cfg.stats_path):
            with open(cfg.stats_path) as f:
                prev = json.load(f)
            all_scores = prev.get("scores", [])
            all_max_tiles = prev.get("max_tiles", [])
            all_losses = prev.get("losses", [])
            all_epsilons = prev.get("epsilons", [])
            evals = prev.get("evals", [])
            start_episode = prev.get("last_episode", len(all_scores))
            best_score = max(all_scores) if all_scores else 0

    remaining = cfg.num_episodes - start_episode
    if remaining <= 0:
        print(f"Already completed {start_episode}/{cfg.num_episodes} episodes; pass --episodes to extend.")
        return
    if cfg.max_moves and agent.total_steps >= cfg.max_moves:
        print(f"Already played {agent.total_steps:,}/{cfg.max_moves:,} moves; pass --moves to extend.")
        return

    if cfg.max_moves:
        print(f"\nTraining for {cfg.max_moves - agent.total_steps:,} moves "
              f"(at most {remaining:,} games), starting at game {start_episode + 1}")
    else:
        print(f"\nTraining episodes {start_episode + 1} → {cfg.num_episodes} ({remaining} remaining)")
    print(f"Learning on: {agent.learns_on} | parallel games: {n_envs} | CPU threads: {torch.get_num_threads()}")
    print(f"Value target: {cfg.value_target} | strategy hints: {', '.join(cfg.hints()) or 'none'}")
    rewards = cfg.reward_mode + (f" ×{cfg.reward_scale:g}" if cfg.reward_mode == "linear" else "")
    print(f"Rewards: {'none' if cfg.value_target == 'board_total' else rewards}"
          f" | γ={cfg.gamma} | n-step={cfg.n_step_returns}")
    if cfg.use_noisy_nets:
        exploration = f"NoisyNets (σ={cfg.noisy_sigma})"
    elif cfg.epsilon_start or cfg.epsilon_end:
        exploration = f"ε {cfg.epsilon_start} → {cfg.epsilon_end} over {cfg.epsilon_decay_steps:,} steps"
    else:
        exploration = "none once learning starts"
    print(f"Exploration: {exploration}")
    print(f"LR schedule: {cfg.lr_schedule}, {cfg.learning_rate:.0e} → {cfg.lr_end:.0e} "
          f"over {cfg.lr_total_steps:,} train steps")
    print("Ctrl+C to stop (checkpoint saved automatically)\n")

    recording_active = False
    env_histories: list[list | None] = [None] * n_envs
    top_replays: list[tuple[int, int, dict]] = []
    last_train_step = agent.total_steps
    min_replay = max(cfg.min_replay_size, cfg.batch_size)
    lr_floor_warned = False

    profiler = TrainProfiler(enabled=True, report_every=20_000)
    episode_count = start_episode
    if cfg.max_moves:
        pbar = tqdm(total=cfg.max_moves, initial=agent.total_steps, desc="Training", unit="move", unit_scale=True)
    else:
        pbar = tqdm(total=remaining, desc="Training")

    try:
        while episode_count < cfg.num_episodes and not (cfg.max_moves and agent.total_steps >= cfg.max_moves):
            # One move in every game. The GPU is still busy with the update
            # started at the end of the previous iteration.
            profiler.tick("play")
            actions = agent.select_actions(game)
            afterstates, merged, dones = game.step(actions)
            rewards = merge_reward(torch.from_numpy(merged), torch.from_numpy(actions == 0), cfg).numpy()

            profiler.tick("store")
            agent.store_batch(afterstates, rewards, game.boards, dones)
            if cfg.max_moves:
                pbar.update(n_envs)

            # Record moves of in-progress games for the top-N replays
            if recording_active:
                raw_boards = _raw_boards(game.boards[:RECORDED_GAMES])
                for idx in range(min(n_envs, RECORDED_GAMES)):
                    if env_histories[idx] is not None and not dones[idx]:
                        raw = raw_boards[idx]
                        _record_step(env_histories[idx], raw, int(actions[idx]),
                                     float(merged[idx]), int(game.scores[idx]), int(raw.max()))

            profiler.tick("episode_end")
            if dones.any():
                done_indices = np.flatnonzero(dones)
                final_boards = _raw_boards(game.boards[done_indices])

                for idx, raw_board in zip(done_indices, final_boards):
                    if episode_count >= cfg.num_episodes:
                        break
                    if not game.from_opening[idx]:
                        continue  # practice from the middle of a game: its score says little
                    max_tile = int(raw_board.max())
                    score = int(game.scores[idx])
                    episode_count += 1

                    if recording_active and env_histories[idx] is not None:
                        _record_step(env_histories[idx], raw_board, int(actions[idx]),
                                     float(merged[idx]), score, max_tile)

                    best_score = _handle_episode_end(
                        episode_count, score, max_tile, agent, cfg,
                        all_scores, all_max_tiles, all_epsilons, all_losses,
                        best_score, start_time, start_episode, evals, wandb, game,
                    )

                    if not recording_active and score >= TOP_MIN_SCORE:
                        recording_active = True
                        tqdm.write(f"  ★ Score {score} ≥ {TOP_MIN_SCORE} — top-{TOP_N} replay recording activated")
                    if recording_active and env_histories[idx] is not None:
                        _update_top_replays(top_replays, episode_count, score, max_tile,
                                            env_histories[idx], cfg)
                    if not cfg.max_moves:
                        pbar.update(1)

                game.reset(done_indices)
                if recording_active:
                    for idx, raw in zip(done_indices, _raw_boards(game.boards[done_indices])):
                        if idx < RECORDED_GAMES:
                            env_histories[idx] = _init_game_history(raw)

            if agent.learns_once or len(agent.replay_buffer) >= min_replay:
                while (len(agent.replay_buffer) >= cfg.batch_size if agent.learns_once
                       else agent.total_steps - last_train_step >= cfg.train_freq):
                    profiler.tick("prepare_batch")
                    agent.prepare_next_batch()
                    profiler.tick("wait_for_update")
                    loss = agent.finish_train_step()
                    if loss is not None:
                        all_losses.append(loss)
                    profiler.tick("start_update")
                    agent.start_train_step()
                    last_train_step += cfg.train_freq
                if (not lr_floor_warned and cfg.lr_schedule in ("cosine", "polynomial", "exponential")
                        and agent.train_steps > cfg.lr_total_steps):
                    lr_floor_warned = True
                    tqdm.write(f"  ! LR reached its floor ({cfg.lr_end:.0e}) at train step "
                               f"{cfg.lr_total_steps:,}; raise lr_total_steps for longer runs")

            profiler.end()
            profiler.step()

    except KeyboardInterrupt:
        current_ep = episode_count
        print(f"\n\nCtrl+C at episode {current_ep} — saving before exit…")
        ckpt_path = _save_checkpoint(agent, cfg, f"dqn_ep{current_ep}", game)
        _save_stats(cfg, all_scores, all_max_tiles, all_losses, all_epsilons,
                    agent, start_time, episode_count, evals)
        print(f"  → Saved {ckpt_path} and {cfg.stats_path}")
        print(f"\nResume with:  python train.py --run-dir {run_path} --resume")
        pbar.close()
        if wandb is not None:
            wandb.finish()
        return

    pbar.close()
    _save_checkpoint(agent, cfg, "dqn_final", game)
    _save_stats(cfg, all_scores, all_max_tiles, all_losses, all_epsilons,
                agent, start_time, episode_count, evals)

    elapsed = time.time() - start_time
    print(f"\nDone! {episode_count:,} games, {agent.total_steps:,} moves in {elapsed / 60:.1f} minutes. "
          f"Best training score: {best_score}")
    print(f"Final checkpoint: {cfg.checkpoint_dir}/dqn_final.pt")
    print(f"Evaluate:  python evaluate.py {cfg.checkpoint_dir}/dqn_final.pt --depth 1")
    print(f"Plot:      python plot.py {cfg.stats_path}")
    if wandb is not None:
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the 2048 afterstate agent")
    parser.add_argument("--run-dir", help="output directory (default: runs/<timestamp>)")
    parser.add_argument("--resume", action="store_true", help="continue the latest checkpoint in --run-dir")
    parser.add_argument("--preset", choices=PRESETS, help="named settings from config.py for a new run")
    parser.add_argument("--episodes", type=int, help="override Config.num_episodes")
    parser.add_argument("--moves", type=int, help="override Config.max_moves; the learning rate then decays "
                                                  "over this many moves, also when extending a run")
    parser.add_argument("--seed", type=int, help="override Config.seed")
    parser.add_argument("--device", help="override Config.device (cpu, mps, cuda, mlx)")
    parser.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE",
                        help="other settings from config.py for a new run, such as network_width=0.25")
    parser.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    args = parser.parse_args()
    if args.resume and not args.run_dir:
        parser.error("--resume needs --run-dir")
    if args.resume and args.preset:
        parser.error("--resume keeps the run's own settings; leave out --preset")
    if args.resume and args.set:
        parser.error("--resume keeps the run's own settings; leave out --set")

    try:
        cfg = with_settings(Config(**PRESETS.get(args.preset, {})), args.set)
    except ValueError as error:
        parser.error(str(error))
    saved_config = Path(args.run_dir or "") / "config.json"
    if args.resume and saved_config.exists():
        cfg = Config.from_dict(json.loads(saved_config.read_text()))  # keep the run's own length
    if args.episodes:
        cfg.num_episodes = args.episodes
    if args.moves:
        cfg.max_moves = args.moves
        cfg.lr_total_steps = max(1, args.moves // cfg.train_freq)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.device:
        cfg.device = args.device
    train(cfg, run_dir=args.run_dir, resume=args.resume, use_wandb=args.wandb)
