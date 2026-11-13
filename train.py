"""
Training loop for the 2048 afterstate agent.

Run:  python train.py                              # new run in runs/<timestamp>/
      python train.py --run-dir runs/v11           # named run
      python train.py --run-dir runs/v11 --resume  # continue the latest checkpoint
      python train.py --episodes 500 --wandb       # override length, log to Weights & Biases

Stop:  Ctrl+C (saves a checkpoint before exiting)

Each run directory gets:
    config.json          the exact Config used
    checkpoints/         dqn_ep<N>.pt every save_freq episodes, dqn_final.pt at the end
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
from config import Config
from game import ACTION_NAMES, Game2048
from gpu_game import VectorizedGame2048
from replay import record_replay
from rewards import merge_reward


TOP_N = 5              # number of best-game replays to keep
TOP_MIN_SCORE = 40_000  # only start tracking once a game reaches this score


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
                agent, start_time, start_episode, evals):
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
        "last_episode": start_episode + len(all_scores),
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


def _run_eval(agent, cfg, episode):
    """Noise-free evaluation of the current online net on seeded CPU games."""
    from evaluate import play_game, summarize
    from policy import Policy
    policy = Policy.from_agent_net(agent.online_net, cfg, device="cpu")
    results = [play_game(policy, seed=10_000 + i) for i in range(cfg.eval_games)]
    summary = summarize(results)
    summary["episode"] = episode
    return summary


def _handle_episode_end(
    episode, score, max_tile, agent, cfg,
    all_scores, all_max_tiles, all_epsilons, all_losses,
    best_score, start_time, start_episode, evals, wandb,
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
        for tile_val in [128, 256, 512, 1024, 2048]:
            count = sum(1 for t in recent_tiles if t >= tile_val)
            tile_rates[f"rate_ge_{tile_val}"] = count / recent

        eps_per_sec = len(all_scores) / elapsed if elapsed > 0 else 0.0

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
        ckpt_path = f"{cfg.checkpoint_dir}/dqn_ep{episode}.pt"
        agent.save(ckpt_path)
        if cfg.eval_games > 0:
            ev = _run_eval(agent, cfg, episode)
            evals.append(ev)
            tqdm.write(
                f"  → Eval ({ev['games']} games, no noise): mean {ev['mean_score']:.0f} "
                f"± {ev['sem']:.0f} | median {ev['median_score']:.0f} | "
                f"≥2048 {ev['rates']['2048']:.0%} | ≥4096 {ev['rates']['4096']:.0%}"
            )
            if wandb is not None:
                wandb.log({"eval_mean_score": ev["mean_score"],
                           "eval_rate_ge_2048": ev["rates"]["2048"]}, step=episode)
        _save_stats(cfg, all_scores, all_max_tiles, all_losses,
                    all_epsilons, agent, start_time, start_episode, evals)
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


def _prepare_run_dir(cfg: Config, run_dir: Path, resume: bool) -> Config:
    """Point cfg's paths into run_dir and record (or reload) its config.json."""
    config_path = run_dir / "config.json"
    if resume:
        if not config_path.exists():
            raise SystemExit(f"--resume: {config_path} not found")
        saved = Config.from_dict(json.loads(config_path.read_text()))
        saved.num_episodes = cfg.num_episodes  # allow extending a run
        cfg = saved
    else:
        if (run_dir / "checkpoints").exists() and any((run_dir / "checkpoints").iterdir()):
            raise SystemExit(f"{run_dir} already has checkpoints; use --resume or another --run-dir")
        run_dir.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(cfg.to_dict(), indent=2))
    cfg.checkpoint_dir = str(run_dir / "checkpoints")
    cfg.stats_path = str(run_dir / "training_stats.json")
    cfg.replay_dir = str(run_dir / "replays")
    return cfg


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

    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))

    wandb = None
    if use_wandb:
        import wandb
        wandb.init(project="2048-dqn", name=run_path.name, config=cfg.to_dict(),
                   dir=str(run_path), resume="allow" if resume else None)

    agent = DQNAgent(cfg)
    device = agent.device
    gpu_envs = VectorizedGame2048(n_envs, device)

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

    print(f"\nTraining episodes {start_episode + 1} → {cfg.num_episodes} ({remaining} remaining)")
    print(f"Device: {device} | parallel envs: {n_envs} | CPU threads: {torch.get_num_threads()}")
    print(f"Value target: afterstate | rewards: {cfg.reward_mode}"
          + (f" ×{cfg.reward_scale:g}" if cfg.reward_mode == "linear" else "")
          + f" | γ={cfg.gamma} | n-step={cfg.n_step_returns}")
    print("Exploration: " + (f"NoisyNets (σ={cfg.noisy_sigma})" if cfg.use_noisy_nets
                             else f"ε {cfg.epsilon_start} → {cfg.epsilon_end} over {cfg.epsilon_decay_steps:,} steps"))
    print(f"LR schedule: {cfg.lr_schedule}, {cfg.learning_rate:.0e} → {cfg.lr_end:.0e} "
          f"over {cfg.lr_total_steps:,} train steps")
    print("Ctrl+C to stop (checkpoint saved automatically)\n")

    boards = gpu_envs.reset_all()
    cached_results, cached_scores = gpu_envs._move_all_directions(boards)
    legal_masks = (cached_results != boards.unsqueeze(1)).any(dim=3).any(dim=2).float()

    recording_active = False
    env_histories: list[list | None] = [None] * n_envs
    top_replays: list[tuple[int, int, dict]] = []
    last_train_step = agent.total_steps
    lr_floor_warned = False

    profiler = TrainProfiler(enabled=True, report_every=20_000)
    episode_count = start_episode
    pbar = tqdm(total=remaining, desc="Training")

    try:
        while episode_count < cfg.num_episodes:
            profiler.tick("action_select")
            actions = agent.select_actions_gpu(boards, legal_masks, cached_results, cached_scores)
            prev_boards = boards.clone()

            profiler.tick("env_step")
            boards, merge_scores, dones, legal_masks, cached_results, cached_scores = \
                gpu_envs.step_with_cache(actions, cached_results, cached_scores)
            step_rewards = merge_reward(merge_scores, actions == 0, cfg)

            profiler.tick("cpu_transfer")
            prev_cpu = prev_boards.cpu().numpy()
            next_cpu = boards.cpu().numpy()
            actions_cpu = actions.cpu().numpy()
            merge_cpu = merge_scores.cpu().numpy()
            rewards_cpu = step_rewards.cpu().numpy()
            dones_cpu = dones.cpu().numpy()
            masks_cpu = legal_masks.cpu().numpy()

            profiler.tick("store")
            agent.store_batch(prev_cpu, actions_cpu, rewards_cpu, next_cpu, dones_cpu, masks_cpu)

            # Record moves of in-progress games for the top-N replays
            # (the original loop only ever recorded the start and final boards)
            if recording_active:
                live_scores = gpu_envs.scores.cpu().numpy()
                for idx in range(n_envs):
                    if env_histories[idx] is not None and not dones_cpu[idx]:
                        raw = np.where(next_cpu[idx] > 0, 1 << next_cpu[idx], 0).astype(int)
                        _record_step(env_histories[idx], raw, int(actions_cpu[idx]),
                                     float(merge_cpu[idx]), int(live_scores[idx]), int(raw.max()))

            profiler.tick("episode_end")
            if dones_cpu.any():
                done_indices = np.where(dones_cpu)[0]
                scores_cpu = gpu_envs.scores.cpu().numpy()

                for idx in done_indices:
                    if episode_count >= cfg.num_episodes:
                        break
                    raw_board = np.where(next_cpu[idx] > 0, 1 << next_cpu[idx], 0).astype(int)
                    max_tile = int(raw_board.max())
                    score = int(scores_cpu[idx])
                    episode_count += 1

                    if recording_active and env_histories[idx] is not None:
                        _record_step(env_histories[idx], raw_board, int(actions_cpu[idx]),
                                     float(merge_cpu[idx]), score, max_tile)

                    best_score = _handle_episode_end(
                        episode_count, score, max_tile, agent, cfg,
                        all_scores, all_max_tiles, all_epsilons, all_losses,
                        best_score, start_time, start_episode, evals, wandb,
                    )

                    if not recording_active and score >= TOP_MIN_SCORE:
                        recording_active = True
                        tqdm.write(f"  ★ Score {score} ≥ {TOP_MIN_SCORE} — top-{TOP_N} replay recording activated")
                    if recording_active and env_histories[idx] is not None:
                        _update_top_replays(top_replays, episode_count, score, max_tile,
                                            env_histories[idx], cfg)
                    pbar.update(1)

                done_gpu = torch.from_numpy(done_indices.astype(np.int64)).to(device)
                gpu_envs.reset_envs(done_gpu)
                reset_results, reset_scores = gpu_envs._move_all_directions(gpu_envs.boards[done_gpu])
                cached_results[done_gpu] = reset_results
                cached_scores[done_gpu] = reset_scores
                legal_masks[done_gpu] = (
                    reset_results != gpu_envs.boards[done_gpu].unsqueeze(1)
                ).any(dim=3).any(dim=2).float()
                boards = gpu_envs.boards

                if recording_active:
                    reset_cpu = gpu_envs.boards[done_gpu].cpu().numpy()
                    for j, idx in enumerate(done_indices):
                        raw = np.where(reset_cpu[j] > 0, 1 << reset_cpu[j], 0).astype(int)
                        env_histories[idx] = _init_game_history(raw)

            if len(agent.replay_buffer) >= max(cfg.min_replay_size, cfg.batch_size):
                while agent.total_steps - last_train_step >= cfg.train_freq:
                    profiler.tick("train_step")
                    agent.train_step()
                    profiler.end()
                    if agent.train_steps % 100 == 0:
                        all_losses.append(agent.last_loss)
                    last_train_step += cfg.train_freq
                if (not lr_floor_warned and cfg.lr_schedule in ("cosine", "polynomial", "exponential")
                        and agent.train_steps > cfg.lr_total_steps):
                    lr_floor_warned = True
                    tqdm.write(f"  ! LR reached its floor ({cfg.lr_end:.0e}) at train step "
                               f"{cfg.lr_total_steps:,}; raise lr_total_steps for longer runs")

            profiler.step()

    except KeyboardInterrupt:
        current_ep = episode_count
        print(f"\n\nCtrl+C at episode {current_ep} — saving before exit…")
        ckpt_path = f"{cfg.checkpoint_dir}/dqn_ep{current_ep}.pt"
        agent.save(ckpt_path)
        _save_stats(cfg, all_scores, all_max_tiles, all_losses, all_epsilons,
                    agent, start_time, start_episode, evals)
        print(f"  → Saved {ckpt_path} and {cfg.stats_path}")
        print(f"\nResume with:  python train.py --run-dir {run_path} --resume")
        pbar.close()
        if wandb is not None:
            wandb.finish()
        return

    pbar.close()
    agent.save(f"{cfg.checkpoint_dir}/dqn_final.pt")
    _save_stats(cfg, all_scores, all_max_tiles, all_losses, all_epsilons,
                agent, start_time, start_episode, evals)

    elapsed = time.time() - start_time
    print(f"\nDone! {cfg.num_episodes} episodes in {elapsed / 60:.1f} minutes. Best training score: {best_score}")
    print(f"Final checkpoint: {cfg.checkpoint_dir}/dqn_final.pt")
    print(f"Evaluate:  python evaluate.py {cfg.checkpoint_dir}/dqn_final.pt --depth 1")
    print(f"Plot:      python plot.py {cfg.stats_path}")
    if wandb is not None:
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the 2048 afterstate agent")
    parser.add_argument("--run-dir", help="output directory (default: runs/<timestamp>)")
    parser.add_argument("--resume", action="store_true", help="continue the latest checkpoint in --run-dir")
    parser.add_argument("--episodes", type=int, help="override Config.num_episodes")
    parser.add_argument("--seed", type=int, help="override Config.seed")
    parser.add_argument("--device", help="override Config.device (cpu, mps, cuda)")
    parser.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    args = parser.parse_args()
    if args.resume and not args.run_dir:
        parser.error("--resume needs --run-dir")

    cfg = Config()
    if args.episodes:
        cfg.num_episodes = args.episodes
    if args.seed is not None:
        cfg.seed = args.seed
    if args.device:
        cfg.device = args.device
    train(cfg, run_dir=args.run_dir, resume=args.resume, use_wandb=args.wandb)
