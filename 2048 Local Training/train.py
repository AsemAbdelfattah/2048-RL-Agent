"""
Training loop for the 2048 DQN agent.

Run:  python train.py             # start fresh
      python train.py --resume    # resume from latest checkpoint

Stop:  Ctrl+C (saves a checkpoint automatically before exiting)

What happens:
    1. Creates N parallel 2048 games and a DQN agent.
    2. Each iteration: batch-select actions for all N games, step them,
       store transitions, and periodically train on random mini-batches.
    3. Every `log_freq` episodes, prints a summary (avg score, max tile, ε, loss).
    4. Every `save_freq` episodes, saves a checkpoint and training stats.

Speed optimisations (vs. the naive single-env loop):
    • N environments run in parallel → batched network forward passes
    • Vectorized board encoding via encode_boards_batch()
    • Legal actions cached in game.py and passed through info dict
"""

import argparse
import json
import os
import time
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
import wandb
from tqdm import tqdm

import numpy as np

# ── CUDA high-performance mode ────────────────────────────────────────
# These must be set before any CUDA operations.
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True       # auto-tune conv algorithms for fixed input sizes
    torch.backends.cudnn.allow_tf32 = True       # TF32 convolutions (Ampere+ GPUs, ~2× throughput)
    torch.backends.cuda.matmul.allow_tf32 = True # TF32 matrix multiplications (Linear layers)

from config import Config
from game import Game2048, ACTION_NAMES
from agent import DQNAgent, board_quality_batch
from gpu_game import VectorizedGame2048
from replay import record_replay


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
                agent, start_time, start_episode):
    """Write training stats to disk so plot.py can read them at any time."""
    stats = {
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


def _handle_episode_end(
    episode, score, max_tile, agent, cfg,
    all_scores, all_max_tiles, all_epsilons, all_losses,
    best_score, start_time, start_episode,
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
        _save_stats(cfg, all_scores, all_max_tiles, all_losses,
                    all_epsilons, agent, start_time, start_episode)
        tqdm.write(f"  → Saved checkpoint: {ckpt_path}")

    # ── Milestone replay recording ───────────────────────────
    if episode % cfg.replay_freq == 0:
        Path(cfg.replay_dir).mkdir(parents=True, exist_ok=True)
        replay_env = Game2048(size=cfg.board_size)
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


def train(cfg: Config | None = None, resume: bool = False):
    cfg = cfg or Config()
    n_envs = cfg.num_envs

    # ── Seed for reproducibility ──────────────────────────────────
    seed = cfg.seed
    if seed is None:
        seed = random.randint(0, 2**31 - 1)
        cfg.seed = seed  # record so it's logged to wandb
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"Random seed: {seed}")

    # ── Use performance cores only (avoids slow efficiency cores on Apple Silicon) ─
    perf_cores = max(1, os.cpu_count() - 2)
    torch.set_num_threads(perf_cores)

    # ── Weights & Biases ──────────────────────────────────────────
    wandb.init(
        project="2048-dqn",
        config=asdict(cfg),
        resume="allow" if resume else None,
    )

    # ── Setup ────────────────────────────────────────────────────
    agent = DQNAgent(cfg)
    device = agent.device

    # GPU game engine — all N environments run on GPU
    gpu_envs = VectorizedGame2048(n_envs, device)

    # Stats tracking
    all_scores: list[float] = []
    all_max_tiles: list[int] = []
    all_losses: list[float] = []
    all_epsilons: list[float] = []
    start_episode = 0

    best_score = 0
    start_time = time.time()

    Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # ── Resume from checkpoint ───────────────────────────────────
    if resume:
        ckpt_path = _find_latest_checkpoint(cfg.checkpoint_dir)
        if ckpt_path:
            agent.load(ckpt_path)
            print(f"Resumed from checkpoint: {ckpt_path}")
            print(f"  Agent is at step {agent.total_steps}, train step {agent.train_steps}")

            if os.path.exists(cfg.stats_path):
                with open(cfg.stats_path) as f:
                    prev_stats = json.load(f)
                all_scores = prev_stats.get("scores", [])
                all_max_tiles = prev_stats.get("max_tiles", [])
                all_losses = prev_stats.get("losses", [])
                all_epsilons = prev_stats.get("epsilons", [])
                start_episode = prev_stats.get("last_episode", len(all_scores))
                best_score = max(all_scores) if all_scores else 0
                print(f"  Restored stats: {start_episode} previous episodes, best score {best_score}")
        else:
            print("No checkpoint found — starting fresh")

    remaining = cfg.num_episodes - start_episode
    if remaining <= 0:
        print(f"Already completed {start_episode}/{cfg.num_episodes} episodes. Nothing to do.")
        print("Increase num_episodes in config.py or start fresh (without --resume).")
        return

    print(f"\nTraining episodes {start_episode + 1} → {cfg.num_episodes}  ({remaining} remaining)")
    print(f"Parallel GPU environments: {n_envs}")
    print(f"Device: {device}")
    print(f"PyTorch CPU threads: {torch.get_num_threads()}")
    print(f"Replay buffer fills to {cfg.min_replay_size} before training starts")
    if cfg.use_afterstate:
        print(f"Architecture: Afterstate V-network (single V stream, no Dueling)")
    else:
        print(f"Architecture: Dueling DQN (V + A streams)")
    if cfg.use_noisy_nets:
        print(f"Exploration: NoisyNets (σ={cfg.noisy_sigma}), ε-greedy disabled")
    else:
        print(f"ε decays from {cfg.epsilon_start} → {cfg.epsilon_end} over {cfg.epsilon_decay_steps} steps")
    if cfg.use_qr_dqn:
        print(f"QR-DQN: {cfg.num_quantiles} quantiles (distributional RL)")
    if cfg.lr_schedule == "cosine_restart":
        peak_str = f", restart peak={cfg.lr_restart_peak:.0e}" if cfg.lr_restart_peak < cfg.learning_rate else ""
        print(f"LR schedule: cosine warm restart (T0={cfg.lr_T0:,}, T_mult={cfg.lr_T_mult}, {cfg.learning_rate:.0e} ↔ {cfg.lr_end:.0e}{peak_str})")
    elif cfg.lr_schedule == "piecewise":
        lrs = [f"{lr:.0e}" for _, lr in cfg.lr_milestones]
        print(f"LR schedule: piecewise linear ({' → '.join(lrs)})")
    elif cfg.lr_schedule == "cosine":
        print(f"LR schedule: cosine decay (T={cfg.lr_total_steps:,}, {cfg.learning_rate:.0e} → {cfg.lr_end:.0e})")
    elif cfg.lr_schedule == "exponential":
        print(f"LR schedule: exponential decay (k={cfg.lr_exp_k}, {cfg.learning_rate:.0e} → {cfg.lr_end:.0e})")
    else:
        print(f"LR schedule: polynomial decay (power={cfg.lr_power}, {cfg.learning_rate:.0e} → {cfg.lr_end:.0e})")
    print(f"Ctrl+C to stop (checkpoint saved automatically)\n")

    # ── Initialise GPU environments ───────────────────────────────
    boards = gpu_envs.reset_all()  # (N, 4, 4) log2 on GPU

    # Pre-compute move results (cached across iterations to halve env_step time)
    cached_results, cached_scores = gpu_envs._move_all_directions(boards)
    legal_masks = (cached_results != boards.unsqueeze(1)).any(dim=3).any(dim=2).float()

    # Phi cache for reward shaping
    phi_cache = board_quality_batch(boards, cfg)  # (N,) on GPU

    # Per-env score tracking (for episode end detection)
    # gpu_envs.scores tracks cumulative scores on GPU

    # Top-N replay recording
    recording_active = False
    env_histories: list[list | None] = [None] * n_envs
    top_replays: list[tuple[int, int, dict]] = []

    # Track which step in the train_freq cycle we need to train
    last_train_step = agent.total_steps

    # ── Profiler ─────────────────────────────────────────────────
    profiler = TrainProfiler(enabled=True, report_every=20_000)

    episode_count = start_episode
    pbar = tqdm(total=remaining, desc="Training")

    # ── Main training loop ───────────────────────────────────────
    try:
        while episode_count < cfg.num_episodes:
            # 1. GPU: select actions (no CPU transfer)
            profiler.tick("action_select")
            actions = agent.select_actions_gpu(
                boards, legal_masks,
                all_afterstates=cached_results if cfg.use_afterstate else None,
            )

            # Save pre-step state
            prev_boards = boards.clone()
            prev_phi = phi_cache.clone()

            # 2. GPU: step all envs using cached move results (1 lookup instead of 2)
            profiler.tick("env_step")
            boards, rewards, dones, legal_masks, cached_results, cached_scores = \
                gpu_envs.step_with_cache(actions, cached_results, cached_scores)

            # 3. GPU: compute board quality for new states
            profiler.tick("board_quality")
            phi_cache = board_quality_batch(boards, cfg)

            # 4. CPU transfer for replay buffer storage
            profiler.tick("cpu_transfer")
            prev_cpu = prev_boards.cpu().numpy()
            next_cpu = boards.cpu().numpy()
            actions_cpu = actions.cpu().numpy()
            rewards_cpu = rewards.cpu().numpy()
            dones_cpu = dones.cpu().numpy()
            phi_s_cpu = prev_phi.cpu().numpy()
            phi_ns_cpu = phi_cache.cpu().numpy()
            masks_cpu = legal_masks.cpu().numpy()

            # 5. CPU: n-step + replay buffer
            profiler.tick("store")
            agent.store_batch(
                prev_cpu, actions_cpu, rewards_cpu, next_cpu,
                dones_cpu, phi_s_cpu, phi_ns_cpu, masks_cpu,
            )

            # 6. Handle episode ends
            profiler.tick("episode_end")
            if dones_cpu.any():
                done_indices = np.where(dones_cpu)[0]

                # Read scores BEFORE resetting
                scores_cpu = gpu_envs.scores.cpu().numpy()

                for idx in done_indices:
                    if episode_count >= cfg.num_episodes:
                        break

                    # Get max tile and score from the terminal board
                    terminal_board_log2 = next_cpu[idx]
                    raw_board = np.where(terminal_board_log2 > 0,
                                        1 << terminal_board_log2, 0).astype(int)
                    max_tile = int(raw_board.max())
                    score = int(scores_cpu[idx])

                    episode_count += 1

                    # Record step for top-N replay tracking
                    if recording_active and env_histories[idx] is not None:
                        _record_step(
                            env_histories[idx], raw_board, int(actions_cpu[idx]),
                            float(rewards_cpu[idx]), score, max_tile,
                        )

                    best_score = _handle_episode_end(
                        episode_count, score, max_tile,
                        agent, cfg,
                        all_scores, all_max_tiles, all_epsilons, all_losses,
                        best_score, start_time, start_episode,
                    )

                    # Activate recording once any game crosses the threshold
                    if not recording_active and score >= TOP_MIN_SCORE:
                        recording_active = True
                        tqdm.write(
                            f"  ★ Score {score} ≥ {TOP_MIN_SCORE} — "
                            f"top-{TOP_N} replay recording activated"
                        )

                    # Check if this game qualifies for the top-N leaderboard
                    if recording_active and env_histories[idx] is not None:
                        _update_top_replays(
                            top_replays, episode_count,
                            score, max_tile,
                            env_histories[idx], cfg,
                        )
                    pbar.update(1)

                # Reset done environments on GPU
                done_indices_gpu = torch.from_numpy(done_indices.astype(np.int64)).to(device)
                gpu_envs.reset_envs(done_indices_gpu)

                # Recompute phi, legal masks, and move cache for reset envs
                phi_cache[done_indices_gpu] = board_quality_batch(
                    gpu_envs.boards[done_indices_gpu], cfg,
                )
                reset_results, reset_scores = gpu_envs._move_all_directions(
                    gpu_envs.boards[done_indices_gpu]
                )
                cached_results[done_indices_gpu] = reset_results
                cached_scores[done_indices_gpu] = reset_scores
                legal_masks[done_indices_gpu] = (
                    reset_results != gpu_envs.boards[done_indices_gpu].unsqueeze(1)
                ).any(dim=3).any(dim=2).float()

                # Init game histories for reset envs
                if recording_active:
                    for idx in done_indices:
                        raw_board = np.where(
                            gpu_envs.boards[idx].cpu().numpy() > 0,
                            1 << gpu_envs.boards[idx].cpu().numpy(), 0,
                        ).astype(int)
                        env_histories[idx] = _init_game_history(raw_board)

            # 7. Train — catch up for all env steps taken this iteration
            if len(agent.replay_buffer) >= max(cfg.min_replay_size, cfg.batch_size):
                while agent.total_steps - last_train_step >= cfg.train_freq:
                    profiler.tick("train_step")
                    agent.train_step()
                    profiler.end()

                    if agent.train_steps % 100 == 0:
                        all_losses.append(agent.last_loss)

                    last_train_step += cfg.train_freq

            profiler.step()

    except KeyboardInterrupt:
        current_ep = start_episode + len(all_scores)
        print(f"\n\nCtrl+C received at episode {current_ep} — saving before exit…")
        ckpt_path = f"{cfg.checkpoint_dir}/dqn_ep{current_ep}.pt"
        agent.save(ckpt_path)
        _save_stats(cfg, all_scores, all_max_tiles, all_losses,
                    all_epsilons, agent, start_time, start_episode)
        print(f"  → Saved checkpoint: {ckpt_path}")
        print(f"  → Saved stats: {cfg.stats_path}")
        print(f"\nResume later with:  python train.py --resume")
        pbar.close()
        wandb.finish()
        return

    pbar.close()

    # ── Final save ───────────────────────────────────────────────
    agent.save(f"{cfg.checkpoint_dir}/dqn_final.pt")
    _save_stats(cfg, all_scores, all_max_tiles, all_losses,
                all_epsilons, agent, start_time, start_episode)

    elapsed = time.time() - start_time
    print(f"\nDone! {cfg.num_episodes} episodes in {elapsed / 60:.1f} minutes")
    print(f"Best score: {best_score}")
    print(f"Final checkpoint: {cfg.checkpoint_dir}/dqn_final.pt")
    print(f"Stats saved to: {cfg.stats_path}")
    print(f"Run `python plot.py` to see training curves")
    print(f"Run `python play.py` to watch the agent play")
    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train 2048 DQN agent")
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume training from the latest checkpoint"
    )
    args = parser.parse_args()
    train(resume=args.resume)
