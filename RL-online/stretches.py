"""
The relay: one network for each stretch of the game, trained from the last stretch to the first.

Every move adds one tile, a 2 or a 4, and merging changes no sum. So the sum of all
tiles, the board total, grows by exactly 2 or 4 with every move: it is a clock that
can be read off the board. Cutting the game at a few totals gives stretches

    [0, 4224)   [4224, 8448)   [8448, 16640)   [16640, 24832)   [24832, 28928)   [28928, 33024)   [33024, …)

and a separate value network plays each one. All moves from a board lead to the same
total, so one decision is always made by one network, and values of two networks are
never compared with each other.

The cuts sit a little after the totals at which a large merge is due (4096, 8192, 16384,
24576, 28672 and 32768). Most games that are lost are lost in the moves before such a
merge, when the board is full of large tiles, and hardly any just after it. So each
network learns one whole climb, and hands over when it is done.

A single network fails late in the game for want of practice: on the boards before a
32768 our best one had learned to expect the end, and played accordingly. A network
that only ever sees one stretch gets all its practice there. Its games begin with
arrivals: boards on which the agent itself crossed the cut while playing from the
opening. Nothing is placed on the board, no reward is added to the game's points, and
nothing looks further ahead than the next tile.

What happens after a stretch depends on it only through the board it ends with. So the
networks are trained backwards. The games of a stretch stop at its end, and the network
of the stretch after it, finished and frozen, says what the boards there are worth:

    V(x)  ←  Σ_s P(s | x) · max_a (points + W(x(s, a)))

where W is the network that belongs to the total of s. Usually that is V itself. For the
last afterstates before the cut it is the later network, averaged exactly over every tile
that can come, like all targets with full_width (see published.py).

    python stretches.py collect --networks A.pt --cuts --at 24832 --games 2000 --out late.npz
    python stretches.py train --run-dir runs/late --starts late.npz --end 33024 --moves 60000000
    python stretches.py play --networks A.pt runs/late/stretch.pt --cuts 24832 --games 1000
    python stretches.py export --networks A.pt runs/late/stretch.pt --cuts 24832 --out checkpoint/relay

export keeps only what playing needs, for the web app and evaluate.py (policy.RelayPolicy).
Later stretches can only be collected once a network gets that far, so the first pass goes
forwards (train without --later); the passes after it go backwards, with --later.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from numba import njit

from config import PRESETS, Config
from fast_game import CELL, U, FastGame2048, _new_games, expand, next_boards, reseed, unpack
from policy import RelayPolicy
from published import PublishedAgent

LIMIT = 64000        # a packed board cannot hold a 65536, so every game stops at this total
PLAY_ON = 10         # without a later network, one game in this many plays on past the end


@njit(cache=True)
def _totals(boards, out):
    for i in range(len(boards)):
        for k in range(16):
            tile = (boards[i] >> U(4 * k)) & CELL
            if tile:
                out[i] += 1 << np.int64(tile)


def board_totals(boards: np.ndarray) -> np.ndarray:
    """The sum of all tiles of every packed board."""
    out = np.zeros(len(boards), np.int64)
    _totals(np.ascontiguousarray(boards), out)
    return out


# ── Playing ──────────────────────────────────────────────────────────

def frozen(path: str, device: str = "auto") -> PublishedAgent:
    """A finished network, always with the average of its weights, the way it is tested."""
    cfg = Config.from_dict(torch.load(path, map_location="cpu", weights_only=True)["config"])
    cfg.device = device
    agent = PublishedAgent(cfg)
    agent.load(path)
    average, zeros = agent.learner.state()[3], np.zeros(len(agent._flat), np.float32)
    agent.learner.load(average, zeros, zeros, 0)
    return agent


class Relay:
    """Networks that take turns: agents[i] plays from a total of cuts[i - 1] to just below cuts[i]."""

    def __init__(self, agents: list[PublishedAgent], cuts: list[int]):
        if len(agents) != len(cuts) + 1 or list(cuts) != sorted(set(cuts)):
            raise ValueError("a relay needs rising cuts and one network more than it has cuts")
        self.agents, self.cuts = agents, np.array(cuts, np.int64)

    def best_moves(self, boards: np.ndarray) -> np.ndarray:
        """The move (N,) for every packed board: most points + value, without lookahead."""
        turn, moves = np.searchsorted(self.cuts, board_totals(boards), side="right"), np.zeros(len(boards), np.int64)
        for i, agent in enumerate(self.agents):
            mine = np.flatnonzero(turn == i)
            if len(mine):
                moves[mine] = agent.best_moves(unpack(boards[mine]))
        return moves


def play_on(relay: Relay, starts: np.ndarray, stop_at: int = LIMIT, seed: int = 0, lanes: int = 1024):
    """
    Play from every board of `starts` until the game is over or its total reaches
    stop_at. Returns the last boards, the points made on the way and which games got there.
    Uses up the tile spawns that all FastGame2048 objects share.
    """
    last, points, there = starts.copy(), np.zeros(len(starts), np.int64), np.zeros(len(starts), bool)
    reseed(seed)
    game = FastGame2048(min(lanes, len(starts)), seed)
    slot, following = np.arange(len(game.boards)), len(game.boards)   # which start each game belongs to, -1 for none
    game.boards[:] = starts[slot]
    while (slot >= 0).any():
        game.afterstates, game.merge_scores = expand(game.boards)
        crossed = board_totals(game.boards) >= stop_at
        for i in np.flatnonzero((slot >= 0) & (crossed | ~game.legal.any(axis=1))):
            last[slot[i]], points[slot[i]], there[slot[i]] = game.boards[i], game.scores[i], crossed[i]
            slot[i] = following if following < len(starts) else -1
            if slot[i] >= 0:
                game.boards[i], game.scores[i] = starts[following], 0
                following += 1
        game.afterstates, game.merge_scores = expand(game.boards)
        ready = np.flatnonzero((slot >= 0) & game.legal.any(axis=1) & (board_totals(game.boards) < stop_at))
        if len(ready):
            actions = np.full(len(slot), -1)
            actions[ready] = relay.best_moves(game.boards[ready])
            boards, scores = game.boards.copy(), game.scores.copy()
            game.step(np.maximum(actions, 0))
            idle = actions < 0
            game.boards[idle], game.scores[idle] = boards[idle], scores[idle]
    return last, points, there


def export(paths: list[str], cuts: list[int], folder: str):
    """Write the networks as they are tested, without the optimizer's memory, for policy.RelayPolicy."""
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    names = [f"{i}.pt" for i in range(1, len(paths) + 1)]
    for path, name in zip(paths, names):
        saved = torch.load(path, map_location="cpu", weights_only=True)   # online_net is the average of the weights
        torch.save({"online_net": saved["online_net"], "config": saved["config"]}, out / name)
    (out / "relay.json").write_text(json.dumps({"networks": names, "cuts": list(cuts)}, indent=2) + "\n")
    RelayPolicy.load(folder)   # fails here, not on the site, if the cuts don't fit


def openings(count: int, seed: int) -> np.ndarray:
    return FastGame2048(count, seed).boards.copy()


# ── Practice ─────────────────────────────────────────────────────────

class StretchGames(FastGame2048):
    """
    Games that begin at one of `starts` (None: with the opening) and stop when their total
    reaches `end`. As in FastGame2048, restart_share of them start over from the middle of
    their own last play. play_on: every PLAY_ON-th game goes on past the end, so that a
    network without a later one learns what lies there.
    """

    def __init__(self, num_envs: int, starts: np.ndarray | None, end: int = LIMIT, seed: int = 0,
                 restart_share: float = 0.5, play_on: bool = False):
        self.starts, self.end = starts, end
        self._chosen = np.random.default_rng(seed)
        self._goes_on = (np.arange(num_envs) % PLAY_ON == 0) & play_on
        super().__init__(num_envs, seed, restart_share)

    def reset(self, indices: np.ndarray):
        indices = np.asarray(indices)
        again = indices[(indices >= self._first_restarted) & (self._moves[indices] > 10)]
        middle = self._played[self._moves[again] // 2, again - self._first_restarted]
        self.scores[indices] = 0
        self._moves[indices] = 0
        if self.starts is None:
            _new_games(self.boards, indices)
        else:
            self.boards[indices] = self.starts[self._chosen.integers(len(self.starts), size=len(indices))]
        self.from_opening[indices] = True    # here: from the start of the stretch
        inside = board_totals(middle) < self.end
        self.boards[again[inside]] = middle[inside]
        self.from_opening[again[inside]] = False
        self.afterstates, self.merge_scores = expand(self.boards)

    def crossed(self) -> np.ndarray:
        """Games to stop now although they are not over."""
        totals = board_totals(self.boards)
        return ((totals >= self.end) & ~self._goes_on) | (totals >= LIMIT)


class StretchAgent(PublishedAgent):
    """
    PublishedAgent for one stretch. `later` is the network of the stretch after `end`;
    without one the agent's own values are used there, as everywhere else.
    """

    def __init__(self, cfg: Config, end: int = LIMIT, later: PublishedAgent | None = None):
        if not cfg.full_width:
            raise ValueError("the targets of a stretch are exact averages: set full_width=True")
        super().__init__(cfg)
        self.end, self.later = end, later

    def _push(self, afterstates, targets):
        if self.later is not None and len(afterstates):
            last = np.flatnonzero(board_totals(afterstates) >= self.end - 4)  # the next tile, 2 or 4, may cross the end
            if len(last):
                targets = targets.copy()
                targets[last] = self.handed_back(afterstates[last])
        super()._push(afterstates, targets)

    def handed_back(self, afterstates: np.ndarray) -> np.ndarray:
        """_full_width() with two networks: the later one for every board whose total has reached the end."""
        boards, chances, first = next_boards(afterstates)
        after, merge_scores = expand(boards)
        legal = after != boards[:, None]
        moved, values = after[legal], np.zeros(int(legal.sum()), np.float32)
        past = board_totals(moved) >= self.end
        for agent, mine in ((self.later, past), (self, ~past)):
            if mine.any():
                values[mine] = agent.learner.values(agent._seen(moved[mine]))
        q = np.full(after.shape, -np.inf)
        q[legal] = merge_scores[legal] * self.cfg.reward_scale + values
        best = np.where(legal.any(axis=1), q.max(axis=1), 0.0)
        return np.add.reduceat(chances * best, first).astype(np.float32)


def train(cfg: Config, run_dir: str, starts: np.ndarray | None, end: int, later: str | None = None,
          begin: str | None = None, log_every: int = 1_000_000, say=print) -> StretchAgent:
    """Train the network of one stretch for cfg.max_moves moves and save it as run_dir/stretch.pt."""
    folder = Path(run_dir)
    folder.mkdir(parents=True, exist_ok=True)
    if cfg.seed is not None:
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
    agent = StretchAgent(cfg, end, frozen(later, cfg.device) if later else None)
    if begin:
        agent.load(begin)
        agent.total_steps = agent.train_steps = 0   # the learning rate starts over too
    (folder / "config.json").write_text(json.dumps(
        {**cfg.to_dict(), "stretch": {"starts": None if starts is None else len(starts), "end": end, "later": later, "begin": begin}}, indent=2))
    game = StretchGames(cfg.num_envs, starts, end, cfg.seed or 0, cfg.restart_share, play_on=later is None and end < LIMIT)
    ended = crossings = 0
    since, line = time.time(), log_every
    with open(folder / "log.txt", "a") as log:
        while agent.total_steps < cfg.max_moves:
            afterstates, _, over = game.step(agent.select_actions(game))
            crossed = board_totals(game.boards) >= end
            stop = over | game.crossed()
            agent.store_batch(afterstates, None, game.boards, stop)
            whole = stop & game.from_opening
            ended, crossings = ended + int(whole.sum()), crossings + int((whole & crossed).sum())
            if stop.any():
                game.reset(np.flatnonzero(stop))
            while len(agent.replay_buffer) >= cfg.batch_size:
                agent.finish_train_step()
                agent.start_train_step()
            if agent.total_steps >= line or agent.total_steps >= cfg.max_moves:
                text = (f"{agent.total_steps / 1e6:.1f}M moves, {log_every / (time.time() - since):,.0f}/s, "
                        f"{crossings} of {ended} practice games got from the start of the stretch to its end")
                say(text)
                log.write(text + "\n")
                log.flush()
                ended = crossings = 0
                since, line = time.time(), line + log_every
    agent.save(str(folder / "stretch.pt"))
    return agent


# ── Command line ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train and play a relay of networks, one for each stretch of the game")
    jobs = parser.add_subparsers(dest="job", required=True)
    collect, learn, play, give = (jobs.add_parser(name) for name in ("collect", "train", "play", "export"))
    for job in (collect, play, give):
        job.add_argument("--networks", nargs="+", required=True, help="checkpoints, in the order of their stretches")
        job.add_argument("--cuts", nargs="*", type=int, default=[], help="board totals at which the next network takes over")
    for job in (collect, play):
        job.add_argument("--games", type=int, default=1000)
        job.add_argument("--seed", type=int, default=0)
    collect.add_argument("--at", type=int, required=True, help="board total at which to keep the board of every game")
    collect.add_argument("--out", required=True)
    give.add_argument("--out", required=True, help="folder to write")
    learn.add_argument("--run-dir", required=True)
    learn.add_argument("--starts", help="boards from collect; leave out for the opening")
    learn.add_argument("--end", type=int, default=LIMIT)
    learn.add_argument("--later", help="checkpoint of the stretch after this one")
    learn.add_argument("--begin", help="checkpoint to continue from")
    learn.add_argument("--moves", type=int, default=60_000_000)
    learn.add_argument("--width", type=float, default=1.0)
    learn.add_argument("--rate", type=float, default=0.003, help="highest learning rate; Muon's follows it")
    learn.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.job == "train":
        cfg = Config(**{**PRESETS["small"], "full_width": True, "network_width": args.width, "seed": args.seed, "max_moves": args.moves,
                        "learning_rate": args.rate, "muon_rate": 0.02 * args.rate / 0.003})
        cfg.lr_total_steps = max(1, args.moves // cfg.batch_size)
        starts = np.load(args.starts)["boards"] if args.starts else None
        train(cfg, args.run_dir, starts, args.end, args.later, args.begin)
        return
    if args.job == "export":
        export(args.networks, args.cuts, args.out)
        return
    relay = Relay([frozen(path) for path in args.networks], args.cuts)
    last, points, there = play_on(relay, openings(args.games, args.seed), args.at if args.job == "collect" else LIMIT, args.seed)
    if args.job == "collect":
        np.savez(args.out, boards=last[there])
        print(f"{there.sum()} of {args.games} games reached a total of {args.at}")
        return
    largest = unpack(last).reshape(-1, 16).max(axis=1)
    print(json.dumps({"games": args.games, "seed": args.seed, "average": float(points.mean()),
                      "error": float(points.std(ddof=1) / args.games ** 0.5), "best": int(points.max()),
                      "rates": {str(1 << k): float((largest >= k).mean()) for k in range(11, 16)}}, indent=1))


if __name__ == "__main__":
    main()
