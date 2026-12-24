"""
Compiled 2048 engine used for training.

A whole board is one 64-bit integer: 4 bits per cell holding the log2 tile
(0 = empty, 1 = tile 2, …, 15 = tile 32768), row 0 in the highest 16 bits and
the leftmost cell of each row in its highest 4 bits. A move is four table
lookups, one per row, with a transpose before and after for UP and DOWN.

The inner loops are compiled by numba (first use takes a few seconds, then
they are cached) and run on one CPU core. The row tables come from
gpu_game.py, so both engines share one definition of how a row slides.
"""

import numpy as np
from numba import njit

from gpu_game import _SCORE_TABLE_NP, _SLIDE_TABLE_NP

U = np.uint64
ROW = U(0xFFFF)
CELL = U(0xF)

# Sliding right is sliding the mirrored row left, then mirroring back.
_rows = np.arange(65536)
_MIRROR = ((_rows & 0xF) << 12) | ((_rows >> 4 & 0xF) << 8) | ((_rows >> 8 & 0xF) << 4) | (_rows >> 12)
_LEFT = (_SLIDE_TABLE_NP & 0xFFFF).astype(np.uint64)
_LEFT_SCORE = _SCORE_TABLE_NP.astype(np.int64)
_RIGHT = _MIRROR[_LEFT[_MIRROR].astype(np.int64)].astype(np.uint64)
_RIGHT_SCORE = _LEFT_SCORE[_MIRROR]
_TABLES = (_LEFT, _RIGHT, _LEFT_SCORE, _RIGHT_SCORE)


# ── Packing ──────────────────────────────────────────────────────────

def pack(boards_log2: np.ndarray) -> np.ndarray:
    """(N, 4, 4) log2 boards → (N,) packed boards."""
    cells = np.asarray(boards_log2).reshape(-1, 16).astype(np.uint64)
    packed = np.zeros(len(cells), dtype=np.uint64)
    for k in range(16):
        packed |= cells[:, k] << U(60 - 4 * k)
    return packed


@njit(cache=True)
def _unpack(boards, out):
    for i in range(boards.shape[0]):
        for k in range(16):
            out[i, k] = (boards[i] >> U(60 - 4 * k)) & CELL


def unpack(boards: np.ndarray) -> np.ndarray:
    """Packed boards of any shape → (count, 4, 4) uint8 log2 boards."""
    flat = np.ascontiguousarray(boards).ravel()
    cells = np.empty((len(flat), 16), dtype=np.uint8)
    _unpack(flat, cells)
    return cells.reshape(-1, 4, 4)


# ── Moves ────────────────────────────────────────────────────────────

@njit(inline="always")
def _transpose(x):
    a = ((x & U(0xF0F00F0FF0F00F0F))
         | ((x & U(0x0000F0F00000F0F0)) << U(12))
         | ((x & U(0x0F0F00000F0F0000)) >> U(12)))
    return ((a & U(0xFF00FF0000FF00FF))
            | ((a & U(0x00FF00FF00000000)) >> U(24))
            | ((a & U(0x00000000FF00FF00)) << U(24)))


@njit(inline="always")
def _slide(x, table, score_table):
    a, b, c, d = x >> U(48), (x >> U(32)) & ROW, (x >> U(16)) & ROW, x & ROW
    board = (table[a] << U(48)) | (table[b] << U(32)) | (table[c] << U(16)) | table[d]
    return board, score_table[a] + score_table[b] + score_table[c] + score_table[d]


@njit(cache=True)
def _expand(boards, afterstates, merge_scores, left, right, left_score, right_score):
    for i in range(boards.shape[0]):
        x = boards[i]
        t = _transpose(x)
        up, merge_scores[i, 0] = _slide(t, left, left_score)
        afterstates[i, 1], merge_scores[i, 1] = _slide(x, right, right_score)
        down, merge_scores[i, 2] = _slide(t, right, right_score)
        afterstates[i, 3], merge_scores[i, 3] = _slide(x, left, left_score)
        afterstates[i, 0] = _transpose(up)
        afterstates[i, 2] = _transpose(down)


def expand(boards: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Every move from every packed board, in action order (up, right, down, left).

    Returns (N, 4) packed afterstates and (N, 4) raw merge scores. A move is
    legal exactly when its afterstate differs from the board.
    """
    afterstates = np.empty((len(boards), 4), dtype=np.uint64)
    merge_scores = np.empty((len(boards), 4), dtype=np.int64)
    _expand(boards, afterstates, merge_scores, *_TABLES)
    return afterstates, merge_scores


# ── Turned and mirrored boards ───────────────────────────────────────

@njit(inline="always")
def _mirror(x):
    return (((x & U(0x000F000F000F000F)) << U(12)) | ((x & U(0x00F000F000F000F0)) << U(4))
            | ((x & U(0x0F000F000F000F00)) >> U(4)) | ((x & U(0xF000F000F000F000)) >> U(12)))


@njit(inline="always")
def _upside_down(x):
    return ((x << U(48)) | ((x & U(0xFFFF0000)) << U(16)) | ((x >> U(16)) & U(0xFFFF0000)) | (x >> U(48)))


@njit(cache=True)
def _one_view(boards, out):
    for i in range(boards.shape[0]):
        best = U(0)
        for side in (boards[i], _transpose(boards[i])):
            for x in (side, _mirror(side)):
                best = max(best, x, _upside_down(x))
        out[i] = best


def one_view(boards: np.ndarray) -> np.ndarray:
    """
    The same one of the 8 turned and mirrored views for all of them (the one
    with the largest number), for packed boards of any shape. The game is the
    same from every side, so a network that sees only this view knows the other
    seven as well.
    """
    flat = np.ascontiguousarray(boards).ravel()
    out = np.empty_like(flat)
    _one_view(flat, out)
    return out.reshape(np.shape(boards))


# ── Tile spawns ──────────────────────────────────────────────────────

@njit(cache=True)
def _seed(seed):
    np.random.seed(seed)  # numba keeps its own generator, separate from NumPy's


def reseed(seed: int):
    """Restart the tile spawns. All FastGame2048 objects share one generator."""
    _seed(seed % 2**32)


@njit(cache=True)
def _spawn(x):
    """Put a 2 (90%) or a 4 (10%) in a uniformly random empty cell."""
    empty = 0
    for k in range(16):
        empty += ((x >> U(4 * k)) & CELL) == U(0)
    if empty == 0:
        return x
    skip = np.random.randint(0, empty)
    for k in range(16):
        if ((x >> U(4 * k)) & CELL) == U(0):
            if skip == 0:
                return x | (U(1 if np.random.random() < 0.9 else 2) << U(4 * k))
            skip -= 1
    return x


@njit(cache=True)
def _next_boards(afterstates, first, boards, chances):
    n = 0
    for i in range(afterstates.shape[0]):
        x, first[i] = afterstates[i], n
        for k in range(16):
            if ((x >> U(4 * k)) & CELL) == U(0):
                boards[n], chances[n] = x | (U(1) << U(4 * k)), 0.9
                boards[n + 1], chances[n + 1] = x | (U(2) << U(4 * k)), 0.1
                n += 2
        chances[first[i]:n] /= max(1, (n - first[i]) // 2)
    return n


def next_boards(afterstates: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Every board that _spawn could make of each packed afterstate, and how likely
    it is. The boards of all afterstates follow each other; the third result says
    where those of each one begin.
    """
    first = np.empty(len(afterstates), dtype=np.int64)
    boards = np.empty(32 * len(afterstates), dtype=np.uint64)
    chances = np.empty(len(boards), dtype=np.float64)
    n = _next_boards(afterstates, first, boards, chances)
    return boards[:n], chances[:n], first


@njit(cache=True)
def _new_games(boards, indices):
    for i in indices:
        boards[i] = _spawn(_spawn(U(0)))


@njit(cache=True)
def _play(boards, scores, actions, afterstates, merge_scores):
    for i in range(boards.shape[0]):
        after = afterstates[i, actions[i]]
        if after != boards[i]:  # an illegal move changes nothing
            scores[i] += merge_scores[i, actions[i]]
            boards[i] = _spawn(after)


# ── Parallel games ───────────────────────────────────────────────────

class FastGame2048:
    """
    Many 2048 games played side by side.

    boards       (N,)   packed current boards
    scores       (N,)   game scores
    afterstates  (N, 4) packed result of every move from the current boards
    merge_scores (N, 4) raw merge points of those moves
    from_opening (N,)   whether the game began with an empty board and two tiles

    restart_share: this share of the games, the last ones, starts over from the
    middle of the play that just ended, and from the opening once a play lasted
    10 moves or fewer (the "restart strategy" of Matsuzaki, 2021). That gives
    more practice with the positions late in a game. Their scores count from the
    middle on.
    """

    def __init__(self, num_envs: int, seed: int = 0, restart_share: float = 0.0):
        reseed(seed)
        self.boards = np.zeros(num_envs, dtype=np.uint64)
        self.scores = np.zeros(num_envs, dtype=np.int64)
        self.from_opening = np.ones(num_envs, dtype=bool)
        self._first_restarted = num_envs - round(num_envs * restart_share)
        self._played = np.zeros((4096, num_envs - self._first_restarted), dtype=np.uint64)  # board before each move
        self._moves = np.zeros(num_envs, dtype=np.int64)                                    # moves since the start
        self.reset(np.arange(num_envs))

    def reset(self, indices: np.ndarray):
        """Start new games at the given positions."""
        indices = np.asarray(indices)
        again = indices[(indices >= self._first_restarted) & (self._moves[indices] > 10)]
        middle = self._played[self._moves[again] // 2, again - self._first_restarted]
        self.scores[indices] = 0
        self._moves[indices] = 0
        _new_games(self.boards, indices)
        self.from_opening[indices] = True
        self.boards[again] = middle
        self.from_opening[again] = False
        self.afterstates, self.merge_scores = expand(self.boards)

    def _remember_boards(self):
        """Note the boards of the games that will start over from their middle."""
        moves = self._moves[self._first_restarted:]
        if len(moves):
            if moves.max() >= len(self._played):
                self._played = np.concatenate([self._played, np.zeros_like(self._played)])
            self._played[moves, np.arange(len(moves))] = self.boards[self._first_restarted:]
        self._moves += 1

    # ── Saving ───────────────────────────────────────────────────

    def save(self, path: str):
        """Write all games to an .npz file, so that load() can play on from here."""
        longest = int(self._moves[self._first_restarted:].max(initial=0))
        np.savez(path, boards=self.boards, scores=self.scores, from_opening=self.from_opening,
                 moves=self._moves, played=self._played[:longest])

    def load(self, path: str):
        """Continue the games written by save(); those that were over start again."""
        with np.load(path) as saved:
            if len(saved["boards"]) != len(self.boards) or saved["played"].shape[1] != self._played.shape[1]:
                raise ValueError(f"{path} holds other games than this run plays")
            self.boards, self.scores = saved["boards"], saved["scores"]
            self.from_opening, self._moves = saved["from_opening"], saved["moves"]
            played = saved["played"]
        self._played = np.zeros((max(4096, 2 * len(played)), played.shape[1]), dtype=np.uint64)
        self._played[:len(played)] = played
        self.afterstates, self.merge_scores = expand(self.boards)
        self.reset(np.flatnonzero(~self.legal.any(axis=1)))

    @property
    def legal(self) -> np.ndarray:
        """(N, 4) bool: which moves change the board."""
        return self.afterstates != self.boards[:, None]

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Play one move in every game and spawn a tile.

        Returns the packed afterstate reached, the raw merge score of the move
        and whether the game is now over, each (N,). Finished games keep their
        final board until reset() is called.
        """
        self._remember_boards()
        rows = np.arange(len(self.boards))
        reached = self.afterstates[rows, actions]
        merged = self.merge_scores[rows, actions]
        _play(self.boards, self.scores, actions, self.afterstates, self.merge_scores)
        self.afterstates, self.merge_scores = expand(self.boards)
        return reached, merged, ~self.legal.any(axis=1)
