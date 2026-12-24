"""
Pure 2048 game engine.

No ML imports — just numpy.  Follows an OpenAI-Gym-style interface:
    env = Game2048()
    board = env.reset()
    board, reward, done, info = env.step(action)

Actions: 0=up, 1=right, 2=down, 3=left
Reward:  sum of tile values created by merges on that move.
"""

import numpy as np


# Action constants for readability
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
ACTION_NAMES = ["Up", "Right", "Down", "Left"]


class Game2048:
    def __init__(self, size: int = 4, rng: np.random.RandomState | None = None):
        """rng: optional RandomState for reproducible tile spawns (default: global np.random)."""
        self.size = size
        self.rng = rng if rng is not None else np.random
        self.board = np.zeros((size, size), dtype=np.int64)
        self.score = 0

    # ── public API ───────────────────────────────────────────────

    def reset(self) -> np.ndarray:
        """Start a new game.  Returns the initial board."""
        self.board[:] = 0
        self.score = 0
        self._spawn_tile()
        self._spawn_tile()
        return self.board.copy()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        """
        Take one move.

        Returns
        -------
        board   : np.ndarray  – new board state (copy)
        reward  : float       – merge score for this move
        done    : bool        – True if no legal moves remain
        info    : dict        – extra stats; includes "legal_actions" for the
                                *next* state so callers don't need to recompute
        """
        assert action in (UP, RIGHT, DOWN, LEFT), f"Invalid action {action}"

        # Reuse cached _move() result from get_legal_actions() if available
        if hasattr(self, "_move_cache") and action in self._move_cache:
            new_board, merge_score = self._move_cache[action]
            self._move_cache = {}
        else:
            new_board, merge_score = self._move(self.board, action)

        # If the board didn't change, the move was illegal.
        # We still return the unchanged board; the policy never picks
        # illegal moves (see rewards.action_prior).
        board_changed = not np.array_equal(new_board, self.board)

        if board_changed:
            self.board = new_board
            self.score += merge_score
            self._spawn_tile()

        # Compute next legal actions once — avoids the caller having to
        # call get_legal_actions() again.  Also gives us `done` for free.
        legal_actions = self.get_legal_actions()
        done = len(legal_actions) == 0
        info = {
            "max_tile": int(self.board.max()),
            "score": int(self.score),
            "board_changed": board_changed,
            "legal_actions": legal_actions,
        }

        return self.board.copy(), float(merge_score), done, info

    def get_legal_actions(self) -> list[int]:
        """
        Return list of actions that would actually change the board.

        Side-effect: caches _move() results so that the immediately following
        step() call doesn't need to recompute the chosen action's move.
        """
        legal = []
        cache = {}
        board = self.board
        for action in range(4):
            new_board, score = self._move(board, action)
            if not np.array_equal(new_board, board):
                legal.append(action)
                cache[action] = (new_board, score)
        self._move_cache = cache
        return legal

    # ── internal helpers ─────────────────────────────────────────

    def _spawn_tile(self):
        """Place a 2 (90 %) or 4 (10 %) on a random empty cell."""
        empty_mask = self.board == 0
        empty_count = empty_mask.sum()
        if empty_count == 0:
            return
        # Flatten, pick a random empty index, convert back to (r, c)
        flat_indices = np.flatnonzero(empty_mask)
        idx = flat_indices[self.rng.randint(empty_count)]
        self.board.flat[idx] = 2 if self.rng.random_sample() < 0.9 else 4

    @staticmethod
    def _slide_row_inplace(row):
        """Slide one row left and merge. Operates on a Python list of 4 ints.
        Returns score (sum of merged tile values)."""
        # Compact non-zeros to the left
        out = [0, 0, 0, 0]
        pos = 0
        for v in row:
            if v:
                out[pos] = v
                pos += 1

        # Merge adjacent equal tiles
        score = 0
        if out[0] and out[0] == out[1]:
            out[0] <<= 1; score += out[0]
            if out[2] and out[2] == out[3]:
                out[1] = out[2] << 1; score += out[1]
                out[2] = 0; out[3] = 0
            else:
                out[1] = out[2]; out[2] = out[3]; out[3] = 0
        elif out[1] and out[1] == out[2]:
            out[1] <<= 1; score += out[1]
            out[2] = out[3]; out[3] = 0
        elif out[2] and out[2] == out[3]:
            out[2] <<= 1; score += out[2]
            out[3] = 0

        row[0] = out[0]; row[1] = out[1]; row[2] = out[2]; row[3] = out[3]
        return score

    # Pre-computed rotation counts: action → k for np.rot90
    _ROTATIONS = (1, 2, 3, 0)  # UP=1, RIGHT=2, DOWN=3, LEFT=0

    @classmethod
    def _move(cls, board: np.ndarray, action: int) -> tuple[np.ndarray, int]:
        """
        Apply a move without mutating the original board.

        Uses np.rot90 for direction mapping, then slides each row using
        pure Python on 4-element lists (avoids numpy overhead on tiny arrays).
        """
        k = cls._ROTATIONS[action]
        rotated = np.rot90(board, k)

        new_board = np.empty((4, 4), dtype=np.int64)
        total_score = 0

        for i in range(4):
            row = list(rotated[i])
            total_score += cls._slide_row_inplace(row)
            new_board[i] = row

        return np.rot90(new_board, -k), total_score

    # ── pretty-printing ──────────────────────────────────────────

    def render(self) -> str:
        """Return a human-readable string of the current board."""
        width = 6
        sep = "+" + (("-" * width + "+") * self.size)
        lines = [sep]
        for row in self.board:
            cells = "|".join(str(int(v)).center(width) if v else " " * width for v in row)
            lines.append(f"|{cells}|")
            lines.append(sep)
        lines.append(f"Score: {self.score}")
        return "\n".join(lines)
