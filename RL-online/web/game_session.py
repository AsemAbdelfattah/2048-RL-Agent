"""
Sessions for split-screen human-vs-AI games.

Both boards start identical and every turn spawns the same tile value
(2 or 4) on each board, from one shared RNG. Positions differ because the
boards differ. The game ends for both players when either one is stuck.

The AI picks its next move in the background while the human is thinking, so
the reply is usually ready when the human moves.

Sessions expire after SESSION_TTL seconds without a move, and at most
MAX_SESSIONS are kept (least recently used are dropped first).
"""

import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from game import ACTION_NAMES, Game2048

_ai_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ai-move")


def legal_actions(board: np.ndarray) -> list[int]:
    """Moves that change the board."""
    return [a for a in range(4) if not np.array_equal(Game2048._move(board, a)[0], board)]


class GameSession:
    def __init__(self, agent):
        self.id = str(uuid.uuid4())
        self.agent = agent
        self.last_active = time.time()
        self.move_count = 0
        self.rng = np.random.RandomState()
        self.lock = threading.Lock()

        self.human_board = np.zeros((4, 4), dtype=np.int64)
        self.human_score = 0
        self.ai_score = 0
        self.human_game_over = False
        self.ai_game_over = False
        for _ in range(2):
            self._spawn(self.human_board, self._tile_value())
        self.ai_board = self.human_board.copy()
        self._plan_ai_move()

    def _plan_ai_move(self):
        """Start choosing the AI's next move in the background."""
        self._ai_plan = _ai_pool.submit(self.agent.select_action, self.ai_board.copy())

    def _tile_value(self) -> int:
        return 2 if self.rng.random_sample() < 0.9 else 4

    def _spawn(self, board: np.ndarray, value: int):
        """Place `value` on a random empty cell of `board`; returns (row, col) or None."""
        empty = np.argwhere(board == 0)
        if len(empty) == 0:
            return None
        r, c = empty[self.rng.randint(len(empty))]
        board[r, c] = value
        return int(r), int(c)

    def process_move(self, human_action: int):
        """Apply the human move, then the AI's. Returns the new state, or None if illegal."""
        with self.lock:
            if self.human_game_over or self.ai_game_over:
                return None
            new_human, h_score = Game2048._move(self.human_board, human_action)
            if np.array_equal(new_human, self.human_board):
                return None
            self.last_active = time.time()

            spawn_val = self._tile_value()
            self.human_board = new_human
            self.human_score += int(h_score)
            h_spawn = self._spawn(self.human_board, spawn_val)

            ai_state = self._play_ai(spawn_val)
            self.move_count += 1
            self.human_game_over = not legal_actions(self.human_board)

            return {
                "human_board": self.human_board.tolist(),
                "human_score": self.human_score,
                "human_spawn": [*h_spawn, spawn_val] if h_spawn else None,
                **ai_state,
                "game_over": self.human_game_over or self.ai_game_over,
                "human_game_over": self.human_game_over,
                "move_count": self.move_count,
            }

    def process_ai_move(self) -> dict:
        """Play one AI move only. Once the AI is stuck, ai_action stays -1."""
        with self.lock:
            self.last_active = time.time()
            if not self.ai_game_over:
                self.move_count += 1
            return {**self._play_ai(self._tile_value()), "move_count": self.move_count}

    def _play_ai(self, spawn_val: int) -> dict:
        """Apply the AI's planned move, spawn a tile and plan the next move."""
        action, spawn = -1, None
        if not self.ai_game_over:
            action = self._ai_plan.result()
            if action >= 0:
                self.ai_board, score = Game2048._move(self.ai_board, action)
                self.ai_score += int(score)
                spawn = self._spawn(self.ai_board, spawn_val)
            self.ai_game_over = action < 0 or not legal_actions(self.ai_board)
            if not self.ai_game_over:
                self._plan_ai_move()
        return {
            "ai_action": action,
            "ai_action_name": ACTION_NAMES[action] if action >= 0 else "Game Over",
            "ai_board": self.ai_board.tolist(),
            "ai_score": self.ai_score,
            "ai_spawn": [*spawn, spawn_val] if spawn else None,
            "ai_game_over": self.ai_game_over,
        }

    def get_init_state(self):
        return {"session_id": self.id, "board": self.human_board.tolist(), "score": 0}


class SessionManager:
    SESSION_TTL = 1800      # seconds of inactivity before a game expires
    MAX_SESSIONS = 500

    def __init__(self, ttl: float | None = None, max_sessions: int | None = None):
        self.ttl = ttl if ttl is not None else self.SESSION_TTL
        self.max_sessions = max_sessions if max_sessions is not None else self.MAX_SESSIONS
        self._sessions: OrderedDict[str, GameSession] = OrderedDict()
        self._lock = threading.Lock()

    def create(self, agent) -> GameSession:
        session = GameSession(agent)
        with self._lock:
            self._cleanup()
            self._sessions[session.id] = session
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
        return session

    def get(self, session_id) -> GameSession | None:
        if not isinstance(session_id, str):
            return None
        with self._lock:
            self._cleanup()
            session = self._sessions.get(session_id)
            if session is not None:
                session.last_active = time.time()
                self._sessions.move_to_end(session_id)
            return session

    def __len__(self) -> int:
        return len(self._sessions)

    def _cleanup(self):
        cutoff = time.time() - self.ttl
        expired = [sid for sid, s in self._sessions.items() if s.last_active < cutoff]
        for sid in expired:
            del self._sessions[sid]
