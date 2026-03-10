"""
Game session manager for split-screen human vs AI mode.

Maintains synchronized game state: both players get the same tile values
from a shared RNG. When either game ends, both stop.

The AI pre-computes its next action asynchronously in a background thread
while the human is thinking, so the response is near-instant.
"""

import threading
import time
import uuid

import numpy as np

ACTION_NAMES = ["Up", "Right", "Down", "Left"]


class GameSession:
    def __init__(self, agent):
        self.id = str(uuid.uuid4())
        self.agent = agent
        self.created_at = time.time()
        self.move_count = 0
        self.rng = np.random.RandomState()

        # Lock to serialize all state mutations within this session
        self._lock = threading.RLock()

        # Initialize both boards identically
        self.human_board = np.zeros((4, 4), dtype=np.int64)
        self.ai_board = np.zeros((4, 4), dtype=np.int64)
        self.human_score = 0
        self.ai_score = 0
        self.human_game_over = False
        self.ai_game_over = False

        # Pre-computed AI action (computed asynchronously between human moves)
        self._pending_ai_action = None
        self._ai_ready = threading.Event()
        self._ai_thread = None

        # Spawn two initial tiles on both boards (same positions and values)
        for _ in range(2):
            pos, val = self._next_spawn(self.human_board)
            self.human_board[pos[0], pos[1]] = val
            self.ai_board[pos[0], pos[1]] = val

        # Pre-compute AI's first action while human thinks
        self._precompute_ai_action()

    def _next_spawn(self, board):
        """Generate next tile spawn from shared RNG."""
        empty = list(zip(*np.where(board == 0)))
        idx = self.rng.randint(len(empty))
        pos = empty[idx]
        val = 2 if self.rng.random() < 0.9 else 4
        return pos, int(val)

    def _get_legal_actions(self, board):
        """Return list of legal actions for a board."""
        from game import Game2048
        legal = []
        for a in range(4):
            moved, _ = Game2048._move(board, a)
            if not np.array_equal(moved, board):
                legal.append(a)
        return legal

    def _precompute_ai_action(self):
        """Kick off background thread to pre-compute the AI's next action."""
        ai_legal = self._get_legal_actions(self.ai_board)
        if not ai_legal:
            self._pending_ai_action = -1
            self._ai_ready.set()
            return

        # Snapshot the board — the AI thread reads only this copy
        board_snapshot = self.ai_board.copy()
        legal_snapshot = list(ai_legal)
        self._ai_ready.clear()

        def _compute():
            action = self.agent.select_action(
                board_snapshot, legal_snapshot
            )
            self._pending_ai_action = action
            self._ai_ready.set()

        self._ai_thread = threading.Thread(target=_compute, daemon=True)
        self._ai_thread.start()

    def _get_precomputed_ai_action(self):
        """Wait for and return the pre-computed AI action."""
        self._ai_ready.wait()
        return self._pending_ai_action

    def process_move(self, human_action: int):
        """Process a human move and the AI's response. Returns result dict or None if illegal."""
        with self._lock:
            if self.human_game_over or self.ai_game_over:
                return None

            from game import Game2048

            # 1. Apply human action
            old_human = self.human_board.copy()
            new_human, h_score = Game2048._move(self.human_board, human_action)
            if np.array_equal(new_human, old_human):
                return None  # illegal move

            self.human_board = new_human
            self.human_score += int(h_score)

            # 2. Generate shared tile value
            spawn_val = 2 if self.rng.random() < 0.9 else 4

            # 3. Spawn on human board
            h_empty = list(zip(*np.where(self.human_board == 0)))
            h_spawn_pos = None
            if h_empty:
                h_idx = self.rng.randint(len(h_empty))
                h_spawn_pos = h_empty[h_idx]
                self.human_board[h_spawn_pos[0], h_spawn_pos[1]] = spawn_val

            # 4. Use pre-computed AI action (already computed while human was thinking)
            ai_action = self._get_precomputed_ai_action()
            ai_action_name = "Game Over"
            a_spawn_pos = None

            if ai_action >= 0:
                old_ai = self.ai_board.copy()
                new_ai, a_score = Game2048._move(self.ai_board, ai_action)
                self.ai_board = new_ai
                self.ai_score += int(a_score)
                ai_action_name = ACTION_NAMES[ai_action]

                # 5. Spawn on AI board (same value, random position on AI's board)
                a_empty = list(zip(*np.where(self.ai_board == 0)))
                if a_empty:
                    a_idx = self.rng.randint(len(a_empty))
                    a_spawn_pos = a_empty[a_idx]
                    self.ai_board[a_spawn_pos[0], a_spawn_pos[1]] = spawn_val

            self.move_count += 1

            # 6. Check game over for both
            human_legal = self._get_legal_actions(self.human_board)
            ai_legal_after = self._get_legal_actions(self.ai_board)
            self.human_game_over = len(human_legal) == 0
            self.ai_game_over = ai_action == -1 or len(ai_legal_after) == 0
            game_over = self.human_game_over or self.ai_game_over

            # 7. Pre-compute AI's next action for the next human move
            if not game_over and not self.ai_game_over:
                self._precompute_ai_action()

            return {
                "human_board": self.human_board.tolist(),
                "human_score": self.human_score,
                "human_spawn": [int(h_spawn_pos[0]), int(h_spawn_pos[1]), spawn_val] if h_spawn_pos is not None else None,
                "ai_action": ai_action,
                "ai_action_name": ai_action_name,
                "ai_board": self.ai_board.tolist(),
                "ai_score": self.ai_score,
                "ai_spawn": [int(a_spawn_pos[0]), int(a_spawn_pos[1]), spawn_val] if a_spawn_pos is not None else None,
                "game_over": game_over,
                "human_game_over": self.human_game_over,
                "ai_game_over": self.ai_game_over,
                "move_count": self.move_count,
            }

    def process_ai_move(self):
        """Process just the AI's next move (human board managed client-side).
        Returns result dict or None if AI game is already over."""
        with self._lock:
            if self.ai_game_over:
                return {"ai_action": -1, "ai_game_over": True, "ai_board": self.ai_board.tolist(),
                        "ai_score": self.ai_score, "ai_spawn": None, "move_count": self.move_count}

            from game import Game2048

            ai_action = self._get_precomputed_ai_action()

            a_spawn_pos = None
            spawn_val = 0

            if ai_action >= 0:
                new_ai, a_score = Game2048._move(self.ai_board, ai_action)
                self.ai_board = new_ai
                self.ai_score += int(a_score)

                # Spawn on AI board
                a_empty = list(zip(*np.where(self.ai_board == 0)))
                if a_empty:
                    a_idx = self.rng.randint(len(a_empty))
                    a_spawn_pos = a_empty[a_idx]
                    spawn_val = 2 if self.rng.random() < 0.9 else 4
                    self.ai_board[a_spawn_pos[0], a_spawn_pos[1]] = spawn_val
            else:
                self.ai_game_over = True

            self.move_count += 1

            # Check AI game over
            if not self.ai_game_over:
                ai_legal = self._get_legal_actions(self.ai_board)
                self.ai_game_over = len(ai_legal) == 0

            # Pre-compute next AI action
            if not self.ai_game_over:
                self._precompute_ai_action()

            return {
                "ai_action": ai_action,
                "ai_action_name": ACTION_NAMES[ai_action] if ai_action >= 0 else "Game Over",
                "ai_board": self.ai_board.tolist(),
                "ai_score": self.ai_score,
                "ai_spawn": [int(a_spawn_pos[0]), int(a_spawn_pos[1]), spawn_val] if a_spawn_pos is not None else None,
                "ai_game_over": self.ai_game_over,
                "move_count": self.move_count,
            }

    def get_init_state(self):
        with self._lock:
            return {
                "session_id": self.id,
                "board": self.human_board.tolist(),
                "score": 0,
            }


class SessionManager:
    SESSION_TTL = 1800  # 30 minutes

    def __init__(self):
        self._sessions: dict[str, GameSession] = {}
        self._lock = threading.Lock()

    def create(self, agent) -> GameSession:
        session = GameSession(agent)
        with self._lock:
            self._cleanup_locked()
            self._sessions[session.id] = session
        return session

    def get(self, session_id: str) -> GameSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    def _cleanup_locked(self):
        """Remove expired sessions. Must be called with self._lock held."""
        now = time.time()
        expired = [sid for sid, s in self._sessions.items() if now - s.created_at > self.SESSION_TTL]
        for sid in expired:
            del self._sessions[sid]
