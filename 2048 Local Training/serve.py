"""
HTTP server for the 2048 DQN web viewer.

Run:  python serve.py             # starts on port 8000
      python serve.py --port 3000 # custom port

Handles:
    GET  /                → serves viewer.html
    GET  /replays/        → JSON list of available replay files
    GET  /replays/<file>  → serves a replay JSON file
    POST /api/move        → DQN inference: receives board, returns best action

No external dependencies — uses Python's built-in http.server.
"""

import argparse
import json
import os
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

import numpy as np

from config import Config
from game import Game2048, ACTION_NAMES
from agent import DQNAgent


# ── Globals (loaded once at startup) ─────────────────────────
_agent: DQNAgent | None = None
_cfg: Config = Config()


def _load_agent():
    """Load the DQN agent from the latest checkpoint."""
    global _agent
    _agent = DQNAgent(_cfg)

    # Find latest checkpoint
    ckpt_dir = _cfg.checkpoint_dir
    if os.path.isdir(ckpt_dir):
        pts = [f for f in os.listdir(ckpt_dir) if f.endswith(".pt")]
        if pts:
            pts.sort(key=lambda f: os.path.getmtime(os.path.join(ckpt_dir, f)))
            ckpt_path = os.path.join(ckpt_dir, pts[-1])
            try:
                _agent.load(ckpt_path)
                print(f"Loaded agent from: {ckpt_path}")
            except RuntimeError as e:
                print(f"Warning: Checkpoint incompatible with current model architecture.")
                print(f"  ({e})")
                print(f"  Starting with untrained weights. Train a new checkpoint first.")
            # Force no exploration
            _agent.total_steps = _cfg.epsilon_decay_steps + 1
            return

    print("Warning: No checkpoint found. AI moves will be random.")


class ViewerHandler(SimpleHTTPRequestHandler):
    """Custom handler that serves the viewer + replay API + move API."""

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self._serve_file("viewer.html", "text/html")

        elif self.path == "/replays/" or self.path == "/replays":
            self._serve_replay_list()

        elif self.path.startswith("/replays/"):
            filename = self.path.split("/replays/", 1)[1]
            filepath = os.path.join(_cfg.replay_dir, filename)
            if os.path.isfile(filepath):
                self._serve_file(filepath, "application/json")
            else:
                self.send_error(404, f"Replay not found: {filename}")

        else:
            # Fallback: serve static files from current directory
            super().do_GET()

    def do_POST(self):
        if self.path == "/api/move":
            self._handle_move()
        else:
            self.send_error(404, "Not found")

    def _serve_file(self, path, content_type):
        try:
            with open(path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", len(data))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)
        except FileNotFoundError:
            self.send_error(404, f"File not found: {path}")

    def _serve_replay_list(self):
        replay_dir = _cfg.replay_dir
        if os.path.isdir(replay_dir):
            files = [f for f in os.listdir(replay_dir) if f.endswith(".json")]
        else:
            files = []
        data = json.dumps(files).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(data))
        self.end_headers()
        self.wfile.write(data)

    def _handle_move(self):
        """Receive a board state, run DQN inference, return the best action."""
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)

        try:
            request = json.loads(body)
            board = np.array(request["board"], dtype=np.int64)

            # Build a temporary game to check legal actions
            env = Game2048(size=4)
            env.board = board.copy()
            legal_actions = env.get_legal_actions()

            if not legal_actions:
                response = {"action": -1, "action_name": "Game Over", "legal": []}
            else:
                action = _agent.select_action(board, legal_actions)
                response = {
                    "action": action,
                    "action_name": ACTION_NAMES[action],
                    "legal": legal_actions,
                }

            data = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", len(data))
            self.end_headers()
            self.wfile.write(data)

        except Exception as e:
            error = json.dumps({"error": str(e)}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", len(error))
            self.end_headers()
            self.wfile.write(error)

    def log_message(self, format, *args):
        """Suppress default logging for clean output (keep errors)."""
        if args and "POST" in str(args[0]):
            return  # suppress noisy AI move logs
        super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser(description="2048 DQN Web Viewer")
    parser.add_argument("--port", type=int, default=8000, help="Server port (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Don't open browser automatically")
    args = parser.parse_args()

    # Ensure replay dir exists
    Path(_cfg.replay_dir).mkdir(parents=True, exist_ok=True)

    # Load the agent
    _load_agent()

    # Start server
    server = HTTPServer(("", args.port), ViewerHandler)
    url = f"http://localhost:{args.port}"
    print(f"\n2048 DQN Viewer running at {url}")
    print("Press Ctrl+C to stop\n")

    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
