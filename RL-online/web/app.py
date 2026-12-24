"""
Flask server for the 2048 agent web app.

Run:  python web/app.py                         # production server (waitress), port 5000
      python web/app.py --checkpoint checkpoint/model.pt --depth 1   # version 10 with one move of lookahead
      python web/app.py --dev                   # Flask debug server with auto-reload, this computer only

Environment variables (used when imported by another WSGI server):
    CHECKPOINT_PATH, REPLAY_DIR, AI_DEPTH, PORT
"""

import argparse
import json
import os
import sys

import numpy as np
from flask import Flask, jsonify, redirect, render_template, request, send_from_directory, url_for
from werkzeug.exceptions import BadRequest, HTTPException, NotFound, ServiceUnavailable

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(WEB_DIR)
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, WEB_DIR)

from game import ACTION_NAMES  # noqa: E402
from game_session import SessionManager, legal_actions  # noqa: E402
from inference import InferenceAgent  # noqa: E402

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024  # requests are a 4×4 board at most

SETTINGS = {
    "checkpoint": os.environ.get("CHECKPOINT_PATH", os.path.join(ROOT_DIR, "checkpoint", "relay")),
    "replay_dir": os.environ.get("REPLAY_DIR", os.path.join(WEB_DIR, "data", "replays")),
    "history_path": os.path.join(WEB_DIR, "data", "training_history.json"),
    "site_path": os.path.join(WEB_DIR, "data", "site.json"),
    "depth": int(os.environ.get("AI_DEPTH", "0")),
}

_agent: InferenceAgent | None = None
_agent_error: str | None = None
_sessions = SessionManager()

VALID_TILES = frozenset([0] + [1 << k for k in range(1, 16)])  # the network encodes up to 32768


def get_agent() -> InferenceAgent | None:
    """Load the model on first use; None (with _agent_error set) if it can't be."""
    global _agent, _agent_error
    if _agent is None and _agent_error is None:
        path = SETTINGS["checkpoint"]
        if not os.path.exists(path):
            _agent_error = f"Checkpoint not found: {path}"
        else:
            try:
                _agent = InferenceAgent(path, depth=SETTINGS["depth"])
            except Exception as exc:  # corrupt or incompatible checkpoint
                _agent_error = f"Could not load {path}: {exc}"
    return _agent


def require_agent() -> InferenceAgent:
    agent = get_agent()
    if agent is None:
        raise ServiceUnavailable(_agent_error or "No model loaded")
    return agent


# gunicorn (the Replit deployment) imports this module instead of calling main().
# Loading here lets its --preload option share one model between the workers.
if os.environ.get("SERVER_SOFTWARE", "").startswith("gunicorn"):
    get_agent()


# ── Input validation ──────────────────────────────────────────

def json_body() -> dict:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise BadRequest("Expected a JSON object body")
    return data


def parse_board(value) -> np.ndarray:
    """A 4×4 list of ints, each 0 or a power of two from 2 to 32768."""
    if not (isinstance(value, list) and len(value) == 4
            and all(isinstance(row, list) and len(row) == 4 for row in value)):
        raise BadRequest("'board' must be a 4×4 array")
    for row in value:
        for v in row:
            if type(v) is not int or v not in VALID_TILES:
                raise BadRequest("Tiles must be 0 or powers of two from 2 to 32768")
    return np.array(value, dtype=np.int64)


def parse_action(value) -> int:
    if type(value) is not int or not 0 <= value <= 3:
        raise BadRequest("'human_action' must be an integer 0–3 (up, right, down, left)")
    return value


# ── Errors as JSON on /api ────────────────────────────────────

@app.errorhandler(HTTPException)
def handle_http_error(err: HTTPException):
    if request.path.startswith("/api/"):
        return jsonify({"error": err.description}), err.code
    return err


@app.errorhandler(Exception)
def handle_unexpected(err: Exception):
    app.logger.exception("Unhandled error on %s", request.path)
    return jsonify({"error": "Internal server error"}), 500


# ── Routes ────────────────────────────────────────────────────

def load_json(path: str) -> dict:
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@app.context_processor
def site_details():
    """Your name and links, from data/site.json. The page leaves out the blank ones."""
    return {"site": load_json(SETTINGS["site_path"])}


@app.route("/")
def index():
    return render_template("index.html", relay=load_json(SETTINGS["history_path"])["relay"])


@app.route("/play")
@app.route("/how-it-works")
def old_page():
    """These used to be pages of their own. Now they are sections of the one page."""
    return redirect(url_for("index", _anchor=request.path.strip("/")), code=301)


@app.route("/api/replays")
def list_replays():
    replay_dir = SETTINGS["replay_dir"]
    files = []
    if os.path.isdir(replay_dir):
        files = sorted(
            (f for f in os.listdir(replay_dir) if f.endswith(".json")),
            key=lambda f: int("".join(filter(str.isdigit, f)) or "0"),
        )
    return jsonify(files)


@app.route("/api/replays/<filename>")
def get_replay(filename):
    if not filename.endswith(".json"):
        raise BadRequest("Invalid file")
    return send_from_directory(SETTINGS["replay_dir"], filename)  # rejects path traversal


@app.route("/api/move", methods=["POST"])
def ai_move():
    agent = require_agent()
    board = parse_board(json_body().get("board"))
    legal = legal_actions(board)
    if not legal:
        return jsonify({"action": -1, "action_name": "Game Over", "legal": []})
    scores = agent.move_scores(board)
    action = max(scores, key=scores.get)
    return jsonify({"action": action, "action_name": ACTION_NAMES[action], "legal": legal,
                    "scores": scores, **agent.explain(board)})


@app.route("/api/game/new", methods=["POST"])
def new_game():
    session = _sessions.create(require_agent())
    return jsonify(session.get_init_state())


@app.route("/api/game/move", methods=["POST"])
def game_move():
    data = json_body()
    action = parse_action(data.get("human_action"))
    session = _sessions.get(data.get("session_id"))
    if session is None:
        raise NotFound("Game not found or expired — start a new game")
    result = session.process_move(action)
    if result is None:
        raise BadRequest("Illegal move or game over")
    return jsonify(result)


@app.route("/api/game/ai-move", methods=["POST"])
def ai_game_move():
    """Play only the AI's side, for clients that run the human board themselves."""
    session = _sessions.get(json_body().get("session_id"))
    if session is None:
        raise NotFound("Game not found or expired — start a new game")
    return jsonify(session.process_ai_move())


@app.route("/api/training-history")
def training_history():
    return jsonify(load_json(SETTINGS["history_path"]) or {"versions": []})


@app.route("/healthz")
def healthz():
    return jsonify({"ok": True, "model_loaded": _agent is not None, "depth": SETTINGS["depth"]})


# ── Main ──────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="2048 agent web app")
    parser.add_argument("--host", help="default: 0.0.0.0, or 127.0.0.1 with --dev")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 5000)))
    parser.add_argument("--checkpoint", default=SETTINGS["checkpoint"], help="a folder with a relay (default), or a single .pt file")
    parser.add_argument("--replays", default=SETTINGS["replay_dir"], help="replay JSON directory")
    parser.add_argument("--depth", type=int, choices=(0, 1), default=SETTINGS["depth"],
                        help="AI lookahead: 0 = none (default), 1 = one ply over tile spawns, single networks only")
    parser.add_argument("--threads", type=int, default=8, help="waitress worker threads")
    parser.add_argument("--dev", action="store_true", default=os.environ.get("FLASK_DEBUG") == "1",
                        help="use Flask's debug server (also with FLASK_DEBUG=1)")
    args = parser.parse_args()

    # Flask's debugger can run code, so don't offer it to the whole network by default.
    host = args.host or ("127.0.0.1" if args.dev else "0.0.0.0")

    SETTINGS.update(checkpoint=args.checkpoint, replay_dir=args.replays, depth=args.depth)
    if get_agent() is not None:
        print(f"Loaded {args.checkpoint} (lookahead depth {args.depth})")
    else:
        print(f"WARNING: {_agent_error}. AI moves will return 503.")

    print(f"\n2048 web app running at http://{host}:{args.port}  (Ctrl+C to stop)\n")
    if args.dev:
        app.run(host=host, port=args.port, debug=True)
        return
    try:
        from waitress import serve
    except ImportError:
        print("waitress is not installed (pip install waitress); falling back to Flask's dev server.")
        app.run(host=host, port=args.port, debug=False)
        return
    serve(app, host=host, port=args.port, threads=args.threads)


if __name__ == "__main__":
    main()
