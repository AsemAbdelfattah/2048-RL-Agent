"""
Flask server for the 2048 DQN interactive web app.

Run:  python app.py
      python app.py --port 3000
"""

import argparse
import json
import os
import sys

import numpy as np
from flask import Flask, jsonify, request, send_from_directory, render_template

# Add parent dir for game/model/config imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from game import Game2048, ACTION_NAMES
from inference import InferenceAgent
from game_session import SessionManager

app = Flask(__name__, static_folder="static", template_folder="templates")

# Globals
_agent: InferenceAgent | None = None
_sessions = SessionManager()

REPLAY_DIR = os.path.join(os.path.dirname(__file__), "data", "replays")
HISTORY_PATH = os.path.join(os.path.dirname(__file__), "data", "training_history.json")
CHECKPOINT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "checkpoint", "model.pt")


def _load_agent():
    global _agent
    if _agent is not None:
        return
    if os.path.isfile(CHECKPOINT_PATH):
        _agent = InferenceAgent(CHECKPOINT_PATH)
    else:
        print(f"WARNING: Checkpoint not found at {CHECKPOINT_PATH}")
        print("AI moves will fail. Train a model first.")


# Load agent at import time so gunicorn workers (with --preload) have it ready
_load_agent()


# ── Routes ────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


# @app.route("/api/replays")
# def list_replays():
#     if os.path.isdir(REPLAY_DIR):
#         files = sorted(
#             [f for f in os.listdir(REPLAY_DIR) if f.endswith(".json")],
#             key=lambda f: int("".join(filter(str.isdigit, f)) or "0"),
#         )
#     else:
#         files = []
#     return jsonify(files)
#
#
# @app.route("/api/replays/<filename>")
# def get_replay(filename):
#     if not filename.endswith(".json"):
#         return jsonify({"error": "Invalid file"}), 400
#     return send_from_directory(REPLAY_DIR, filename)


@app.route("/api/move", methods=["POST"])
def ai_move():
    if _agent is None:
        return jsonify({"error": "No model loaded"}), 503

    data = request.get_json()
    board = np.array(data["board"], dtype=np.int64)

    env = Game2048(size=4)
    env.board = board.copy()
    legal_actions = env.get_legal_actions()

    if not legal_actions:
        return jsonify({"action": -1, "action_name": "Game Over", "legal": []})

    result = _agent.select_action_detailed(board, legal_actions)
    return jsonify({
        "action": result["action"],
        "action_name": ACTION_NAMES[result["action"]],
        "legal": legal_actions,
        "quantiles": result["quantiles"],
        "values": result["values"],
        "biased_values": result["biased_values"],
    })


@app.route("/api/game/new", methods=["POST"])
def new_game():
    if _agent is None:
        return jsonify({"error": "No model loaded"}), 503

    session = _sessions.create(_agent)
    return jsonify(session.get_init_state())


@app.route("/api/game/move", methods=["POST"])
def game_move():
    data = request.get_json()
    session_id = data.get("session_id")
    human_action = data.get("human_action")

    session = _sessions.get(session_id)
    if session is None:
        return jsonify({"error": "Session not found"}), 404

    result = session.process_move(human_action)
    if result is None:
        return jsonify({"error": "Illegal move or game over"}), 400

    return jsonify(result)


@app.route("/api/game/ai-move", methods=["POST"])
def ai_game_move():
    data = request.get_json()
    session_id = data.get("session_id")

    session = _sessions.get(session_id)
    if session is None:
        return jsonify({"error": "Session not found"}), 404

    result = session.process_ai_move()
    return jsonify(result)


@app.route("/api/training-history")
def training_history():
    if os.path.isfile(HISTORY_PATH):
        with open(HISTORY_PATH) as f:
            return jsonify(json.load(f))
    return jsonify({"versions": []})


# ── Main ──────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="2048 DQN Web App")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    port = args.port or int(os.environ.get("PORT", 5000))

    print(f"\n2048 DQN Web App running at http://0.0.0.0:{port}")
    print("Press Ctrl+C to stop\n")

    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug, threaded=True)
