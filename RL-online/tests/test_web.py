import time

import pytest

import app as web_app
from conftest import CHECKPOINT, RELAY
from game_session import SessionManager
from inference import InferenceAgent

GOOD = [[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]


@pytest.fixture(scope="module")
def client():
    return web_app.app.test_client()


def test_move_valid(client):
    r = client.post("/api/move", json={"board": GOOD})
    assert r.status_code == 200
    assert r.get_json()["action"] in r.get_json()["legal"]


def test_move_scores_every_option_and_names_the_network(client):
    data = client.post("/api/move", json={"board": GOOD}).get_json()
    assert set(data["scores"]) == {str(a) for a in data["legal"]}      # no move is ruled out
    assert data["action"] == int(max(data["scores"], key=data["scores"].get))
    assert (data["network"], data["networks"]) == (1, 7)
    late = [[32768, 512, 2, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    assert client.post("/api/move", json={"board": late}).get_json()["network"] == 7


def test_a_single_checkpoint_still_explains_every_allowed_option(client, monkeypatch):
    monkeypatch.setattr(web_app, "_agent", InferenceAgent(CHECKPOINT))
    data = client.post("/api/move", json={"board": GOOD}).get_json()
    allowed = {str(a) for a in data["legal"] if a != 2}  # version 10 may not press Down while others are legal
    assert set(data["quantiles"]) == set(data["values"]) == set(data["biased_values"]) == allowed
    for a, q in data["quantiles"].items():
        assert len(q) == 51 and sum(q) / 51 == pytest.approx(data["values"][a], abs=1e-3)
    assert data["scores"] == pytest.approx(data["biased_values"])


def test_relay_refuses_lookahead():
    with pytest.raises(ValueError):
        InferenceAgent(RELAY, depth=1)


@pytest.mark.parametrize("body", [
    None, {}, {"board": "hello"}, {"board": [[2, 0], [0, 2]]},
    {"board": [[3, 0, 0, 0], [0, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]},
    {"board": [[65536, 0, 0, 0], [0, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]},
    {"board": [[2.0, 0, 0, 0], [0, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]},
    {"board": [[True, 0, 0, 0], [0, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]},
])
def test_move_rejects_bad_boards_as_json_400(client, body):
    r = client.post("/api/move", json=body) if body is not None else client.post("/api/move")
    assert r.status_code == 400
    assert "error" in r.get_json()


def test_game_flow_and_bad_actions(client):
    sid = client.post("/api/game/new").get_json()["session_id"]
    for bad in [None, 7, -1, "up", 1.0, True]:
        r = client.post("/api/game/move", json={"session_id": sid, "human_action": bad})
        assert r.status_code == 400, bad
    moved = False
    for a in range(4):
        r = client.post("/api/game/move", json={"session_id": sid, "human_action": a})
        if r.status_code == 200:
            data = r.get_json()
            assert data["move_count"] == 1 and len(data["ai_board"]) == 4
            moved = True
            break
    assert moved


def test_ai_only_moves(client):
    sid = client.post("/api/game/new").get_json()["session_id"]
    for n in range(1, 4):
        data = client.post("/api/game/ai-move", json={"session_id": sid}).get_json()
        assert data["move_count"] == n and data["ai_action"] in range(4) and not data["ai_game_over"]
    assert client.post("/api/game/ai-move").status_code == 400
    assert client.post("/api/game/ai-move", json={"session_id": "nope"}).status_code == 404


def test_ai_that_is_stuck_ends_the_game():
    session = SessionManager().create(web_app.get_agent())
    session.ai_board[:] = [[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]]
    session._plan_ai_move()
    data = session.process_ai_move()
    assert data["ai_action"] == -1 and data["ai_game_over"] and data["ai_spawn"] is None
    count = data["move_count"]
    assert session.process_ai_move()["move_count"] == count
    assert all(session.process_move(a) is None for a in range(4))


def test_unknown_session_is_json_404(client):
    r = client.post("/api/game/move", json={"session_id": "nope", "human_action": 0})
    assert r.status_code == 404 and "error" in r.get_json()


def test_replay_path_traversal_blocked(client):
    assert client.get("/api/replays/..%2F..%2Fconfig.json").status_code in (400, 404)


def test_sessions_are_capped_and_expire_when_idle():
    mgr = SessionManager(ttl=0.2, max_sessions=3)
    agent = web_app.get_agent()
    ids = [mgr.create(agent).id for _ in range(5)]
    assert len(mgr) == 3 and mgr.get(ids[0]) is None and mgr.get(ids[-1]) is not None

    keep = mgr.create(agent).id
    time.sleep(0.12)
    assert mgr.get(keep) is not None      # activity refreshes the timer
    time.sleep(0.12)
    assert mgr.get(keep) is not None
    time.sleep(0.25)
    assert mgr.get(keep) is None
