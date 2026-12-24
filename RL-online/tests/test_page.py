"""The web page itself: markup, assets, and the browser's copy of the game rules."""

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

import app as web_app
from conftest import RELAY
from game import Game2048

STATIC = Path(web_app.app.static_folder)
VOID = {"meta", "link", "br", "input", "img", "hr"}


class Page(HTMLParser):
    """Checks that tags close in order, and collects ids and references to them."""

    def __init__(self, html):
        super().__init__()
        self.open, self.ids, self.refs, self.assets = [], [], set(), set()
        self.feed(html)
        assert not self.open, f"never closed: {self.open}"

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag not in VOID:
            self.open.append((tag, self.getpos()[0]))
        if "id" in attrs:
            self.ids.append(attrs["id"])
        for name in ("aria-controls", "aria-labelledby", "aria-describedby", "for"):
            self.refs.update(attrs.get(name, "").split())
        if attrs.get("href", "").startswith("#"):
            self.refs.add(attrs["href"][1:])
        for url in (attrs.get("src", ""), attrs.get("href", "")):
            if url.startswith("/static/"):
                self.assets.add(url)

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        name, line = self.open.pop()
        assert name == tag, f"</{tag}> on line {self.getpos()[0]} closes <{name}> from line {line}"


OWNER = {"name": "Ada <Example>", "email": "ada@example.com", "github_url": "https://example.com/ada", "cv_url": "/static/cv.pdf"}


def get(path):
    return web_app.app.test_client().get(path).get_data(as_text=True)


@pytest.fixture(params=[{}, OWNER], ids=["blank details", "with details"])
def owner(request, tmp_path, monkeypatch):
    path = tmp_path / "site.json"
    path.write_text(json.dumps(request.param))
    monkeypatch.setitem(web_app.SETTINGS, "site_path", str(path))
    return request.param


def test_markup_is_balanced_and_references_exist(owner):
    page = Page(get("/"))
    assert len(page.ids) == len(set(page.ids)), "duplicate ids"
    assert page.refs <= set(page.ids), f"missing ids: {page.refs - set(page.ids)}"
    client = web_app.app.test_client()
    assert page.assets
    for url in page.assets - {owner.get("cv_url")}:
        assert client.get(url).status_code == 200, url


def test_owner_details_show_only_when_filled_in(owner):
    html = get("/")
    assert ("Built by" in html) == ("mailto:" in html) == ("#contact" in html) == bool(owner)
    assert "Ada <Example>" not in html  # escaped


@pytest.mark.parametrize("path", ["/play", "/how-it-works"])
def test_old_addresses_lead_to_their_section(path):
    response = web_app.app.test_client().get(path)
    assert response.status_code == 301 and response.location == f"/#{path[1:]}"
    assert path[1:] in Page(get("/")).ids


def test_scripts_only_look_up_ids_the_page_has():
    page = Page(get("/"))
    scripts = "".join((STATIC / url.removeprefix("/static/")).read_text() for url in page.assets if url.endswith(".js"))
    wanted = set(re.findall(r"""getElementById\('([\w-]+)'\)""", scripts))
    assert wanted and wanted <= set(page.ids), f"missing ids: {wanted - set(page.ids)}"


def test_scores_agree_within_the_record_of_the_ten_versions():
    history = web_app.app.test_client().get("/api/training-history").get_json()
    scores = {run["version"]: run["avg_score"] for run in history["timeline"]["runs"]}
    assert sorted(scores) == list(range(1, 11))
    for version in history["versions"]:
        assert scores[version["version"]] == version["avg_score"]


def test_relay_chart_shows_the_networks_that_play():
    chart = web_app.app.test_client().get("/api/training-history").get_json()["relay"]
    relay = json.loads((Path(RELAY) / "relay.json").read_text())
    assert [s["start"] for s in chart["stretches"]] == [0, *relay["cuts"]]
    reached = [s["reached"] for s in chart["stretches"]]
    assert reached[0] == 1 and reached == sorted(reached, reverse=True)
    assert len(re.findall(r"<strong>Network \d</strong>", get("/"))) == len(relay["networks"])


def test_recorded_game_follows_the_rules():
    script = (STATIC / "js" / "watch.js").read_text()
    recorded = json.loads(re.search(r"const RECORDED = (\[.*?\n\]);", script, re.S)[1].replace("'", '"'))
    boards = [np.array([0 if h == "0" else 2 ** int(h, 16) for h in step[0]]).reshape(4, 4) for step in recorded]
    cuts = json.loads((Path(RELAY) / "relay.json").read_text())["cuts"]
    for i, (_, action, scores, legal, network) in enumerate(recorded):
        assert scores[action] == max(scores) and action in legal
        assert network == 1 + sum(boards[i].sum() >= cut for cut in cuts)
        assert legal == [a for a in range(4) if (Game2048._move(boards[i], a)[0] != boards[i]).any()]
        if i + 1 < len(boards):
            moved, _ = Game2048._move(boards[i], action)
            new = boards[i + 1] != moved
            assert new.sum() == 1 and moved[new][0] == 0 and boards[i + 1][new][0] in (2, 4)
    assert boards[0].max() == 16384 and boards[-1].max() == 32768


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_scripts_can_share_the_page(tmp_path):
    """They all run in one page, so no two may declare the same constant, variable or function."""
    names = re.findall(r'<script src="/static/js/([\w.]+)">', get("/"))
    texts = [(STATIC / "js" / name).read_text() for name in names]
    together = tmp_path / "together.js"
    together.write_text("\n".join(texts))
    subprocess.run(["node", "--check", together], check=True, capture_output=True)
    functions = re.findall(r"^(?:async )?function (\w+)", "\n".join(texts), re.M)
    assert len(names) == 6 and len(functions) == len(set(functions))


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_browser_game_rules_match_the_python_engine():
    rng = np.random.RandomState(0)
    boards = [np.where(rng.rand(4, 4) < 0.35, 0, 2 ** rng.randint(1, 5, (4, 4))).tolist() for _ in range(300)]
    script = (STATIC / "js" / "engine.js").read_text() + """
        const boards = JSON.parse(require('fs').readFileSync(0, 'utf8'));
        console.log(JSON.stringify(boards.map(b => [0, 1, 2, 3].map(a => {
          const m = moveBoard(b, a), t = moveBoardTracked(b, a);
          return [m.board, m.score, t.board, t.score, getLegalActions(b).includes(a)];
        }))));"""
    out = subprocess.run(["node", "-e", script], input=json.dumps(boards),
                         capture_output=True, text=True, check=True).stdout
    for board, moves in zip(boards, json.loads(out)):
        for action, (moved, score, tracked, tracked_score, legal) in enumerate(moves):
            expected, points = Game2048._move(np.array(board), action)
            assert moved == tracked == expected.tolist()
            assert score == tracked_score == points
            assert legal == (expected.tolist() != board)
