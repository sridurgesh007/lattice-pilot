import json
from types import SimpleNamespace as NS

import pytest

from semagent.agent.loop import Agent
from semagent.agent.tools import TOOLS, Toolbox
from semagent.agent.workbench import Workbench
from semagent.store.db import Store
from semagent.twin.mock import MockClient


class Scripted:
    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        self.beta = NS(messages=NS(stream=self._stream))

    def _stream(self, **req):
        self.requests.append({**req, "messages": list(req["messages"])})
        r = self.replies.pop(0)

        class S:
            def __enter__(s): return s
            def __exit__(s, *a): return False
            def get_final_message(s): return NS(usage=NS(input_tokens=10, cache_read_input_tokens=0, output_tokens=2), **r)
        return S()


def use(*calls):
    return {"stop_reason": "tool_use", "content": [NS(type="tool_use", id=f"u{i}", name=n, input=a) for i, (n, a) in enumerate(calls)]}


def words(t):
    return {"stop_reason": "end_turn", "content": [NS(type="text", text=t)]}


@pytest.fixture
def bench(tmp_path):
    return Workbench(MockClient(), Store(tmp_path))


def test_every_tool_is_wired_and_strict(bench):
    box = Toolbox(bench)
    for t in TOOLS:
        s = t["input_schema"]
        assert t["strict"] and s["additionalProperties"] is False and set(s["required"]) == set(s["properties"])
        assert "not wired" not in json.dumps(box.call(t["name"], {k: None for k in s["properties"]})[0])


def test_a_scored_run_from_request_to_episode(bench):
    box = Toolbox(bench)
    claude = Scripted(
        use(("read_challenge", {"challenge_id": "mems-electrode-width"})),
        use(("open_challenge", {"challenge_id": "mems-electrode-width"})),
        use(("set_spec", {"quantity": None, "feature": None, "phase": None, "reason": "rules reading is right"})),
        use(("measure", {"changes_json": json.dumps({"setup": {"detector": "bse"}}), "submit": True, "reason": "BSE shows the metal", "roi_annotation": None})),
        use(("finish", {"outcome": "success", "value": None, "failure": None})),
        words("Measured and submitted."))
    out = Agent(claude, box).say("Solve the electrode challenge")
    assert out["text"] == "Measured and submitted."
    measured = next(c for c in out["calls"] if c[0] == "measure")[2]
    assert measured["submitted"]["correct"] and measured["confident"]
    run = bench.store.one("SELECT * FROM runs")
    assert run["outcome"] == "success" and bench.store.one("SELECT * FROM episodes WHERE run=?", run["id"])
    assert bench.store.one("SELECT * FROM recipe_outcomes")["success"] == 1
    # Run state reaches Claude in compact form, and history is never rewritten.
    last = claude.requests[-1]["messages"]
    for a, b in zip(claude.requests, claude.requests[1:]):
        assert b["messages"][:len(a["messages"])] == a["messages"]
    assert claude.requests[-1]["model"] == "claude-opus-5-5"


def test_look_returns_a_small_picture_only_on_request(bench):
    bench.open_sandbox("mems", 3, "width of electrodes")
    bench.session.set(mag=500)
    bench.session.acquire("survey")
    info, png = Toolbox(bench).call("look", {"image_id": None, "box": [0, 0, 512, 384], "size": 256, "show_annotations": False})
    assert png and info["shown_px"] == [256, 192] and info["scale_from_original"] == 2


def test_bad_arguments_and_unknown_tools_come_back_as_errors(bench):
    box = Toolbox(bench)
    assert "error" in box.call("open_valves", {})[0]
    assert "error" in box.call("measure", {"submit": True})[0]
    assert "start a sandbox" in box.call("steps", {"only_problems": False, "last": 5})[0]["error"]


def test_the_agent_cannot_approve_its_own_lesson(bench):
    names = {t["name"] for t in TOOLS}
    assert "approve_lesson" not in names and "decide_lesson" not in names


def test_a_task_can_run_again_with_its_stored_recipe(bench):
    """Memory is reused on the second run: the stored recipe must load cleanly."""
    for seed in (3, 4):
        bench.open_sandbox("mems", seed, "Measure the width of the electrodes.")
        bench.spec = None
        r = bench.measure(None, False, "again", auto_finish=True)
        assert r["recipe"]
    assert bench.store.one("SELECT COUNT(*) AS n FROM recipes")["n"] == 1
    assert bench.store.one("SELECT COUNT(*) AS n FROM recipe_outcomes")["n"] == 2


def test_the_agent_marks_a_region_segments_it_and_sees_its_outline(bench, monkeypatch):
    monkeypatch.setenv("SEMAGENT_SAM", "off")
    bench.open_sandbox("optics", 5, "Measure the diameter of the pillars.")
    bench.measure(None, False, "first pass")
    box = Toolbox(bench)
    a, _ = box.call("annotate", {"image_id": None, "kind": "box", "geometry_json": "[400, 280, 220, 200]", "label": "pillars", "note": "test"})
    assert a["status"] == "draft" and a["author"] == "agent"
    m, _ = box.call("segment", {"image_id": None, "prompt_ids": [a["id"]], "label": "pillars"})
    assert m["kind"] == "mask" and "outline" in m and m["source"]["model"] == "classical-otsu"
    info, png = box.call("look", {"image_id": None, "box": None, "size": 256, "show_annotations": True})
    assert png and info["annotations_drawn"] == 2
    listed, _ = box.call("annotations", {"image_id": None, "include_rejected": False})
    assert {x["kind"] for x in listed["annotations"]} == {"box", "mask"}
    bad, _ = box.call("annotate", {"image_id": None, "kind": "box", "geometry_json": "[5000, 5000, 3, 3]", "label": "", "note": ""})
    assert "error" in bad                                 # a wrong shape comes back as text the agent can act on
    status, _ = box.call("sam_status", {})
    assert status["readiness"]["ready"] is False
