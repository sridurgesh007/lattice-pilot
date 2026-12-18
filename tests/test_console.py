import base64
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from semagent.store.db import Store
from semagent.ui.server import Console, make_app

from test_agent import Scripted, use, words

H = {"x-semagent": "1"}


def web(tmp_path, claude=None):
    c = Console(Store(tmp_path), None, claude)
    return c, TestClient(make_app(c, {"testserver"}), headers=H)


def wait(w, cond, s=120):
    end = time.time() + s
    while time.time() < end:
        st = w.get("/api/state").json()
        if cond(st):
            return st
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_buttons_work_without_claude(tmp_path):
    c, w = web(tmp_path)
    assert w.post("/api/measure", json={"submit": False}).status_code == 409
    w.post("/api/open", json={"kind": "scored", "challenge_id": "mems-electrode-width"})
    wait(w, lambda s: not s["busy"] and s["run"])
    w.post("/api/measure", json={"submit": True})
    st = wait(w, lambda s: not s["busy"])
    steps = w.get(f"/api/runs/{st['run']}/steps").json()
    assert any(s["name"] == "submit" and s["output"]["correct"] for s in steps)
    img = next(s["image"] for s in steps if s["image"])
    assert w.get(f"/api/images/{img}").content[:4] == b"\x89PNG"
    assert w.get(f"/api/runs/{st['run']}/steps?problems=true").json() is not None
    mem = w.get("/api/memory").json()
    assert mem["recipes"][0]["stats"]["tries"] == 1 and mem["episodes"][0]["outcome"] == "success"


def test_chat_with_pictures_and_edits(tmp_path):
    claude = lambda: Scripted(words("I see the example. Ready."), words("Second answer."))
    c, w = web(tmp_path, claude)
    cid = w.post("/api/conversations", json={"title": "t"}).json()["id"]
    ok, png = cv2.imencode(".png", np.full((20, 30), 200, np.uint8))
    aid = w.post("/api/uploads", json={"name": "electrode.png", "data_base64": base64.b64encode(png.tobytes()).decode(), "caption": "an electrode"}).json()["id"]
    w.post(f"/api/conversations/{cid}/ask", json={"text": "This is what I mean", "attachments": [aid]})
    wait(w, lambda s: not s["busy"])
    msgs = w.get(f"/api/conversations/{cid}").json()
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[0]["attachments"][0]["caption"] == "an electrode"
    assert w.post(f"/api/conversations/{cid}/ask", json={"text": "again", "attachments": [aid]}).status_code == 422   # used already
    w.post(f"/api/conversations/{cid}/ask", json={"text": "This is what I really mean", "attachments": [], "edited_from": msgs[0]["id"]})
    wait(w, lambda s: not s["busy"])
    msgs = w.get(f"/api/conversations/{cid}").json()
    assert msgs[2]["edited_from"] == msgs[0]["id"] and msgs[3]["text"] == "Second answer."
    assert w.get(f"/api/attachments/{aid}").content[:4] == b"\x89PNG"


def test_no_claude_gives_a_clear_note(tmp_path):
    c, w = web(tmp_path)
    cid = w.post("/api/conversations", json={"title": "t"}).json()["id"]
    w.post(f"/api/conversations/{cid}/ask", json={"text": "hello", "attachments": []})
    wait(w, lambda s: not s["busy"])
    assert "not connected" in w.get(f"/api/conversations/{cid}").json()[-1]["text"]


def test_other_sites_and_bad_uploads_are_refused(tmp_path):
    c, _ = web(tmp_path)
    app = make_app(c, {"127.0.0.1:8780"})
    assert TestClient(app, base_url="http://evil.example").get("/api/state").status_code == 403
    good = TestClient(app, base_url="http://127.0.0.1:8780")
    assert good.post("/api/open", json={"kind": "sandbox"}).status_code == 403
    w = TestClient(app, base_url="http://127.0.0.1:8780", headers=H)
    assert w.post("/api/uploads", json={"name": "x.png", "data_base64": base64.b64encode(b"not an image").decode()}).status_code == 422


def test_a_failing_job_is_never_silent(tmp_path):
    c, w = web(tmp_path)
    w.post("/api/open", json={"kind": "sandbox", "specimen": "mems", "seed": 3, "brief": "Measure the width of the electrodes."})
    wait(w, lambda s: not s["busy"] and s["run"])
    def boom(*a, **k):
        raise RuntimeError("the stage jammed")
    c.bench.measure = boom
    w.post("/api/measure", json={"submit": False})
    st = wait(w, lambda s: not s["busy"])
    assert "the stage jammed" in st["problem"]
    assert any(s["status"] == "error" and "stage jammed" in s["reason"] for s in w.get(f"/api/runs/{st['run']}/steps").json())


def test_a_new_agent_keeps_what_was_said_earlier_in_the_chat(tmp_path):
    first = Scripted(words("Noted: soimems, hard start."))
    second = Scripted(words("Doing it."))
    makers = iter([first, second])
    c, w = web(tmp_path, lambda: next(makers))
    cid = w.post("/api/conversations", json={"title": "t"}).json()["id"]
    w.post(f"/api/conversations/{cid}/ask", json={"text": "Use soimems with the hard start."})
    wait(w, lambda s: not s["busy"])
    c._agents.clear()                                      # as after an error or a restart
    w.post(f"/api/conversations/{cid}/ask", json={"text": "Please do the task above now."})
    wait(w, lambda s: not s["busy"])
    sent = second.requests[0]["messages"][0]["content"][-1]["text"]
    assert "Use soimems with the hard start." in sent and "Noted: soimems" in sent and "do the task above" in sent
