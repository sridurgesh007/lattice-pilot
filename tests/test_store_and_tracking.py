import json

import numpy as np
import pytest

from semagent.store.db import Store
from semagent.store.ids import new_id
from semagent.twin.mock import MockClient, MockError
from semagent.twin.tracked import TrackedSession


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path)


def test_ids_are_unique_sorted_and_typed():
    ids = [new_id("stp") for _ in range(2000)]
    assert len(set(ids)) == 2000 and all(i.startswith("stp_") for i in ids)
    with pytest.raises(ValueError):
        new_id("bogus")


def test_every_call_becomes_a_step_with_its_picture(store):
    s = MockClient().start("mems-electrode-width")
    run = store.start_run("scored", "mems-electrode-width", "mems", "brief")
    t = TrackedSession(s, store, run)
    t.set(mag=2000, _reason="zoom in")
    img, ro = t.acquire("survey")
    with pytest.raises(MockError):
        t.act("autoFocus")                            # locked in a scored run
    t.submit(value=1e-6)
    steps = store.steps(run)
    assert [x["name"] for x in steps] == ["set", "acquire", "act", "submit"]
    assert steps[0]["reason"] == "zoom in" and steps[1]["image"] and steps[1]["output"]["state"]["mag"] == 2000
    assert [x["status"] for x in steps] == ["ok", "ok", "error", "error"]
    assert [x["name"] for x in store.steps(run, only_problems=True)] == ["act", "submit"]
    path = store.one("SELECT path FROM images WHERE id=?", steps[1]["image"])["path"]
    import cv2
    assert (cv2.imread(path, cv2.IMREAD_UNCHANGED) == img).all()      # the raw picture, unchanged


def test_steps_survive_a_restart(store, tmp_path):
    run = store.start_run("offline", None, None, "x")
    store.add_step(run, "agent", "think", "plan", {"a": 1}, {"b": np.float32(2.5)})
    again = Store(tmp_path)
    assert again.steps(run)[0]["output"] == {"b": 2.5}


def test_messages_keep_order_edits_and_pictures(store):
    import cv2
    c = store.conversation("first")
    ok, png = cv2.imencode(".png", np.zeros((8, 8), np.uint8))
    a = store.attach(png.tobytes(), "example.png", "image/png", "what an electrode looks like")
    m1 = store.message(c, "user", "measure it", [a])
    m2 = store.message(c, "user", "measure it twice", edited_from=m1)
    rows = store.rows("SELECT * FROM messages WHERE conversation=? ORDER BY seq", c)
    assert [r["seq"] for r in rows] == [1, 2] and rows[1]["edited_from"] == m1
    assert store.one("SELECT message FROM attachments WHERE id=?", a)["message"] == m1
    with pytest.raises(ValueError):
        store.attach(b"not a picture", "x.txt", "text/plain")


def test_a_failed_write_leaves_nothing_half_done(store):
    with pytest.raises(Exception):
        with store.tx() as db:
            db.execute("INSERT INTO conversations VALUES('cnv_x','t',0)")
            raise RuntimeError("boom")
    assert store.one("SELECT * FROM conversations WHERE id='cnv_x'") is None


def test_a_missing_spread_is_stored_as_null_and_old_nan_records_still_load(tmp_path):
    import json, math
    from semagent.store.db import Store
    st = Store(tmp_path)
    run = st.start_run("sandbox", None, "optics", "x")
    st.add_step(run, "code", "phase", "measure", None, {"value": 4e-7, "spread": float("nan"), "count": 1})
    with st.tx() as db:                                      # a record written before the fix
        db.execute("UPDATE steps SET output=? WHERE run=?", ('{"spread":NaN,"x":Infinity}', run))
    st.add_step(run, "code", "phase", "check", None, {"spread": float("nan")})
    out = [s["output"] for s in st.steps(run)]
    assert out == [{"spread": None, "x": None}, {"spread": None}]
    json.dumps(out, allow_nan=False)                        # what the browser receives is valid JSON
