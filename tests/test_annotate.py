"""Annotations, segmentation, going to a region, and SAM versions."""
import json
import os

import cv2
import numpy as np
import pytest

from semagent.agent.workbench import Workbench
from semagent.annotate import geometry as g
from semagent.pipeline.measure import Result
from semagent.pipeline.runner import Runner
from semagent.store.db import Store
from semagent.twin.mock import MockClient


@pytest.fixture
def bench(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMAGENT_SAM", "off")             # classical masks: fast and the same every time
    return Workbench(MockClient(), Store(tmp_path))


def picture(bench, img=None):
    bench.open_sandbox("optics", 5, "Measure the diameter of the pillars.")
    if img is None:
        img = np.full((768, 1024), 9000, np.uint16)
        cv2.circle(img, (300, 300), 40, 40000, -1)
        img = cv2.GaussianBlur(img, (0, 0), 1.5)
    return bench.store.save_image(bench.run, img, 1e-8, {"stage": {"x": 0.0, "y": 0.0}, "mag": 1000, "focus": 0.01}, "test")


def test_shapes_are_checked_and_repaired():
    assert g.box([-10, -10, 50, 40], 100, 100) == [0.0, 0.0, 40.0, 30.0]
    with pytest.raises(g.ShapeError):
        g.box([200, 200, 5, 5], 100, 100)
    bow = g.polygon([[0, 0], [40, 40], [40, 0], [0, 40]], 100, 100)       # crosses itself: largest part kept
    assert len(bow) >= 3
    with pytest.raises(g.ShapeError):
        g.points([[5, 5, 0]], 100, 100)                                # only 'not this' points say nothing


def test_agent_drafts_only_a_person_accepts_and_revisions_replace(bench):
    iid = picture(bench)
    a = bench.annotate(iid, "box", [250, 250, 100, 100], "pillar", "first try", author="agent")
    assert a["status"] == "draft" and a["author"] == "agent"
    b = bench.revise(a["id"], [255, 255, 90, 90], "tighter", author="agent")
    assert b["parent"] == a["id"] and b["version"] == 2
    bench.ann.decide(b["id"], True)
    assert bench.ann.get(a["id"])["status"] == "replaced"
    coco = bench.ann.coco()
    assert len(coco["annotations"]) == 1 and coco["annotations"][0]["semagent_annotation"] == b["id"]
    steps = [s["name"] for s in bench.store.steps(bench.run)]
    assert "draw_box" in steps and "revise" in steps and "accept" in steps   # every annotation is in the run's trajectory


def test_segment_from_a_box_gives_the_feature_not_the_background(bench):
    iid = picture(bench)
    box = bench.annotate(iid, "box", [240, 240, 120, 120], "pillar", author="user")
    m = bench.segment(iid, [box["id"]], "pillar", author="user")
    assert m["kind"] == "mask" and m["source"]["model"] == "classical-otsu"
    assert abs(m["area_px"] - np.pi * 40 ** 2) / (np.pi * 40 ** 2) < 0.05
    assert m["outline"] and len(m["outline"][0]) >= 8
    pts = bench.annotate(iid, "points", [[300, 300, 1], [250, 250, 0]], "pillar", author="user")
    m2 = bench.segment(iid, [pts["id"]], "pillar", author="user")
    assert g.iou(bench.ann.get(m["id"])["geometry"], bench.ann.get(m2["id"])["geometry"]) > 0.9


def test_go_to_region_notices_and_corrects_a_stage_slip(bench):
    bench.open_sandbox("optics", 5, "Measure the diameter of the pillars.")
    bench.measure(None, False, "first pass")
    row = bench.store.rows("SELECT id FROM images WHERE run=? AND role='survey' ORDER BY created", bench.run)[0]
    x, y, w, h = bench.candidates(row["id"])[0]["box"]
    s = max(40, 0.3 * min(w, h))
    a = bench.annotate(row["id"], "box", [x - s / 2, y - s / 2, s, s], "corner", author="user")
    real, hit = bench.session.s.set, []

    def slip(**v):
        if "stageX" in v and not hit:
            hit.append(1)
            v = {**v, "stageX": v["stageX"] + 9e-6}
        return real(**v)
    bench.session.s.set = slip
    got = bench.go_to_roi(a["id"], 0.6, "test", "user")
    bench.session.s.set = real
    assert got["arrival"] == "confirmed" and got["corrected"]
    assert np.hypot(*got["offset_px"]) < 15
    carried = bench.ann.get(got["carried"])
    assert carried["image"] == got["image"] and carried["source"]["from"] == a["id"]


def test_features_under_eight_pixels_are_never_sure():
    class Fake(Runner):
        def __init__(self):
            self.tol, self.r = 0.03, {"check": {"second_mag_ratio": 0.6, "max_disagreement": 0.3}}
            self.s = type("S", (), {"readouts": lambda s: {"mag": 1000}, "set": lambda s, **k: None})()

        def measure_here(self, label="measure"):
            r = Result(4.0e-7, 1e-9, 20, "test")
            r.pixel = 1e-7                                       # 4 px: two pictures may agree and still be wrong
            return r
    value, sure, why = Fake().check(Fake().measure_here())
    assert not sure and "too small" in why


def test_training_needs_people_and_two_runs_and_only_a_person_switches(bench, tmp_path):
    r = bench.models.readiness()
    assert not r["ready"] and "need" in r["why"]
    with pytest.raises(ValueError):
        bench.models.train("try")
    with pytest.raises(ValueError):
        bench.models.activate("mdl_nothing")
    dec = tmp_path / "decoder.pt"
    dec.write_bytes(b"x")
    with bench.store.tx() as db:
        db.execute("INSERT INTO models VALUES('mdl_t','sam2-mask-decoder','sam2.1-hiera-tiny',?,'candidate','[]','[]','{}','t',0,NULL)", (str(dec),))
    bench.models.activate("mdl_t")
    assert bench.seg.decoder_path == str(dec) and bench.models.status()["active"] == "mdl_t"
    bench.models.activate("original")
    assert bench.seg.decoder_path is None and bench.models.status()["active"] == "sam2.1-hiera-tiny"


def test_training_tests_with_the_box_people_drew_not_a_perfect_one(bench):
    iid = picture(bench)
    box = bench.annotate(iid, "box", [230, 220, 150, 160], "pillar", author="user")
    m = bench.segment(iid, [box["id"]], "pillar", author="user")
    bench.ann.decide(m["id"], True)
    ex = [e for e in bench.models._examples() if e["id"] == m["id"]][0]
    assert bench.models._prompt_box(ex) == [230.0, 220.0, 380.0, 380.0]


def test_your_own_colour_picture_can_be_outlined_but_not_navigated_to(bench):
    img = np.full((300, 400, 4), 40, np.uint8)
    cv2.circle(img, (200, 150), 50, (60, 200, 220, 255), -1)          # colour with alpha, like a screenshot
    iid = bench.add_picture(img, "sample.png")
    row = bench.store.one("SELECT * FROM images WHERE id=?", iid)
    assert row["run"] is None and row["role"] == "upload"
    box = bench.annotate(iid, "box", [130, 80, 140, 140], "blob", author="user")
    m = bench.segment(iid, [box["id"]], "blob", author="user")
    assert abs(m["area_px"] - np.pi * 50 ** 2) / (np.pi * 50 ** 2) < 0.06
    bench.open_sandbox("optics", 5, "Measure the diameter of the pillars.")
    with pytest.raises(ValueError):
        bench.go_to_roi(box["id"])                                     # no stage position behind an uploaded picture
