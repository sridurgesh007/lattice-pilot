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
            class S:                                             # a stand-in that really changes magnification
                mag = 1000.0
                def readouts(self): return {"mag": self.mag}
                def set(self, _reason="", **k): self.mag = k.get("mag", self.mag)
            self.s = S()

        def measure_here(self, label="measure"):
            r = Result(4.0e-7, 1e-9, 20, "test")
            r.pixel = 1e-7                                       # 4 px: two pictures may agree and still be wrong
            return r
    value, sure, why = Fake().check(Fake().measure_here())
    assert not sure and "too small" in why


def test_training_needs_two_runs_and_the_agent_switches_only_on_a_good_test(bench, tmp_path):
    r = bench.models.readiness()
    assert not r["ready"] and "need" in r["why"]
    with pytest.raises(ValueError):
        bench.models.train("try")
    with pytest.raises(ValueError):
        bench.models.activate("mdl_nothing")
    dec = tmp_path / "decoder.pt"
    dec.write_bytes(b"x")
    with bench.store.tx() as db:
        db.execute("INSERT INTO models(id,kind,base,path,status,trained_on,held_out,report,reason,created) "
                   "VALUES('mdl_t','sam2-mask-decoder','sam2.1-hiera-tiny',?,'candidate','[]','[]','{\"recommend\": \"keep the original\"}','t',0)", (str(dec),))
    with pytest.raises(ValueError):          # the agent may not switch to a version its test did not recommend
        bench.models.activate("mdl_t", by="agent")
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


def test_a_saved_reference_is_searched_for_first_and_scored_runs_need_trust(tmp_path):
    from semagent.agent.workbench import Workbench
    from semagent.store.db import Store
    from semagent.twin.mock import MockClient
    b = Workbench(MockClient(), Store(tmp_path))
    b.open_sandbox("optics", 5, "Measure the diameter of the pillars.")
    b.measure(None, False, "first look")
    survey = b.store.one("SELECT id FROM images WHERE role='survey' ORDER BY created LIMIT 1")["id"]
    region = b.candidates(survey)[0]
    a = b.annotate(survey, "box", region["box"], "pillar", "the patterned square", author="agent")
    ref = b.save_reference(a["id"], note="taught in the sandbox")
    assert ref["status"] == "trial" and ref["key"].endswith(":pillar")
    # Trial references are used in the sandbox, not in a scored run until they have worked once.
    assert b.refs.recall(ref["key"], "optics", scored=False) and not b.refs.recall(ref["key"], "optics", scored=True)
    b.open_sandbox("optics", 6, "Measure the diameter of the pillars.")
    got = b.measure(None, False, "use what was taught")
    names = [s["name"] for s in b.store.steps(b.run)]
    assert "references" in names and "reference" in names
    if got.get("reference"):
        r = b.refs.get(ref["id"])
        assert r["hits"] + r["misses"] == 1
    # A rejected annotation can never teach.
    b.ann.decide(a["id"], False)
    with pytest.raises(ValueError):
        b.save_reference(a["id"])


def test_the_agent_may_accept_but_never_overrule_a_person(bench):
    iid = picture(bench)
    a = bench.annotate(iid, "box", [250, 250, 100, 100], "pillar", author="agent")
    got = bench.ann.decide(a["id"], True, "edge followed", by="agent")
    assert got["status"] == "accepted" and got["decided_by"] == "agent"
    ref = bench.save_reference(a["id"], "diameter", "pillar")
    assert ref["status"] == "trial"                    # accepted by the agent alone: still a trial reference
    bench.ann.decide(a["id"], False, by="user")
    with pytest.raises(g.ShapeError):
        bench.ann.decide(a["id"], True, by="agent")
    assert [s for s in bench.store.steps(bench.run) if s["name"] == "accept"][0]["actor"] == "agent"


def test_the_agent_can_propose_label_and_retire(bench):
    img = np.full((768, 1024), 9000, np.uint16)
    for x in range(150, 1000, 200):                       # a row of five alike discs
        cv2.circle(img, (x, 380), 45, 40000, -1)
    iid = picture(bench, cv2.GaussianBlur(img, (0, 0), 1.5))
    got = bench.propose_regions(iid, grid=(10, 3))
    big = max(got["proposals"], key=lambda p: p["group_size"])
    assert big["group_size"] >= 4 and all(p["annotation"] for p in got["proposals"])
    relabelled = bench.label(big["annotation"], "pillar", "the repeating disc")
    assert relabelled["label"] == "pillar" and relabelled["parent"] == big["annotation"]
    box = bench.annotate(iid, "box", big["bbox"], "pillar", author="agent")
    ref = bench.save_reference(box["id"], "diameter", "pillar")
    assert bench.retire_reference(ref["id"], "misleads the search")["status"] == "retired"
    bench.ann.decide(box["id"], True, by="user")
    person_ref = bench.save_reference(box["id"], "diameter", "pillar")
    with pytest.raises(ValueError):
        bench.retire_reference(person_ref["id"], "agent may not")


def test_a_reference_is_labelled_outlined_placed_and_can_be_returned_to(bench):
    bench.measure(None, False, "pictures to teach from") if bench.run else None
    bench.open_sandbox("optics", 5, "Measure the diameter of the pillars.")
    bench.measure(None, False, "first look")
    survey = bench.store.one("SELECT id FROM images WHERE run=? AND role='survey' ORDER BY created LIMIT 1", bench.run)["id"]
    box = bench.annotate(survey, "box", bench.candidates(survey)[0]["box"], "", author="agent")
    with pytest.raises(ValueError):
        bench.save_reference(box["id"], "diameter", "pillar")              # no label: refused
    ref = bench.save_reference(box["id"], "diameter", "pillar", "taught by the agent", label="pillar array")
    assert ref["label"] == "pillar array" and ref["place"]["seed"] == 5 and ref["place"]["mag"]
    assert ref["outline"].get("annotation")                               # SAM (or classical) outline as a draft
    steps = {s["name"] for s in bench.store.steps(bench.run)}
    assert {"save_reference", "draw_mask"} <= steps
    back = bench.go_to_reference(ref["id"], 0.6, "return to the taught place")
    assert back["exact_place"] and back["match"]["status"] in ("found", "ambiguous", "not_found", "out_of_range")
    trace = bench.trace_reference(ref["id"])
    assert trace["taught_step"]["name"] == "save_reference" and trace["annotation_history"]


def test_training_never_starts_by_itself_during_a_scored_run(bench):
    assert bench.models.maybe_train("x", scored_open=True)["started"] is False
    assert bench.models.maybe_train("x")["started"] is False                # not enough accepted outlines yet


def test_accepting_an_outline_on_your_own_picture_never_breaks(bench):
    img = np.full((300, 400), 9000, np.uint16)
    cv2.circle(img, (200, 150), 50, 40000, -1)
    iid = bench.add_picture(img, "own.png")
    m = bench.segment(iid, [bench.annotate(iid, "box", [140, 90, 120, 120], "disc", author="user")["id"]], "disc", "user")
    out = bench.decide(m["id"], True, "fine", by="user")
    assert out["status"] == "accepted" and out["sam_training"]["started"] is False


def test_the_teaching_checklist_and_the_arrival_check(bench):
    bench.open_sandbox("optics", 5, "Measure the diameter of the pillars.")
    bench.set_spec()
    first = bench.teach_status()
    assert first["ready_for_scored_run"] is False and first["next"].startswith("1")
    bench.measure(None, False, "pictures to teach from")
    survey = bench.store.one("SELECT id FROM images WHERE run=? AND role='survey' ORDER BY created LIMIT 1", bench.run)["id"]
    box = bench.annotate(survey, "box", bench.candidates(survey)[0]["box"], "pillar array", author="agent")
    ref = bench.save_reference(box["id"], "diameter", "pillar", label="pillar array")
    assert bench.teach_status()["next"].startswith("4")                   # the SAM outline still waits for a decision
    bench.decide(ref["outline"]["annotation"], True, "follows the array", "agent")
    bench.open_sandbox("optics", 6, "Measure the diameter of the pillars.")
    bench.measure(None, False, "second seed with the taught reference")
    names = [s["name"] for s in bench.store.steps(bench.run)]
    assert "arrival_check" in names                                       # every run checks the found shape with SAM


def test_motion_map_matches_the_docs_without_rotation_and_is_measured_with_it():
    import numpy as np
    from semagent.pipeline import motion
    class S: motion = None
    # without rotation: the organisers' formula, stage = stage - offset * pixel
    assert np.allclose(motion.to_stage(S, 100, -50, 1e-6), (-1e-4, 5e-5), rtol=0, atol=1e-12)
    # a measured 90 deg map sends the same picture offset along the other stage axis
    S.motion = np.array([[0.0, -1.0], [1.0, 0.0]])
    dx, dy = motion.to_stage(S, 100, 0, 1e-6)
    assert abs(dx) < 1e-12 and abs(abs(dy) - 1e-4) < 1e-12


def test_motion_calibration_measures_the_docs_map_on_the_stand_in(tmp_path):
    from semagent.agent.workbench import Workbench
    from semagent.pipeline import motion
    from semagent.store.db import Store
    from semagent.twin.mock import MockClient
    b = Workbench(MockClient(), Store(tmp_path))
    b.open_sandbox("mems", 3, "width of electrodes")
    b.session.set(mag=100)
    got = motion.calibrate(b.session)
    assert got["ok"] and abs(got["map"][0][0] - 1) < 0.1 and abs(got["rotation_deg"]) < 3
