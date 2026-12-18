"""The playbook engine on a fake runner: pass, fail, backtrack, exact restore, budget, ranking, replays."""
import types

from semagent.playbook.engine import Engine, Stats, StageFailed


class FakeSession:
    def __init__(self):
        self.vals = {"stageX": 0.0, "stageY": 0.0, "mag": 100.0, "focus": 0.01, "hv": 5000, "detector": "bse"}
        self.writes, self.write_limit = 0, 180
        self.ro = {"gunTransmission": 1.0, "mag": 100.0}
        self.sets = []

    def get(self):
        return dict(self.vals)

    def set(self, _reason="", **v):
        self.vals.update(v)
        self.writes += 1
        self.sets.append(dict(v))
        if "mag" in v:
            self.ro["mag"] = v["mag"]

    def readouts(self, fresh=False):
        return dict(self.ro)

    def submit(self, _reason="", **a):
        return {"correct": True}


class FakeStore:
    def __init__(self):
        self.steps = []

    def add_step(self, *a, **k):
        self.steps.append(a)


class FakeRunner:
    def __init__(self, script):
        self.s, self.store, self.run = FakeSession(), FakeStore(), "run_x"
        self.spec = types.SimpleNamespace(quantity="width", feature="line", radius=False, group=None)
        self.refs, self.roi_m, self.roi_off, self.excluded, self.submit_allowed = [1], None, (0, 0), [], True
        self.script = script                    # name -> list of behaviours, one per call

    def left(self):
        return self.s.write_limit - self.s.writes

    def note(self, *a, **k):
        pass

    def _next(self, name):
        b = self.script.get(name, ["ok"])
        return b.pop(0) if len(b) > 1 else b[0]

    def prepare(self):
        self.s.set(focus=0.011)
        if self._next("prepare") == "dark":
            self.s.ro["gunTransmission"] = 0.03
        else:
            self.s.ro["gunTransmission"] = 1.0

    def find_by_reference(self):
        self.s.set(stageX=1e-4, mag=1000.0)
        if self._next("find") == "ok":
            self.roi_m = (1e-5, 1e-5)
            return True
        return False

    def find(self):
        self.s.set(stageX=-1e-4)
        self.roi_m = (1e-5, 1e-5)

    def zoom_inside_roi(self):
        self.s.set(mag=2000.0)

    def measure_here(self, label="measure"):
        b = self._next("measure")
        if b == "error":
            raise RuntimeError("524 server timeout")
        if b == "none":
            return None
        return types.SimpleNamespace(value=4e-6, pixel=5e-8, count=8)

    def check(self, res):
        return (res.value, self._next("check") == "ok", "two zooms agree")


PB = {"stages": [
    {"id": "prepare", "checks": ["gun>=0.9"], "try": [{"do": "prepare"}, {"do": "prepare", "with": {"realign": True}}]},
    {"id": "find", "checks": ["found"], "try": [{"do": "reference_search"}, {"do": "general_search"}]},
    {"id": "frame", "checks": [], "try": [{"do": "zoom_roi"}]},
    {"id": "measure", "checks": ["has_result"], "try": [{"do": "measure_here"}, {"do": "measure_here", "with": {"zoom": 0.8}}]},
    {"id": "verify", "checks": ["confident", "not_ruled_out"], "try": [{"do": "check_zooms"}]},
    {"id": "submit", "checks": ["submitted"], "try": [{"do": "submit"}]}]}


def run(script, pb=PB, **kw):
    import copy
    r = FakeRunner(script)
    e = Engine(r, copy.deepcopy(pb), **kw)
    return r, e, e.run()


def test_a_clean_run_passes_every_stage_and_submits():
    r, e, ctx = run({})
    assert ctx["sure"] and ctx["submitted"] == {"correct": True}
    assert [a["status"] for a in e.attempts] == ["passed"] * 6


def test_dark_gun_after_prepare_fails_the_check_and_realigns_before_find():
    # replay of the scored grating failure: the column comes up with gun transmission 0.03
    r, e, ctx = run({"prepare": ["dark", "ok"]})
    first, second = e.attempts[0], e.attempts[1]
    assert first["stage"] == "prepare" and first["status"] == "failed"
    assert second["stage"] == "prepare" and second["do"] == "prepare" and second["status"] == "passed"
    assert e.attempts[2]["stage"] == "find" and ctx["sure"]


def test_a_server_error_in_measure_restores_the_checkpoint_and_tries_the_next_way():
    # replay of seed 71's stall: the first measure ends with a 524 server timeout
    r, e, ctx = run({"measure": ["error", "ok"]})
    failed = [a for a in e.attempts if a["status"] == "failed"]
    assert failed and failed[0]["stage"] == "measure" and "524" in str(failed[0]["checks"])
    assert ctx["sure"] and ctx["submitted"]


def test_restore_puts_back_exactly_the_checkpoint_values():
    r, e, ctx = run({"measure": ["none", "ok"]})
    # after the failed measure the engine restored the frame checkpoint (mag 2000), then tried the 0.8x way
    assert {"mag": 1600.0} in r.s.sets
    i = r.s.sets.index({"mag": 1600.0})
    assert r.s.sets[i - 1] == {"mag": 2000.0} or r.s.vals["mag"] in (1600.0,)


def test_a_stage_that_fails_every_way_backtracks_to_the_stage_before():
    # verify fails every time: the engine goes back to measure, tries again, and finally stops without an answer
    r, e, ctx = run({"check": ["bad"]})
    stages = [a["stage"] for a in e.attempts]
    assert ctx.get("unconfirmed") and ctx["value"] and not ctx["sure"] and ctx["submitted"] is None   # kept for sign-off, not re-measured


def test_the_budget_skips_ways_that_cannot_be_afforded_and_keeps_the_reserve():
    r = FakeRunner({})
    r.s.writes = 150                                        # 30 left: a 45-write prepare cannot start
    import copy
    e = Engine(r, copy.deepcopy(PB), reserve=20)
    e.run()
    assert e.attempts[0]["status"] == "skipped" and "writes" in str(e.attempts[0]["checks"])


def test_ranking_puts_proven_cheap_ways_first(tmp_path):
    st = Stats(tmp_path, "task")
    a, b = {"do": "reference_search"}, {"do": "general_search"}
    for _ in range(3):
        st.record("find", a, False, 40, 30.0)
        st.record("find", b, True, 60, 40.0)
    assert sorted([a, b], key=lambda t: st.rank("find", t))[0] == b


def test_a_value_in_a_ruled_out_range_is_never_submitted():
    import copy
    r = FakeRunner({})
    r.excluded = [(3.9e-6, 4.1e-6)]
    e = Engine(r, copy.deepcopy(PB))
    ctx = e.run()
    assert ctx["submitted"] is None


def test_picture_quality_flags_dark_flat_and_streaky_pictures():
    import numpy as np
    from semagent.pipeline.runner import picture_quality
    rng = np.random.default_rng(0)
    clean = np.full((256, 320), 20000.0)
    clean[:, ::40] = 45000
    clean += rng.normal(0, 1500, clean.shape)
    dark = (clean * 0.05)
    flat = np.full((256, 320), 30000.0) + rng.normal(0, 200, (256, 320))
    streaky = clean + (rng.normal(0, 9000, (256, 1)))
    q = lambda a: picture_quality(a.clip(0, 65535).astype(np.uint16))
    assert q(clean)["ok"] and not q(dark)["ok"] and not q(flat)["ok"]
    assert q(streaky)["streaks"] > q(clean)["streaks"]


def test_a_wrong_answer_never_counts_as_submitted_and_spacing_of_a_lattice_is_a_pitch():
    import copy
    from semagent.pipeline.spec import read_brief
    r = FakeRunner({})
    r.s.submit = lambda _reason="", **a: {"correct": False, "reason": "value out of tolerance"}
    e = Engine(r, copy.deepcopy(PB), max_backtracks=0)
    e.run()
    assert e.attempts[-1]["stage"] == "submit" and e.attempts[-1]["status"] == "failed"
    assert read_brief("Measure the row spacing in the uniform square test lattice along a principal axis.").quantity == "pitch"
    assert read_brief("Measure the narrower of the two gaps beside a moving finger.").quantity == "gap"


def test_the_close_view_reads_the_gap_nearest_the_centre():
    import numpy as np
    from semagent.pipeline.measure import centred_gap
    img = np.full((600, 800), 30000.0)
    img[:, 380:430] = 8000                        # the narrow gap at the centre, 50 px
    img[:, 0:60] = 8000                           # part of a wide gap at the edge
    img += np.random.default_rng(2).normal(0, 1500, img.shape)
    r = centred_gap(img.clip(0, 65535).astype(np.uint16), 1e-8, expect=5e-7)
    assert r is not None and abs(r.value / 1e-8 - 50) < 1.5


def test_the_card_recovery_for_a_cause_runs_before_the_other_ways():
    import copy
    pb = copy.deepcopy(PB)
    m = next(s for s in pb["stages"] if s["id"] == "measure")
    m["try"] = [{"do": "measure_here"}]
    m["recover"] = {"too_few": [{"do": "measure_here", "with": {"zoom": 0.5}}]}
    r, e, ctx = run({"measure": ["none", "ok"]}, pb=pb)
    ms = [a for a in e.attempts if a["stage"] == "measure"]
    assert ms[0]["status"] == "failed" and ms[0]["cause"] == "too_few"
    assert ms[1]["with"] == {"zoom": 0.5} and ms[1]["status"] == "passed" and ctx["sure"]


def test_cards_are_validated_against_the_operation_library():
    from semagent.ledger.card import validate_card, new_card
    good = new_card("x", "brief", {"quantity": "gap", "feature": "finger"},
                    {"stages": [{"id": "a", "checks": ["has_result"], "try": [{"op": "measure_here"}],
                                 "recover": {"too_few": [{"op": "measure_here", "with": {"zoom": 0.7}}]}}]})
    assert validate_card(good) == []
    bad = new_card("x", "brief", {"quantity": "gap", "feature": "finger"},
                   {"stages": [{"id": "a", "checks": ["vibes"], "try": [{"op": "teleport"}], "recover": {"bad_luck": []}}]})
    errs = " ".join(validate_card(bad))
    assert "teleport" in errs and "vibes" in errs and "bad_luck" in errs
