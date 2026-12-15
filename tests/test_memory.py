import json
import time

import pytest

from semagent.memory import context
from semagent.memory.episodes import Memory
from semagent.memory.recipes import RecipeBook, validate
from semagent.store.db import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path)


def run(store, spec, outcome, specimen="mems", value=None, failure=None, steps=()):
    r = store.start_run("sandbox", None, specimen, "measure the electrode width")
    store.update_run(r, spec=spec, outcome=outcome, value=value, time_used=40.0, failure=failure)
    for name, status, reason, actor in steps:
        store.add_step(r, actor, "tool", name, {}, {}, status, reason)
    return r


def test_recipes_refuse_unsafe_or_unknown_settings(store):
    book = RecipeBook(store)
    for bad in ({"setup": {"hv": 99999}}, {"setup": {"stage_wd": 0.001}}, {"setup": {"laser": 1}}, {"magic": {}},
                {"setup": {"detector": "xray"}}, {"search": {"finder": "guess"}}):
        with pytest.raises(ValueError):
            book.propose("width", "electrode", bad, "test")


def test_identical_recipes_are_stored_once(store):
    book = RecipeBook(store)
    a = book.propose("width", "electrode", {"setup": {"detector": "bse"}}, "test", "mems")
    b = book.propose("Width", "Electrode", {"setup": {"detector": "bse"}}, "test", "mems")
    assert a == b and len(store.rows("SELECT * FROM recipes")) == 1


def test_evidence_picks_the_recipe_and_retires_the_clearly_worse_one(store):
    book = RecipeBook(store)
    good = book.propose("width", "electrode", {"setup": {"detector": "bse"}}, "sandbox", "mems")
    bad = book.propose("width", "electrode", {"setup": {"detector": "etd"}}, "sandbox", "mems")
    for i in range(6):
        book.record(good, run(store, {}, "success"), True, 0.9, 40.0, "sandbox")
        book.record(bad, run(store, {}, "failure"), False, None, None, "sandbox")
    pick, why = book.choose("width", "electrode", "mems")
    assert pick == good and "success at least" in why
    assert store.one("SELECT status FROM recipes WHERE id=?", bad)["status"] == "retired"


def test_one_failure_does_not_retire_a_recipe(store):
    book = RecipeBook(store)
    a = book.propose("width", "electrode", {"setup": {"detector": "bse"}}, "x", "mems")
    b = book.propose("width", "electrode", {"setup": {"detector": "etd"}}, "x", "mems")
    book.record(a, run(store, {}, "success"), True, 0.9, 40.0, "sandbox")
    book.record(b, run(store, {}, "failure"), False, None, None, "sandbox")
    assert store.one("SELECT status FROM recipes WHERE id=?", b)["status"] == "active"


def test_a_recipe_from_another_specimen_is_used_when_nothing_closer_exists(store):
    book = RecipeBook(store)
    a = book.propose("width", "electrode", {}, "x", "mems")
    pick, why = book.choose("width", "electrode", "cpu")
    assert pick == a and "other specimens" in why
    assert book.choose("diameter", "pillar", "optics")[0] is None


def test_recall_prefers_same_task_and_same_failure(store):
    mem = Memory(store)
    spec = {"quantity": "width", "feature": "electrode"}
    a = run(store, spec, "failure", failure="out_of_focus", steps=[("focus_sweep", "error", "focus peak at the end of the sweep", "code")])
    b = run(store, {"quantity": "diameter", "feature": "pillar"}, "success", "optics", 4e-7)
    c = run(store, spec, "success", value=5e-6, steps=[("measure", "ok", "used the BSE detector for contrast", "agent")])
    for r in (a, b, c):
        mem.write_episode(r)
    got = mem.recall("width:electrode", "mems", "electrode width", failure="out_of_focus")
    assert [g["run"] for g in got][:2] == [a, c] and all(len(g["summary"]) <= 420 for g in got)
    assert got[0]["evidence"] and "focus" in got[0]["summary"]


def test_lessons_need_evidence_approval_and_are_switched_off_when_they_hurt(store):
    mem = Memory(store)
    r = run(store, {}, "failure", steps=[("acquire", "warn", "charging seen", "code")])
    sid = store.steps(r)[0]["id"]
    with pytest.raises(ValueError):
        mem.propose_lesson("width:electrode", "lower the voltage", [])
    with pytest.raises(ValueError):
        mem.propose_lesson("width:electrode", "lower the voltage", ["stp_madeup"])
    lid = mem.propose_lesson("width:electrode", "Lower the voltage to 2 kV on insulators", [sid])
    assert mem.lessons("width:electrode") == []                 # not until a person approves
    mem.decide_lesson(lid, True)
    assert mem.lessons("width:electrode")[0]["id"] == lid
    mem.lesson_result(lid, False)
    mem.lesson_result(lid, False)
    assert mem.lessons("width:electrode") == []


def test_context_stays_inside_its_budget_and_keeps_problems(store):
    r = run(store, {}, "failure")
    for i in range(300):
        store.add_step(r, "code", "tool", f"set", {"mag": i}, {"ok": True}, "error" if i == 150 else "ok", "x" * 50)
    steps = store.steps(r)
    text, ids = context.build({"brief": "measure"}, {"setup": {}}, steps, [], [], limit=3000)
    assert len(text) <= 3000 and "## Task" in text and "[ERROR]" in text and "Earlier steps, folded" in text
    assert steps[150]["id"] in ids and steps[-1]["id"] in text
