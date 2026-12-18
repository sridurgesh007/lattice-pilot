"""Everything the agent and the console can do, in one place, each call recorded.

The console's buttons and Claude's tools both call these methods, so a person and the agent can never do
something different behind each other's back.
"""
from __future__ import annotations

import base64
import copy
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from ..store.ids import new_id

from ..annotate import roi as roiplan
from ..annotate.geometry import ShapeError, encode
from ..annotate.store import Annotations
from ..memory.episodes import Memory
from ..memory.recipes import DEFAULT, RecipeBook, validate
from ..pipeline.imaging import focus_sweep
from ..pipeline.runner import Runner, regions
from ..sam.client import Segmenter
from ..pipeline.spec import Spec, read_brief
from ..store.db import Store
from ..twin.tracked import TrackedSession


def _merge(base: dict, changes: dict) -> dict:
    out = copy.deepcopy(base)
    for part, values in (changes or {}).items():
        if isinstance(values, dict) and isinstance(out.get(part), dict):
            out[part].update(values)
        else:
            out[part] = values
    return out


MIN_REF_PX = 64          # a taught reference smaller than this cannot be recognised again


class Workbench:
    def __init__(self, client, store: Store, on_event=None, segmenter: Segmenter | None = None):
        self.client, self.store = client, store
        self.book, self.memory = RecipeBook(store), Memory(store)
        self.ann = Annotations(store)
        from ..memory.references import References
        self.refs = References(store)
        from ..ledger import Ledger
        self.ledger = Ledger(store)
        self.pending: dict | None = None      # a scored run the agent asked for, waiting for a person
        self.stop = threading.Event()           # set by the Stop button; checked before every instrument call
        self.seg = segmenter or Segmenter()
        self.tell = on_event or (lambda kind, data: None)
        self.session = None          # the open instrument session (TrackedSession)
        self.run: str | None = None
        self.spec: Spec | None = None
        self.challenge: dict | None = None
        self.conversation: str | None = None
        self._lock = threading.RLock()        # measuring may go to a region first, under the same lock
        from ..sam.models import ModelRegistry
        self.models = ModelRegistry(store, self.seg, self.tell)

    # ---- reading ----
    def challenges(self) -> list[dict]:
        return [{k: c[k] for k in ("id", "title", "brief", "specimen", "status", "answer", "score")} for c in self.client.challenges()]

    def read_challenge(self, challenge_id: str) -> dict:
        d = self.client.challenge(challenge_id)
        keep = ("id", "title", "brief", "specimen", "budget", "answer_format", "scoring", "locked", "timing", "start", "status")
        return {k: d[k] for k in keep if k in d}

    # ---- starting ----
    def open_sandbox(self, specimen: str, seed: int, brief: str, practice_for: str | None = None) -> dict:
        """Each operator may have one sandbox, so the previous one is closed first. practice_for: a challenge ID whose
        tolerance and write budget the sandbox should be held to (so practice is as strict as the scored run)."""
        self.practice = None
        if practice_for:
            c = self.read_challenge(practice_for)
            self.practice = {"id": practice_for, "tolerance": (c.get("answer_format") or {}).get("tolerance"),
                             "budget": c.get("budget")}
        if self.session is not None and self.session.challenge is None:
            try:
                self.session.close()
            except Exception:
                pass                                  # already closed or timed out
        try:
            s = self.client.session(specimen, seed)
        except Exception as e:
            if getattr(e, "code", "") != "session_limit" or not hasattr(self.client, "sessions"):
                raise
            for old in self.client.sessions():        # a sandbox left over from an earlier program run
                if not old.challenge:
                    old.close()
            s = self.client.session(specimen, seed)
        self.seed = seed
        return self._attach(s, "sandbox", None, specimen, brief)

    def request_challenge(self, challenge_id: str, plan: str) -> dict:
        """The agent may only ask. Each challenge has one attempt per operator, so a person must approve the start."""
        c = self.read_challenge(challenge_id)
        self.pending = {"id": new_id("apv"), "challenge": challenge_id, "title": c.get("title"), "plan": plan,
                        "created": time.time()}
        self.tell("approval", self.pending)
        return {"status": "waiting for a person to approve in the console", "approval": self.pending["id"],
                "note": "Stop here and tell the person. The run starts only when they click Approve."}

    def decide_challenge(self, approval_id: str, approve: bool) -> dict:
        p = self.pending
        if not p or p["id"] != approval_id:
            raise ValueError("no such request waiting")
        self.pending = None
        self.tell("approval", None)
        if not approve:
            return {"status": "declined"}
        return self.open_challenge(p["challenge"])

    def open_challenge(self, challenge_id: str) -> dict:
        self.seed = None
        self.challenge = self.read_challenge(challenge_id)
        s = self.client.start(challenge_id)
        return self._attach(s, "scored", challenge_id, self.challenge.get("specimen"), self.challenge["brief"])

    def _attach(self, s, kind: str, cid: str | None, specimen: str | None, brief: str) -> dict:
        prev = self.run
        if prev and not self.store.one("SELECT id FROM episodes WHERE run=?", prev):
            try:                               # a run left without finish still teaches the next one
                self.memory.write_episode(prev)
            except Exception:
                pass
        self.run = self.store.start_run(kind, cid, specimen, brief, self.conversation)
        self._shown_lessons = set()
        self.spec = None                       # a new run never inherits the last run's reading of its request
        self.session = TrackedSession(s, self.store, self.run, stop=self.stop)
        self.tell("run", {"run": self.run, "kind": kind})
        out = {"run": self.run, "kind": kind, "specimen": specimen, "brief": brief}
        try:
            out["memory"] = self.run_brief()
        except Exception:
            pass
        return out

    def run_brief(self) -> dict:
        """What this run should know before acting: earlier runs of the same task (failures first), lessons, how
        the specimen must be imaged, and answers already ruled out. Short on purpose."""
        r = self.store.one("SELECT * FROM runs WHERE id=?", self._need_run())
        key = f"{self.spec.quantity}:{self.spec.feature}" if self.spec else None
        cid = r["challenge"] or (self.practice or {}).get("id")
        lessons = self.memory.lessons_for(key or "*", r["specimen"])
        self._shown_lessons = {x["id"] for x in lessons} | getattr(self, "_shown_lessons", set())
        out = {"past_runs": self.memory.past_runs(cid, r["specimen"], key),
               "lessons": lessons,
               "imaging": self.imaging(r["specimen"]) if r["specimen"] else {},
               "ruled_out_answers": self.excluded_ranges(cid),
               "workflow": self.plans().get(cid or "")}
        return {k: v for k, v in out.items() if v}

    def health(self) -> dict:
        """A one-glance check of the instrument and the budget, attached to every instrument result."""
        if self.session is None:
            return {}
        ro = self.session.readouts()
        flags = []
        g = ro.get("gunTransmission")
        if g is not None and g < 0.5:
            flags.append(f"gun transmission {g:.2f}: pictures are mostly noise; run correct align_gun first")
        pic = None
        try:
            iid = getattr(self.session, "last_image", None)
            row = self.store.one("SELECT path FROM images WHERE id=?", iid) if iid else None
            if row:
                from ..pipeline.runner import picture_quality
                pic = picture_quality(cv2.imread(row["path"], -1))
                if not pic["ok"] or pic["streaks"] > 0.11:
                    hint = (" (at low voltage use etd or inlens, BSE needs >= 5 kV)" if (ro.get("hv") or 5000) < 4000
                            and ro.get("detector") == "bse" else "")
                    flags.append(f"last picture {pic['why']}{hint}")
        except Exception:
            pass
        r = self.store.one("SELECT kind, started FROM runs WHERE id=?", self.run) if self.run else None
        budget = ((self.challenge if r and r["kind"] == "scored" else self.practice) or {}).get("budget") or {}
        limit = budget.get("actions") or 180
        w = getattr(self.session, "writes", 0)
        if w >= 0.7 * limit:
            flags.append(f"{w} of {limit} writes used: keep the rest for measuring and the check")
        elapsed = time.time() - r["started"] if r and r["started"] else None
        if elapsed and budget.get("time") and elapsed > 0.7 * budget["time"]:
            flags.append(f"{elapsed:.0f} s of {budget['time']:.0f} s used: finish, no new searches")
        return {"ok": not flags, "flags": flags, "gun": g, "picture": pic, "mag": round(ro.get("mag") or 0), "hv": ro.get("hv"),
                "detector": ro.get("detector"), "writes": f"{w}/{limit}",
                "elapsed_s": round(elapsed) if elapsed else None}

    # ---- planning ----
    def set_spec(self, spec: dict | None = None, reason: str = "") -> dict:
        """Claude's reading of the request, or the rules-based reading when none is given."""
        brief = self.store.one("SELECT brief FROM runs WHERE id=?", self._need_run())["brief"]
        if not spec:
            got = read_brief(brief)
        else:
            try:                               # the brief fills what the agent left out, if it can be read at all
                base = read_brief(brief).to_dict()
            except ValueError:
                base = {}
            if "quantity" not in {**base, **spec} or "feature" not in {**base, **spec}:
                raise ValueError("give quantity and feature: the brief does not say them")
            got = Spec(**{**base, **spec, "source": "agent"})
        self.spec = got
        self.store.update_run(self.run, spec=got.to_dict())
        self.store.add_step(self.run, "agent" if spec else "code", "plan", "spec", spec, got.to_dict(), "ok", reason or "read the request")
        out = got.to_dict()
        try:
            out["memory"] = self.run_brief()          # now that the task is known, the matching memory
        except Exception:
            pass
        return out

    def recall(self) -> dict:
        r = self.store.one("SELECT * FROM runs WHERE id=?", self._need_run())
        if self.spec is None:                  # works before or after set_spec
            self.set_spec()
        key = f"{self.spec.quantity}:{self.spec.feature}"
        rid, why = self.book.choose(self.spec.quantity, self.spec.feature, r["specimen"])
        refs = [self.refs.summary(x) for x in self.refs.recall(key, r["specimen"], r["kind"] == "scored")]
        return {"recipe": rid, "recipe_why": why, "recipe_body": self.book.body(rid) if rid else DEFAULT, "references": refs,
                "episodes": self.memory.recall(key, r["specimen"], r["brief"]), "lessons": self.memory.lessons(key)}

    # ---- doing ----
    def measure(self, changes: dict | None = None, submit: bool = False, reason: str = "", auto_finish: bool = False,
                roi: str | None = None, actor: str = "code", use_references: bool = True, lean: bool = False,
                playbook: dict | str | None = None) -> dict:
        """Run the pipeline with the best recipe plus `changes`. Submits only on a scored run when asked and sure.
        With roi (an annotation ID), go to that region first and measure only inside it."""
        with self._lock:
            run = self._need_run()
            if self.spec is None:
                self.set_spec()
            r = self.store.one("SELECT * FROM runs WHERE id=?", run)
            base_id, _ = self.book.choose(self.spec.quantity, self.spec.feature, r["specimen"])
            prof = self.imaging(r["specimen"])
            learned = {"setup": {k: prof[k] for k in ("detector", "hv") if prof.get(k)}}
            if prof.get("fast_frames"):
                learned["measure"] = {"frames": prof["fast_frames"], "dwell": 1e-6}
            body = validate(_merge(_merge(self.book.body(base_id) if base_id else DEFAULT, learned), changes or {}))
            if prof.get("min_measure_mag"):
                body["measure"]["min_mag"] = prof["min_measure_mag"]
            body.pop("specimen", None)
            rec = self.book.propose(self.spec.quantity, self.spec.feature, body, "agent" if changes else "default", r["specimen"], base_id)
            self.store.update_run(run, recipe=rec)
            self.store.add_step(run, "agent" if changes else "code", "plan", "recipe", changes, {"recipe": rec}, "ok",
                                reason or "use the best recipe for this task")
            tol = (self.challenge or {}).get("answer_format", {}).get("tolerance") or \
                (getattr(self, "practice", None) or {}).get("tolerance")
            self._set_write_limit()
            t0 = time.time()
            roi_m, arrival = None, None
            if roi:
                arrival = self.go_to_roi(roi, 0.6, "measure inside the chosen region", actor)
                roi_m = tuple(arrival["size_m"])
                off = arrival["offset_m"]
            key = f"{self.spec.quantity}:{self.spec.feature}"
            refs = [] if (roi or not use_references) else \
                [(x, self.refs.image(x)) for x in self.refs.recall(key, r["specimen"], r["kind"] == "scored", k=8)]
            if refs:
                self.store.add_step(run, "code", "plan", "references", None, {"refs": [x["id"] for x, _ in refs]}, "ok",
                                    f"search first for {len(refs)} taught reference(s) of the {self.spec.feature}")

            def mark(image_id, box, label, note):
                return self.ann.add(image_id, "box", box, "code", label, note, source={"by": "reference search"})["id"]
            def outline(image_id, x, y, label):
                """One SAM click on a part; the outline is kept as a draft on the picture (collected for training)."""
                row = self.store.one("SELECT * FROM images WHERE id=?", image_id)
                img = cv2.imread(row["path"], cv2.IMREAD_UNCHANGED)
                try:
                    got = self.seg.segment(img, row["path"], row["sha"], None, [[float(x), float(y), 1]], "sam")
                except ValueError:
                    return None
                if got["model"].startswith("sam") and got["mask"].sum() >= 4:
                    self.ann.add(image_id, "mask", encode(got["mask"]), "sam", label,
                                 f"{got['model']} outline of one part, score {got['score']}",
                                 source={"model": got["model"], "score": got["score"], "by": "part labelling"}, actor="code")
                return got["mask"].astype(bool), got["score"]
            def outline_box(image_id, box, label):
                """SAM outline of a whole found structure from its box; kept as a draft (training data) on the picture."""
                row = self.store.one("SELECT * FROM images WHERE id=?", image_id)
                img = cv2.imread(row["path"], cv2.IMREAD_UNCHANGED)
                try:
                    got = self.seg.segment(img, row["path"], row["sha"], list(box), None, "sam")
                except ValueError:
                    return None
                aid = None
                if got["mask"].sum() >= 4:
                    aid = self.ann.add(image_id, "mask", encode(got["mask"]), "sam" if got["model"].startswith("sam") else "code",
                                       label, f"{got['model']} outline at arrival, score {got['score']}",
                                       source={"model": got["model"], "score": got["score"], "by": "arrival check"}, actor="code")["id"]
                return got["mask"].astype(bool), got["score"], aid
            masks = {x["id"]: self.refs.outline_mask(x) for x, _ in refs}
            runner = Runner(self.session, self.store, run, self.spec, body, tol, submit and r["kind"] == "scored",
                            refs=refs, mark=mark, outline=None if lean else outline, outline_box=None if lean else outline_box,
                            ref_masks={k: v for k, v in masks.items() if v is not None})
            runner.excluded = self.excluded_ranges(r.get("challenge"))
            if playbook:
                out = self._run_playbook(runner, playbook, r, roi_m, off if roi else (0.0, 0.0))
            else:
                out = runner.go(roi_m, off if roi else (0.0, 0.0))
            self.learn_rejection(r.get("challenge"), out, tol)
            if runner.used_ref:
                self.refs.record(runner.used_ref, out.confident)
                if out.confident and getattr(runner, "measure_mag", None):
                    self.refs.remember_mag(runner.used_ref, runner.measure_mag)
                found = self.store.one("SELECT id FROM steps WHERE run=? AND name='found' ORDER BY seq DESC LIMIT 1", run)
                self.refs.use(runner.used_ref, run, found["id"] if found else None, out.confident)
            try:                                # after a submission the server may close the run: never lose the verdict
                used = self.session.state().get("run", {}).get("time_used")
            except Exception:
                used = None
            result = {"value": out.value, "confident": out.confident, "submitted": out.submitted, "reason": out.reason,
                      "wall_s": round(time.time() - t0, 1), "time_used": used, "recipe": rec}
            if runner.used_ref:
                result["reference"] = runner.used_ref
            if roi and out.confident and not runner.used_ref:
                try:
                    a = self.ann.get(roi)
                    if a["kind"] in ("box", "polygon", "mask") and (a.get("label") or "").strip():
                        ref = self.save_reference(roi, self.spec.quantity, self.spec.feature,
                                                  "learned from a confident measurement in this box", "agent")
                        if getattr(runner, "measure_mag", None):
                            self.refs.remember_mag(ref["id"], runner.measure_mag)
                        result["learned_reference"] = ref["id"]
                except ValueError as e:
                    result["learned_reference"] = f"not saved: {e}"
            if (refs and not runner.used_ref and out.value is None) or out.reason == "agent_first":
                # Path 2, handed over ready: SAM proposals on the first survey picture, where the structure usually is.
                first = self.store.one("SELECT id FROM images WHERE run=? AND role='survey' ORDER BY created LIMIT 1", run)
                if first:
                    if out.reason == "agent_first":
                        first = self.store.one("SELECT id FROM images WHERE run=? AND role='survey' ORDER BY created DESC LIMIT 1", run)
                    try:
                        props = self.propose_regions(first["id"], max_regions=10)
                        result["next"] = {"why": "the taught reference was not found",
                                          "do": "look at this picture with show_annotations, box ONLY the measured structure "
                                                "(e.g. the comb fingers) with annotate, then measure with roi_annotation set to "
                                                "that box. Skip other recovery steps: writes are limited.",
                                          "image": first["id"], "proposals": props["proposals"][:8],
                                          "your_references": [{"id": x["id"], "label": x["label"], "role": (json.loads(x["place"]).get("role") if x.get("place") else None) or "search",
                                                               "image": x["image"], "mag": x["mag"]} for x, _ in refs][:6]}
                    except Exception as e:
                        result["next"] = {"why": "the taught reference was not found", "error": f"{type(e).__name__}: {e}"}
            if arrival:
                result["roi"] = {k: arrival[k] for k in ("arrival", "why", "image", "carried")}
            self.tell("measured", result)
        if auto_finish:
            # Scored: the server's verdict. Sandbox: no answer exists, so "the check agreed" is the best evidence.
            if out.submitted is not None:
                self.finish("success" if out.submitted.get("correct") else "failure", out.value,
                            None if out.submitted.get("correct") else "out_of_tolerance")
            elif r["kind"] != "scored":
                self.finish("success" if out.confident else "failure", out.value, None)
        return result

    WRITE_BUDGET_SANDBOX = 180     # sandboxes have no budget: practise under the scored runs' limit
    WRITE_RESERVE = 6              # kept back for the answer and a last correction

    def _set_write_limit(self) -> dict:
        """The run's write budget (from the challenge, or the scored default in a sandbox), synced with the server's own
        count when it reports one. Writes beyond the limit are refused before they are sent."""
        budget = ((self.challenge or (getattr(self, "practice", None) or {})).get("budget") or {}).get("actions") \
            or self.WRITE_BUDGET_SANDBOX
        try:
            used = (self.session.state().get("run") or {}).get("actions_used")
        except Exception:
            used = None
        if used is not None:
            self.session.writes = max(self.session.writes, int(used))
        self.session.write_limit = int(budget) - self.WRITE_RESERVE
        return {"budget": budget, "used": self.session.writes, "limit": self.session.write_limit}

    def server_verdict(self, run: str) -> dict | None:
        """The server's answer to this run's submission, if one was sent."""
        row = self.store.one("SELECT output FROM steps WHERE run=? AND kind='instrument' AND name='submit' "
                             "ORDER BY seq DESC LIMIT 1", run)
        if not row or not row["output"]:
            return None
        try:
            out = json.loads(row["output"])
        except Exception:
            return None
        return out if isinstance(out, dict) and "correct" in out else None

    def finish(self, outcome: str, value: float | None = None, failure: str | None = None) -> dict:
        """Close the run's record: outcome, recipe statistics, and an episode for later recall."""
        run = self._need_run()
        r = self.store.one("SELECT * FROM runs WHERE id=?", run)
        verdict = self.server_verdict(run)
        if verdict is not None:                   # the server's judgement decides the outcome, never a guess
            outcome = "success" if verdict.get("correct") else "failure"
            failure = None if verdict.get("correct") else (failure or "out_of_tolerance")
        try:
            st = (self.session.state() if self.session else {}).get("run", {})
        except Exception:                  # a run the server already closed (e.g. after its submission)
            st = {}
        self.store.update_run(run, outcome=outcome, status="done", value=value, failure=failure,
                              time_used=st.get("time_used"), ended=time.time())
        if r["recipe"]:
            self.book.record(r["recipe"], run, outcome == "success", None, st.get("time_used"), r["kind"])
        eid = self.memory.write_episode(run)
        if outcome == "success":                       # a run that worked credits the lessons it was shown
            for lid in getattr(self, "_shown_lessons", set()):
                try:
                    self.memory.lesson_result(lid, True)
                except Exception:
                    pass
        self.tell("finished", {"run": run, "outcome": outcome})
        out = {"episode": eid}
        if r["kind"] == "sandbox":
            problems = [{"step": s["id"], "seq": s["seq"], "name": s["name"], "why": (s["reason"] or "")[:140]}
                        for s in self.store.steps(run) if s["status"] != "ok"][-8:]
            out["reflect"] = {
                "outcome": outcome, "problems": problems,
                "ask": ("Before anything else: what caused the problems above, and what rule would have avoided them on "
                        "any specimen like this one? Write it down: propose_lesson (cite these step IDs) for a rule, "
                        "set_imaging for how this specimen must be imaged, and say which recipe changes (changes_json) "
                        "you would keep. A rule that worked here: also propose it, citing the steps that show it. "
                        "Then rate each lesson you were shown (rate_lesson: helped, hurt or not_relevant): a failed "
                        "run does not count against a lesson unless you say it hurt."),
                "lessons_shown": sorted(getattr(self, "_shown_lessons", set()))}
        return out

    # ---- regions of interest ----
    def add_picture(self, img: np.ndarray, name: str) -> str:
        """A person's own picture, outside any microscope run: it can be annotated and outlined, not navigated to."""
        if img is None or img.ndim not in (2, 3) or min(img.shape[:2]) < 16:
            raise ShapeError("that file is not a picture this console can read")
        if img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if img.ndim == 3 and img.shape[2] == 3 and np.array_equal(img[..., 0], img[..., 1]) and np.array_equal(img[..., 1], img[..., 2]):
            img = img[..., 0]                         # grey saved as colour: keep one channel
        return self.store.save_image(None, np.ascontiguousarray(img), None, {"source": "upload", "name": name[:120]}, "upload")

    def annotate(self, image_id: str | None, kind: str, geometry, label: str = "", note: str = "", author: str = "agent") -> dict:
        _, row = self._image(image_id)
        return self.ann.summary(self.ann.add(row["id"], kind, geometry, author, label, note))

    def revise(self, annotation_id: str, geometry, note: str = "", author: str = "agent") -> dict:
        old = self.ann.get(annotation_id)
        return self.ann.summary(self.ann.add(old["image"], old["kind"], geometry, author, old["label"], note, parent=annotation_id))

    def _sam_view(self, img, row):
        """A lightly denoised 8-bit copy for SAM only (SEM speckle makes ragged outlines). Measurements never use it."""
        out = Path(self.store.folder) / "images" / f"sam_{row['sha'][:24]}.png"
        if not out.exists():
            a = img.astype(np.float32)
            if a.ndim == 3:
                a = a.mean(2)
            lo, hi = np.percentile(a, (1, 99))
            v = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
            v = cv2.GaussianBlur(v, (0, 0), 1.2)
            cv2.imwrite(str(out), (v * 65535).astype(np.uint16))
        return str(out), "sam_" + row["sha"]

    @staticmethod
    def _clean_mask(mask, box=None):
        """Keep the main piece of a SAM mask (inside the box if given) and fill its holes."""
        m = mask.astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        if n > 2:
            keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            m = (lab == keep).astype(np.uint8)
        filled = m.copy()
        h, w = m.shape
        flood = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(filled, flood, (0, 0), 1)
        holes = (filled == 0)
        m[holes] = 1
        return m.astype(bool)

    def annotations(self, image_id: str | None = None, include_rejected: bool = False) -> list[dict]:
        _, row = self._image(image_id)
        return [self.ann.summary(a) for a in self.ann.on(row["id"], include_rejected)]

    def segment(self, image_id: str | None, prompt_ids: list[str], label: str = "", author: str = "agent",
                prefer: str = "sam") -> dict:
        """A mask from box, polygon and point prompts on one picture. SAM when installed, else the classical method."""
        img, row = self._image(image_id)
        box, pts = None, []
        for pid in prompt_ids:
            p = self.ann.get(pid)
            if p["image"] != row["id"]:
                raise ShapeError(f"{pid} is on another picture")
            if p["kind"] == "points":
                pts += p["geometry"]
            elif p["kind"] in ("box", "polygon", "mask"):
                box = p["bbox"]
        if box is None and not pts:
            raise ShapeError("give a box, a polygon or include/exclude points as prompts")
        path, key = self._sam_view(img, row)
        got = self.seg.segment(img, path, key, box, pts or None, prefer)
        mask = self._clean_mask(got["mask"], box)
        if mask.sum() < 4:
            raise ShapeError("the mask came out empty; draw a tighter box or add an include point")
        a = self.ann.add(row["id"], "mask", encode(mask), "sam" if got["model"].startswith("sam") else "code", label,
                         f"{got['model']} from {len(prompt_ids)} prompt(s); {got['note']}",
                         source={"model": got["model"], "score": got["score"], "prompts": prompt_ids, "asked_by": author},
                         actor="user" if author == "user" else "agent" if author == "agent" else "code")
        return {**self.ann.summary(a, outline_points=40), "ms": got["ms"], "note": got["note"]}

    def go_to_roi(self, annotation_id: str, fill: float = 0.6, reason: str = "", actor: str = "agent") -> dict:
        """Centre the region, zoom so it fills `fill` of the view, focus, take a picture and check the arrival."""
        with self._lock:
            run = self._need_run()
            a = self.ann.get(annotation_id)
            if a["kind"] == "points":
                raise ShapeError("points mark spots, not a region: segment them first, or draw a box")
            src, row = self._image(a["image"])
            if row["run"] != run:
                raise ShapeError("that picture is from another run: its stage positions belong to a different session")
            st = json.loads(row["settings"] or "{}")
            if not st.get("stage") or not row["pixel"]:
                raise ValueError("this picture has no stage position or pixel size")
            H, W = src.shape[:2]
            fill = float(min(max(fill, 0.2), 0.9))
            plan = roiplan.plan_view(a["bbox"], W, H, row["pixel"], st["stage"], fill, self.session)
            self.store.add_step(run, actor if actor in ("agent", "user") else "code", "plan", "go_to_roi",
                                {"annotation": annotation_id, "fill": fill}, plan, "ok",
                                reason or "centre and zoom on the region of interest", image=row["id"])
            s, f = self.session, DEFAULT["focus"]
            s.set(stageX=plan["stageX"], stageY=plan["stageY"], _reason="centre the region of interest")
            mag, focus = float(st.get("mag") or s.readouts()["mag"]), float(st.get("focus") or s.readouts()["focus"])
            while abs(mag - plan["mag"]) > 0.01 * plan["mag"]:
                mag = min(plan["mag"], mag * 8) if plan["mag"] > mag else plan["mag"]
                s.set(mag=mag, _reason="zoom towards the region")
                focus = focus_sweep(s, focus, max(f["fine_step"] * 300 / mag * 10, 2e-7), f["n"], f["rsize"])
            new, ro = s.acquire("roi", _reason="picture of the region of interest")
            found = roiplan.locate(src, a["bbox"], row["pixel"], new, ro["pixel"])
            corrected = False
            off = found.get("offset_px")
            if found["status"] == "confirmed" and off and np.hypot(*off) > 0.03 * new.shape[1]:
                from ..pipeline.motion import to_stage
                ddx, ddy = to_stage(s, off[0], off[1], ro["pixel"])
                s.set(stageX=ro["stage"]["x"] + ddx, stageY=ro["stage"]["y"] + ddy,
                      _reason=f"correct the remaining offset of {np.hypot(*off):.0f} px")
                new, ro = s.acquire("roi", _reason="picture after the correction")
                found = roiplan.locate(src, a["bbox"], row["pixel"], new, ro["pixel"])
                off, corrected = found.get("offset_px"), True
            img_id = self.session.last_image
            self.store.add_step(run, "code", "check", "arrival", None, found, "ok" if found["status"] == "confirmed" else "warn",
                                found["why"], image=img_id)
            cw, ch = plan["size_m"][0] / ro["pixel"], plan["size_m"][1] / ro["pixel"]
            du, dv = off if (found["status"] == "confirmed" and off) else (0.0, 0.0)
            nh, nw = new.shape[:2]
            carried = self.ann.add(img_id, "box", [nw / 2 + du - cw / 2, nh / 2 + dv - ch / 2, cw, ch], "code", a["label"],
                                   f"carried from {annotation_id}: arrival {found['status']}",
                                   source={"from": annotation_id, "arrival": found["status"]})
            return {"arrival": found["status"], "why": found["why"], "offset_px": off, "corrected": corrected,
                    "offset_m": [du * ro["pixel"], dv * ro["pixel"]],
                    "image": img_id, "carried": carried["id"], "mag": round(ro["mag"]), "size_m": plan["size_m"]}

    # ---- reviewing ----
    TRACK = ("srot", "tilt", "stageX", "stageY", "focus", "mag", "stigX", "stigY", "gtX", "gtY", "gsX", "gsY", "detector",
             "contrast", "brightness")

    def review(self, run: str | None = None, compare: int = 3) -> dict:
        """A short account of a run for deciding what to change: what each phase did and found, how the instrument was
        changed along the way (first and last value of each control, with the reasons), the measurements, the key
        pictures, and how earlier runs of the same task went. Much smaller than the raw steps."""
        run = run or self._need_run()
        r = self.store.one("SELECT * FROM runs WHERE id=?", run)
        if r is None:
            raise ValueError("no such run")
        steps = self.store.steps(run)
        phases, changes, pictures, measured = [], {}, [], []
        for s in steps:
            if s["kind"] == "instrument" and s["name"] == "set" and isinstance(s["input"], dict):
                for k, v in s["input"].items():
                    if k in self.TRACK:
                        c = changes.setdefault(k, {"first": v, "last": v, "times": 0, "why": []})
                        c["last"], c["times"] = v, c["times"] + 1
                        if s["reason"] and s["reason"] not in c["why"] and len(c["why"]) < 3:
                            c["why"].append(s["reason"][:90])
            elif s["kind"] == "instrument" and s["name"] == "acquire" and s["image"]:
                role = (s["input"] or {}).get("role")
                if role in ("survey", "roi", "measure", "check", "assess", "rotation"):
                    pictures.append({"image": s["image"], "role": role, "why": (s["reason"] or "")[:70],
                                     "mag": round(((s["output"] or {}).get("state") or {}).get("mag") or 0)})
            elif s["kind"] in ("phase", "plan", "check", "error", "control") or s["name"] in ("accept", "reject"):
                out = s["output"]
                brief = {k: out[k] for k in list(out)[:8]} if isinstance(out, dict) else out
                phases.append({"step": s["id"], "name": s["name"], "status": s["status"], "why": (s["reason"] or "")[:160],
                               "out": brief})
                if s["name"] in ("measure", "check") and isinstance(out, dict):
                    measured.append({"at": s["name"], **{k: out.get(k) for k in ("value", "spread", "count", "feature_px")}})
        for k in ("srot",):
            if k in changes:
                import math
                changes[k]["degrees"] = [round(math.degrees(float(changes[k]["first"])), 2), round(math.degrees(float(changes[k]["last"])), 2)]
        keep = pictures[:2] + pictures[-4:] if len(pictures) > 6 else pictures
        earlier = []
        if r["spec"]:
            same = self.store.rows("SELECT id, specimen, outcome, value, failure, recipe, started FROM runs "
                                   "WHERE spec=? AND id!=? ORDER BY started DESC LIMIT ?", r["spec"], run, compare)
            for e in same:
                last_bad = self.store.one("SELECT name, reason FROM steps WHERE run=? AND status!='ok' AND kind!='instrument' "
                                          "ORDER BY seq DESC LIMIT 1", e["id"])
                earlier.append({**{k: e[k] for k in ("id", "specimen", "outcome", "value", "recipe")},
                                "last_problem": f"{last_bad['name']}: {last_bad['reason'][:90]}" if last_bad else None})
        return {"run": run, "kind": r["kind"], "specimen": r["specimen"], "outcome": r["outcome"], "value": r["value"],
                "recipe": r["recipe"], "instrument_calls": sum(s["kind"] == "instrument" for s in steps),
                "phases": phases[-30:], "instrument_changes": changes, "measurements": measured,
                "key_pictures": keep, "earlier_runs_of_this_task": earlier}

    # ---- answers the server rejected: ranges that cannot hold the true value (shared by every operator's run) ----
    def _rejected_file(self):
        return Path(self.store.folder) / "rejected.json"

    def excluded_ranges(self, challenge: str | None) -> list:
        f = self._rejected_file()
        data = json.loads(f.read_text()) if f.exists() else {}
        return [tuple(x) for x in data.get(challenge or "", [])]

    def add_rejection(self, challenge: str, value: float, tol: float, note: str = "") -> list:
        """A wrong answer v with relative tolerance t means the truth is not in [v/(1+t), v/(1-t)]."""
        f = self._rejected_file()
        data = json.loads(f.read_text()) if f.exists() else {}
        rng = [value / (1 + tol), value / (1 - tol)]
        data.setdefault(challenge, [])
        if rng not in data[challenge]:
            data[challenge].append(rng)
        f.write_text(json.dumps(data, indent=1))
        return data[challenge]

    def learn_rejection(self, challenge, out, tol) -> None:
        got = getattr(out, "submitted", None) or getattr(out, "verdict", None)
        try:
            if challenge and isinstance(got, dict) and got.get("correct") is False and out.value:
                self.add_rejection(challenge, float(out.value), float(tol or 0.05), "learned from the server's verdict")
        except Exception:
            pass

    def rate_lesson(self, lesson_id: str, verdict: str, why: str) -> dict:
        if verdict not in ("helped", "hurt", "not_relevant"):
            raise ValueError("verdict is helped, hurt or not_relevant")
        if verdict != "not_relevant":
            self.memory.lesson_result(lesson_id, verdict == "helped")
        if self.run:
            self.store.add_step(self.run, "agent", "plan", "rate_lesson", {"lesson": lesson_id, "verdict": verdict}, None,
                                "ok", why[:200])
        row = self.store.one("SELECT status, helped, failed FROM lessons WHERE id=?", lesson_id)
        return dict(row) if row else {"error": "no such lesson"}

    # ---- compiled plans: think in the sandbox, execute in the scored run without thinking ----
    def _plans_file(self):
        return Path(self.store.folder) / "plans.json"

    def plans(self) -> dict:
        f = self._plans_file()
        return json.loads(f.read_text()) if f.exists() else {}

    def save_plan(self, challenge_id: str, spec: dict, changes: dict | None, use_references: bool, note: str) -> dict:
        """The plan Claude worked out in the sandbox for a challenge: what to measure, the recipe changes and how to
        find the structure. A scored run then executes it with no thinking between instrument commands."""
        for k in ("quantity", "feature"):
            if not spec.get(k):
                raise ValueError(f"the plan needs spec.{k}")
        data = self.plans()
        old = data.get(challenge_id, {})
        data[challenge_id] = {"spec": spec, "changes": changes or {}, "use_references": bool(use_references),
                              "note": note[:400], "saved": time.time(), "from_run": self.run,
                              "observations": old.get("observations", []), "tests": old.get("tests", [])}
        self._plans_file().write_text(json.dumps(data, indent=1))
        if self.run:
            self.store.add_step(self.run, "agent", "plan", "save_plan", {"challenge": challenge_id}, data[challenge_id], "ok", note[:200])
        return {"saved": challenge_id, "plan": data[challenge_id]}

    def _eyes(self, kind: str, info: dict):
        """The agent's eyes for a compiled run: box the target on a survey picture, or judge a zoomed view."""
        factory = getattr(self, "claude_factory", None)
        if factory is None:
            return None
        from . import eyes
        cid = self._cid(None)
        card = self.ledger.card(cid) or {}
        atlas = self.ledger.atlas(card.get("specimen")) if card.get("specimen") else None
        _, ex = self.atlas_pictures(card.get("specimen")) if card.get("specimen") else ({}, None)
        img, ro = info["img"], info["ro"]
        client = factory()
        if kind == "steer":
            return self._steer_move(client, eyes, info, card, atlas, ex, cid)
        if kind == "judge":
            where = None
            ov = getattr(self, "_overview", None)
            if ov is not None and ro["pixel"] < 0.5 * ov["pixel"]:
                try:                                   # where the close-up sits on the overview
                    st0, st1 = ov["stage"], ro["stage"]
                    d = np.array([st1["x"] - st0["x"], st1["y"] - st0["y"]], float)
                    du, dv = -(ov["m"] @ d) / ov["pixel"]
                    H0, W0 = ov["img"].shape[:2]
                    H, W = img.shape[:2]
                    w, h = W * ro["pixel"] / ov["pixel"], H * ro["pixel"] / ov["pixel"]
                    cx, cy = W0 / 2 + du, H0 / 2 + dv
                    where = eyes.where_view(ov["img"], ov["box"], [cx - w / 2, cy - h / 2, w, h])
                except Exception:
                    where = None
            out = eyes.judge_view(client, img, ro["pixel"], card, atlas, ex, where)
            self.store.add_step(self.run, "agent", "plan", "eyes_judge", {"image": info["image"]}, out, "ok", out.get("reason", "")[:200])
            box = out.get("box") or []
            if out.get("verdict") != "wrong" and len(box) == 4:
                H, W = img.shape[:2]
                cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
                off_centre = abs(cx - W / 2) > 0.15 * W or abs(cy - H / 2) > 0.15 * H
                small = box[2] * box[3] < 0.5 * W * H
                if off_centre or small:              # the target is only part of the view: centre and zoom on it
                    label = out.get("label") or (card.get("spec") or {}).get("feature") or "target"
                    a = self.ann.add(info["image"], "box", box, "agent", label,
                                     f"the eyes: the target's part of the view, for {cid}",
                                     source={"by": "eyes-judge"}, actor="agent")
                    arr = self.go_to_roi(a["id"], 0.75, "the target is off-centre or small in the view: centre and zoom on it", "agent")
                    out["roi_m"], out["off"] = tuple(arr["size_m"]), tuple(arr["offset_m"])
            return out
        out = eyes.box_target(client, img, ro["pixel"], card, atlas, ex)
        if out.get("found") and len(out.get("box") or []) == 4:      # remember the overview the target was chosen on
            from ..pipeline import motion
            try:
                self._overview = {"img": img, "pixel": ro["pixel"], "stage": dict(ro["stage"]), "box": out["box"],
                                  "m": np.array(motion.model(self.session), float)}
            except Exception:
                self._overview = None
        self.store.add_step(self.run, "agent", "plan", "eyes_box", {"image": info["image"]}, out, "ok" if out.get("found") else "warn",
                            out.get("reason", "")[:200])
        if not out.get("found"):
            return None
        label = out.get("label") or (card.get("spec") or {}).get("feature") or "target"
        role = "target" if out.get("is_target") else "context (holds the target)"
        a = self.ann.add(info["image"], "box", out["box"], "agent", label, f"boxed by the eyes for {cid}: {role}",
                         source={"by": "eyes", "confidence": out.get("confidence"), "is_target": out.get("is_target")},
                         actor="agent")
        arr = self.go_to_roi(a["id"], 0.6, "the eyes boxed the target: go there", "agent")
        return {"roi_m": tuple(arr["size_m"]), "off": tuple(arr["offset_m"]), "box": out["box"],
                "confidence": out.get("confidence"), "reason": out.get("reason", "")}

    def _where_png(self, eyes, img, ro):
        """The overview with the chosen region (green) and the current view (red), or None."""
        ov = getattr(self, "_overview", None)
        if ov is None or ro["pixel"] >= 0.8 * ov["pixel"]:
            return None
        try:
            st0, st1 = ov["stage"], ro["stage"]
            d = np.array([st1["x"] - st0["x"], st1["y"] - st0["y"]], float)
            du, dv = -(ov["m"] @ d) / ov["pixel"]
            H0, W0 = ov["img"].shape[:2]
            H, W = img.shape[:2]
            w, h = W * ro["pixel"] / ov["pixel"], H * ro["pixel"] / ov["pixel"]
            return eyes.where_view(ov["img"], ov["box"], [W0 / 2 + du - w / 2, H0 / 2 + dv - h / 2, w, h])
        except Exception:
            return None

    def _steer_move(self, client, eyes, info, card, atlas, ex, cid) -> dict:
        """Ask Claude for the next move and carry it out. Annotations are made only for boxes Claude chose."""
        img, ro, runner = info["img"], info["ro"], info["runner"]
        out = eyes.steer(client, img, ro["pixel"], card, atlas, ex, self._where_png(eyes, img, ro),
                         info.get("history") or [], info.get("writes_left") or 0)
        self.store.add_step(self.run, "agent", "plan", "eyes_steer", {"image": info["image"]}, out, "ok",
                            f"{out.get('action')}: {out.get('reason', '')[:180]}")
        a, box = out.get("action"), out.get("box") or []
        label = out.get("label") or (card.get("spec") or {}).get("feature") or "target"
        if a in ("box_go", "measure") and len(box) == 4:
            ann = self.ann.add(info["image"], "box", box, "agent", label, f"chosen by the agent ({a}) for {cid}",
                               source={"by": "agent-steer"}, actor="agent")
            if a == "box_go":
                self.go_to_roi(ann["id"], 0.7, f"the agent: {out.get('reason', '')[:100]}", "agent")
            else:
                H, W = img.shape[:2]
                px = ro["pixel"]
                cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
                out["box_px"] = list(box)
                out["roi_m"] = (box[2] * px, box[3] * px)
                out["off"] = ((cx - W / 2) * px, (cy - H / 2) * px)
        elif a == "zoom" and (out.get("pixel_m") or 0) > 0:
            from ..pipeline.imaging import focus_sweep
            want = max(float(out["pixel_m"]), 1e-9)
            mag = float(min(ro["mag"] * ro["pixel"] / want, 400000))
            self.session.set(mag=mag, _reason=f"the agent: zoom to {want * 1e9:.0f} nm per pixel")
            f = runner.r["focus"]
            focus_sweep(self.session, self.session.readouts()["focus"], max(f["fine_step"] * 300 / mag * 10, 2e-7), 3, f["rsize"])
        elif a == "overview":
            ov = getattr(self, "_overview", None)
            if ov is not None:
                self.session.set(stageX=ov["stage"]["x"], stageY=ov["stage"]["y"],
                                 mag=float(ro["mag"] * ro["pixel"] / ov["pixel"]), _reason="the agent: back to the overview")
        return out

    def _run_playbook(self, runner, playbook, r, roi_m, off):
        """Run the measurement as a playbook (stages, checks, checkpoints, backtracking) instead of Runner.go."""
        from ..pipeline.runner import Outcome
        from ..playbook.engine import Engine, Stats, playbook_for
        pb = playbook if isinstance(playbook, dict) else playbook_for(self.spec, runner.r)
        runner.roi_m, runner.roi_off = roi_m, off
        if roi_m is not None:                          # region already chosen: no search stage
            pb = {**pb, "stages": [s for s in pb["stages"] if s["id"] != "find"]}
        cid = r["challenge"] or (self.practice or {}).get("id") or f"{self.spec.quantity}:{self.spec.feature}"
        budget = ((self.challenge if r["kind"] == "scored" else self.practice) or {}).get("budget") or {}
        eng = Engine(runner, pb, Stats(self.store.folder, cid), reserve=pb.get("budget", {}).get("writes_reserve", 20),
                     time_budget_s=budget.get("time"), ask_agent=self._eyes)
        if roi_m is not None:
            eng.ctx["found"] = True
        try:
            ctx = eng.run()
        except Exception as e:
            from ..twin.tracked import BudgetLow
            if isinstance(e, BudgetLow):
                runner.note("stopped", f"{e}: no answer without both checks", status="error")
                return Outcome(None, False, None, str(e))
            raise
        self._last_attempts = eng.attempts
        self._imaging_found = getattr(runner, "imaging_found", None)
        return Outcome(ctx["value"], bool(ctx["sure"]), ctx["submitted"], ctx["why"] or "playbook finished")

    def note_workflow(self, challenge_id: str, observation: str) -> dict:
        """A short observation about this challenge's workflow (what the specimen looks like, where the target is, what
        worked, what to avoid). Kept with the plan and shown to every later run of the challenge."""
        data = self.plans()
        entry = data.setdefault(challenge_id, {"observations": [], "tests": []})
        entry.setdefault("observations", []).append({"text": observation[:500], "run": self.run, "at": time.time()})
        entry["observations"] = entry["observations"][-12:]
        self._plans_file().write_text(json.dumps(data, indent=1))
        if self.run:
            self.store.add_step(self.run, "agent", "plan", "note_workflow", {"challenge": challenge_id}, None, "ok", observation[:200])
        return {"challenge": challenge_id, "observations": len(entry["observations"])}

    # ---- v2: workflow cards ----
    def _cid(self, challenge_id: str | None) -> str:
        r = self.store.one("SELECT challenge FROM runs WHERE id=?", self.run) if self.run else None
        cid = challenge_id or (r or {}).get("challenge") or (self.practice or {}).get("id")
        if not cid:
            raise ValueError("which challenge? give challenge_id")
        return cid

    def read_card(self, challenge_id: str | None = None) -> dict:
        """The card for a challenge and its recent trials: the task's whole memory in one place."""
        cid = self._cid(challenge_id)
        out = self.ledger.summary(cid)
        if out["card"] is None:
            out["hint"] = "no card yet: write one with edit_card (brief, spec, program) or start from a similar card"
        return out

    def edit_card(self, challenge_id: str, patch: dict, note: str, author: str = "agent") -> dict:
        """A new card version: top-level fields in the patch replace the card's (spec, imaging and target are merged
        key by key). Refused when the result does not validate against the operation library."""
        base = self.ledger.card(challenge_id) or {"challenge": challenge_id, "brief": "", "spec": {}, "program": {"stages": []},
                                                   "target": {}, "imaging": {}, "ruled_out": [], "notes": [],
                                                   "open_questions": [], "status": "draft"}
        card = {k: v for k, v in base.items() if not k.startswith("_")}
        for k, v in patch.items():
            if k in ("spec", "imaging", "target", "recipe") and isinstance(v, dict) and isinstance(card.get(k), dict):
                card[k] = {**card[k], **v}
            elif k == "notes" and isinstance(v, list):
                card["notes"] = (card.get("notes") or []) + v
            else:
                card[k] = v
        card["challenge"] = challenge_id
        saved = self.ledger.save(card, author, note)
        if self.run:
            self.store.add_step(self.run, "agent", "plan", "edit_card", {"challenge": challenge_id, "fields": list(patch)},
                                saved, "ok", note[:200])
        return saved

    def run_card(self, challenge_id: str | None = None, submit: bool = True, version: int | None = None) -> dict:
        """Execute a card's program on the open run (sandbox or scored) with no thinking in between, and record the
        trial: value, confidence, verdict, first failing stage and its cause, our-side time."""
        r = self.store.one("SELECT * FROM runs WHERE id=?", self._need_run())
        cid = self._cid(challenge_id)
        self._overview = None                          # set when the eyes choose the target on an overview
        self._imaging_found = None
        card = self.ledger.card(cid, version)
        if not card:
            raise ValueError(f"no card for {cid}")
        recent = [t for t in self.ledger.trials(cid, 10) if t["workflow"] == card["_id"]][:3]
        if r["kind"] != "scored" and len(recent) >= 3 and all(t["value"] is None for t in recent):
            raise ValueError("the last 3 trials of this card version produced no measurement: stop and report what "
                             "blocks it (diagnose them) instead of running it again")
        from ..ledger.card import to_playbook
        t0 = time.time()
        first = (self.store.one("SELECT MAX(seq) m FROM steps WHERE run=?", self.run) or {}).get("m") or 0
        w0, q0 = getattr(self.session, "writes", 0), getattr(self.session, "requests", 0)
        spec = {k: card["spec"][k] for k in ("quantity", "feature", "phase", "group", "band", "outer",
                                              "expected_min", "expected_max") if card["spec"].get(k) is not None}
        spec["method"] = card["spec"].get("method") or "default"   # the card decides, also 'no special method'
        if card["spec"].get("tilts_deg"):
            spec["tilts_deg"] = tuple(card["spec"]["tilts_deg"])
        self.spec = None
        self.set_spec(spec, f"card {cid} v{card['_version']}")
        changes = dict(card.get("recipe") or {})
        im = card.get("imaging") or {}
        if im.get("detector") or im.get("hv") or im.get("spot"):
            changes.setdefault("setup", {}).update({k: im[k] for k in ("detector", "hv", "spot", "dwell") if im.get(k)})
        out = self.measure(changes or None, submit=submit and r["kind"] == "scored", reason=f"card {cid} v{card['_version']}",
                           actor="code", use_references=True, lean=True, playbook=to_playbook(card))
        wall = time.time() - t0
        inst = sum((s["ms"] or 0) for s in self.store.steps(self.run) if s["seq"] > first and s["kind"] == "instrument") / 1000
        timing = {"wall_s": round(wall, 1), "instrument_s": round(inst, 1), "our_side_s": round(wall - inst, 1),
                  "writes": getattr(self.session, "writes", 0) - w0, "requests": getattr(self.session, "requests", 0) - q0}
        attempts = getattr(self, "_last_attempts", [])
        found = getattr(self, "_imaging_found", None)
        if found and found.get("ok") and r["kind"] != "scored":      # the protocol found settings that work: keep them
            c2 = {k: v for k, v in card.items() if not k.startswith("_")}
            c2["imaging"] = {**(c2.get("imaging") or {}), **{k: found[k] for k in ("detector", "spot", "dwell") if found.get(k)}}
            c2.setdefault("recipe", {}).setdefault("measure", {})["frames"] = found["frames"]
            self.ledger.save(c2, "agent", f"imaging protocol: structure {found['structure']} with {found}")
        verdict = self.server_verdict(self.run) if r["kind"] == "scored" else None
        tid = self.ledger.add_trial(cid, card["_id"], "scored" if r["kind"] == "scored" else "sandbox", self.run,
                                    getattr(self, "seed", None), out.get("value"), out.get("confident"), verdict,
                                    attempts, timing)
        if verdict and verdict.get("correct") is False and out.get("value"):
            tol = (card["spec"].get("tolerance") or 0.05)
            self.add_rejection(cid, float(out["value"]), float(tol))
            self.edit_card(cid, {"ruled_out": (card.get("ruled_out") or []) + [[out["value"] / (1 + tol), out["value"] / (1 - tol)]]},
                           "server rejected the answer", "code")
        out.update({"trial": tid, "timing": timing,
                    "attempts": [{k: a.get(k) for k in ("stage", "do", "status", "cause", "writes", "seconds")} for a in attempts]})
        return out

    def diagnose(self, trial_id: str) -> dict:
        """Where a trial went wrong: the first failing stage, its cause and checks, and the run's pictures to look at."""
        t = self.ledger.trial(trial_id)
        if not t:
            raise ValueError("no such trial")
        stages = t.pop("stages")
        bad = [s for s in stages if s["status"] == "failed"]
        pics = self.store.rows("SELECT s.seq, s.reason, s.image FROM steps s WHERE s.run=? AND s.image IS NOT NULL AND "
                               "s.name='acquire' ORDER BY s.seq DESC LIMIT 8", t["run"]) if t.get("run") else []
        return {"trial": {k: t[k] for k in ("id", "mode", "seed", "value", "confident", "correct", "cause", "failed_stage",
                                             "our_side_s", "writes", "requests")},
                "stages": [{"stage": s["stage"], "op": s["op"], "status": s["status"], "cause": s["cause"],
                            "checks": json.loads(s["checks"] or "[]")[:4], "writes": s["writes"], "seconds": s["seconds"]}
                           for s in stages],
                "first_failure": bad[0]["stage"] if bad else None,
                "pictures": [{"image": p["image"], "step": p["seq"], "what": (p["reason"] or "")[:60]} for p in pics]}

    def atlas_pictures(self, specimen: str) -> tuple[dict, str | None]:
        """Labelled example pictures of the sample's structures: the clear taught references (search, detail and
        NOT-the-target examples). What to look for, shown, not only described."""
        import textwrap
        rows = self.store.rows("SELECT id, label, path, mag, status, place FROM refs WHERE specimen=? AND status!='retired' "
                               "ORDER BY (status='approved') DESC, created DESC LIMIT 12", specimen)
        tiles, items = [], []
        for r in rows:
            im = cv2.imread(r["path"], -1) if r["path"] else None
            if im is None or min(im.shape[:2]) < MIN_REF_PX:
                continue
            a = im.astype(np.float32)
            a = a.mean(2) if a.ndim == 3 else a
            v = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            h, w = v.shape
            s = 240 / max(h, w)
            v = cv2.resize(v, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            role = (json.loads(r["place"]).get("role") if r["place"] else None) or "search"
            tile = np.full((310, 260, 3), 28, np.uint8)
            tile[6:6 + v.shape[0], 10:10 + v.shape[1]] = cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)
            col = (90, 90, 230) if role == "negative" else (120, 210, 120)
            cv2.rectangle(tile, (8, 4), (12 + v.shape[1], 8 + v.shape[0]), col, 2)
            lines = [f"{'NOT THE TARGET' if role == 'negative' else role.upper()}  {(r['mag'] or 0):.0f}x  {r['id'][-6:]}"]
            lines += textwrap.wrap(r["label"] or "", 38)[:2]
            for i, t in enumerate(lines):
                cv2.putText(tile, t, (6, 262 + i * 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 235, 235), 1)
            tiles.append(tile)
            items.append({"reference": r["id"], "role": role, "label": r["label"], "mag": r["mag"]})
        if not tiles:
            return {"specimen": specimen, "examples": [], "hint": "no clear references yet: teach some (retake=true)"}, None
        cols = min(4, len(tiles))
        rws = (len(tiles) + cols - 1) // cols
        sheet = np.full((rws * 310, cols * 260, 3), 28, np.uint8)
        for i, t in enumerate(tiles):
            r_, c_ = divmod(i, cols)
            sheet[r_ * 310:(r_ + 1) * 310, c_ * 260:(c_ + 1) * 260] = t
        ok, png = cv2.imencode(".png", sheet)
        return {"specimen": specimen, "examples": items}, base64.b64encode(png.tobytes()).decode()

    def edit_atlas(self, specimen: str, patch: dict, note: str) -> dict:
        """Add to what the team knows about a sample: structures (name, looks, size, role), distractors, imaging,
        tasks. Lists are extended, other fields replaced. Shared by every task on this sample."""
        base = self.ledger.atlas(specimen) or {"summary": "", "structures": [], "distractors": [], "imaging": "", "tasks": {}}
        e = {k: v for k, v in base.items() if not k.startswith("_")}
        for k, v in patch.items():
            if isinstance(v, list) and isinstance(e.get(k), list):
                e[k] = e[k] + v
            elif isinstance(v, dict) and isinstance(e.get(k), dict):
                e[k] = {**e[k], **v}
            else:
                e[k] = v
        out = self.ledger.save_atlas(specimen, e, "agent", note)
        if self.run:
            self.store.add_step(self.run, "agent", "plan", "edit_atlas", {"specimen": specimen, "fields": list(patch)},
                                out, "ok", note[:200])
        return out

    def compare_trials(self, challenge_id: str | None = None) -> dict:
        cid = self._cid(challenge_id)
        return {"challenge": cid, "trials": self.ledger.summary(cid)["trials"]}

    def run_plan(self, challenge_id: str | None = None, submit: bool = True) -> dict:
        """Execute the saved plan on the open run: no model calls, no SAM, commands back to back. Reports how much
        of the wall time was spent on our side (which the score counts) and how much waiting for the instrument."""
        r = self.store.one("SELECT * FROM runs WHERE id=?", self._need_run())
        cid = challenge_id or r["challenge"] or (self.practice or {}).get("id")
        plan = self.plans().get(cid or "")
        if not plan:
            raise ValueError(f"no saved plan for {cid}: save_plan in the sandbox first")
        t0 = time.time()
        first = (self.store.one("SELECT MAX(seq) m FROM steps WHERE run=?", self.run) or {}).get("m") or 0
        self.spec = None
        self.set_spec(plan["spec"], f"compiled plan for {cid}")
        out = self.measure(plan["changes"], submit=submit and r["kind"] == "scored", reason=f"compiled plan for {cid}",
                           actor="code", use_references=plan["use_references"], lean=True,
                           playbook=plan.get("playbook") or "default")
        out["attempts"] = [{k: a[k] for k in ("stage", "do", "status", "writes", "seconds")}
                           for a in getattr(self, "_last_attempts", [])]
        wall = time.time() - t0
        inst = sum((s["ms"] or 0) for s in self.store.steps(self.run) if s["seq"] > first and s["kind"] == "instrument") / 1000
        out["timing"] = {"wall_s": round(wall, 1), "instrument_s": round(inst, 1), "our_side_s": round(wall - inst, 1)}
        data = self.plans()                          # every execution is a test of the plan, kept with it
        if cid in data:
            data[cid].setdefault("tests", []).append({"run": self.run, "kind": r["kind"], "value": out.get("value"),
                                                     "confident": out.get("confident"), "reason": out.get("reason"),
                                                     "our_side_s": out["timing"]["our_side_s"], "at": time.time()})
            data[cid]["tests"] = data[cid]["tests"][-10:]
            self._plans_file().write_text(json.dumps(data, indent=1))
        return out

    # ---- imaging memory per specimen (learned in the sandbox, used in every later run) ----
    def _imaging_file(self):
        return Path(self.store.folder) / "imaging.json"

    def imaging(self, specimen: str | None = None) -> dict:
        f = self._imaging_file()
        data = json.loads(f.read_text()) if f.exists() else {}
        return data.get(specimen, {}) if specimen else data

    def set_imaging(self, specimen: str, detector: str | None, min_measure_mag: float | None, reason: str,
                    hv: float | None = None, fast_frames: int | None = None) -> dict:
        """Remember how a specimen must be imaged (e.g. the grating teeth show only with ETD, above 2000x)."""
        if detector not in (None, "etd", "bse", "inlens", "lvd"):
            raise ValueError("detector is etd, bse, inlens or lvd")
        data = self.imaging()
        prof = data.get(specimen, {})
        if detector:
            prof["detector"] = detector
        if min_measure_mag:
            prof["min_measure_mag"] = float(min_measure_mag)
        if hv:
            prof["hv"] = float(hv)
        if fast_frames:                       # charging specimen: fast scans averaged instead of one slow scan
            prof["fast_frames"] = int(fast_frames)
        prof["reason"] = reason[:300]
        data[specimen] = prof
        self._imaging_file().write_text(json.dumps(data, indent=1))
        if self.run:
            self.store.add_step(self.run, "agent", "plan", "set_imaging", {"specimen": specimen}, prof, "ok", reason)
        return {specimen: prof}

    # ---- general actions ----
    def correct(self, action: str, reason: str = "") -> dict:
        """Run one general action on the open session and report what it found."""
        from ..pipeline import actions as act
        run = self._need_run()
        s = self.session
        with self._lock:
            if action == "assess":
                img, ro = s.acquire("assess", _reason=reason or "judge the picture")
                out = {**act.assess(img, ro.get("pixel")), "image": s.last_image, "mag": ro.get("mag"),
                       "gun_transmission": s.readouts().get("gunTransmission"), "stage": ro.get("stage")}
            elif action == "align_gun":
                out = act.align_gun(s)
            elif action == "level_stage":
                out = act.level_stage(s)
            elif action == "straighten":
                out = act.straighten(s)
            elif action == "stigmate":
                out = act.stigmate(s)
            elif action == "calibrate_motion":
                from ..pipeline import motion
                out = motion.calibrate(s)
            elif action == "focus":
                ro = s.readouts()
                f = DEFAULT["focus"]
                best = focus_sweep(s, ro["focus"], max(f["fine_step"] * 300 / ro["mag"] * 10, 2e-7), f["n"], f["rsize"])
                out = {"focus_m": best}
            else:
                raise ValueError("action is assess, align_gun, level_stage, straighten, stigmate, focus or calibrate_motion")
        self.store.add_step(run, "agent", "phase", action, None, out, "ok", reason or f"{action} on request")
        return out

    def set_controls(self, values: dict, reason: str) -> dict:
        """Set instrument controls directly (any the session lists, e.g. srot, stageX, mag, stigX). Recorded."""
        self._need_run()
        if not isinstance(values, dict) or not values:
            raise ValueError("give the controls as an object, for example {\"srot\": 0.1}")
        if "wd" in values:
            raise ValueError("the stage height (wd) is not changed by the agent: it risks a touch alarm")
        with self._lock:
            self.session.set(**values, _reason=reason)
            if set(values) & {"hv", "detector", "spot"}:
                from ..pipeline.imaging import set_contrast
                set_contrast(self.session)            # a new voltage, detector or spot needs new brightness/contrast
            ro = self.session.readouts()
        out = {"set": values, "mag": ro.get("mag"), "stage": ro.get("stage"), "touch_alarm": ro.get("touchAlarm"),
               "gun_transmission": ro.get("gunTransmission")}
        if ro.get("gunTransmission") is not None and float(ro["gunTransmission"]) < 0.5:
            out["warning"] = ("gun transmission is low: pictures will be mostly noise. Realign the gun (correct "
                              "align_gun) before taking pictures; a voltage change often causes this.")
        return out

    # ---- references (taught examples) ----
    def save_reference(self, annotation_id: str, quantity: str | None = None, feature: str | None = None,
                       note: str = "", author: str = "agent", label: str | None = None, role: str = "search",
                       retake: bool = False) -> dict:
        """Keep an annotation as a taught example of where the feature is, for this specimen and measurement.

        The label is set first (so reuse finds it by name), the place is stored (stage position of the box centre,
        magnification, scan rotation, specimen and seed) so go_to_reference can return to it, and SAM outlines the
        box: that outline is a draft to accept or reject, and accepted outlines train SAM."""
        a = self.ann.get(annotation_id)
        if label and label.strip() and label.strip() != a.get("label"):
            a = self.ann.get(self.label(annotation_id, label.strip(), "label chosen before saving as a reference", author)["id"])
            annotation_id = a["id"]
        if not (a.get("label") or "").strip():
            raise ValueError("give the reference a label (what the box holds, e.g. 'comb fingers')")
        vague = {"region", "regions", "area", "roi", "priority", "target", "box", "zone", "thing", "part", "here", "this",
                 "selection", "selected", "interest", "of", "the", "a", "main", "important", "1", "2", "3"}
        words = [w for w in a["label"].lower().replace("-", " ").replace("_", " ").split() if w.isalpha() or w.isdigit()]
        if not words or all(w in vague for w in words):
            raise ValueError("the label says where, not what: name the structure, e.g. 'comb fingers of the left comb drive', "
                             "'M3 track array', 'grating coupler teeth'")
        img, row = self._image(a["image"])
        if retake:                                  # a clean picture of the boxed structure, then save from that
            a = self._retake_reference(a, img, row)
            annotation_id = a["id"]
            img, row = self._image(a["image"])
        x_, y_, w_, h_ = a["bbox"]
        if min(w_, h_) < MIN_REF_PX:
            raise ValueError(f"the box is only {w_:.0f} x {h_:.0f} px: too small to recognise again. Zoom in so the "
                             f"structure spans at least {MIN_REF_PX} px, or save with retake=true (the microscope centres "
                             "on the box, zooms, focuses and averages frames, then saves that clean picture)")
        from ..pipeline.runner import picture_quality
        crop = img[int(y_):int(y_ + h_), int(x_):int(x_ + w_)]
        q = picture_quality(crop)
        if not q["ok"]:
            raise ValueError(f"the boxed picture is {q['why']}: fix the imaging (or retake=true) before teaching it")
        run = self.store.one("SELECT * FROM runs WHERE id=?", row["run"]) if row["run"] else None
        spec = self.spec.to_dict() if self.spec else {}
        q, f = quantity or spec.get("quantity"), feature or spec.get("feature") or a.get("label")
        if not q or not f:
            raise ValueError("say which quantity and feature this reference is for")
        st = json.loads(row["settings"] or "{}")
        place = None
        if st.get("stage") and row["pixel"]:
            x, y, w, h = a["bbox"]
            H, W = img.shape[:2]
            live = (self.session.get() if (self.session is not None and row["run"] == self.run) else {}) or {}
            from ..pipeline.motion import to_stage
            ddx, ddy = to_stage(self.session if row["run"] == self.run else None, x + w / 2 - W / 2, y + h / 2 - H / 2, row["pixel"])
            place = {"stageX": st["stage"]["x"] + ddx, "stageY": st["stage"]["y"] + ddy,
                     "mag": st.get("mag"), "focus": st.get("focus"), "srot": live.get("srot"),
                     "tilt": st["stage"].get("tilt"), "seed": getattr(self, "seed", None) if row["run"] == self.run else None}
            if role not in ("search", "detail", "negative"):
                raise ValueError("role is search (find it at survey scale), detail (confirm close up) or negative (not this)")
            place["role"] = role
        got = self.refs.save(a, row, img, f"{q}:{f}", run["specimen"] if run else None, author, note, place)
        if self.run:
            sid = self.store.add_step(self.run, "agent" if author == "agent" else "user", "plan", "save_reference",
                                      {"annotation": annotation_id}, got, "ok", note or "keep as a taught example", image=row["id"])
            self.refs.set_taught_step(got["id"], sid)
        try:                                   # SAM outline of what was boxed: a draft that can train SAM once accepted
            o = self.segment(row["id"], [annotation_id], a["label"], "agent" if author == "agent" else "user")
            self.refs.set_outline(got["id"], o["id"])
            got["outline"] = {"annotation": o["id"], "model": o["source"].get("model"), "score": o["source"].get("score"),
                              "next": "look at it with show_annotations, then decide_annotation"}
        except ValueError as e:
            got["outline"] = {"error": str(e)}
        return got

    def _retake_reference(self, a: dict, img, row) -> dict:
        """Centre on the box, zoom so it fills ~60% of the view, focus, average 4 frames, and box the same structure
        on that clean picture."""
        if self.session is None or row["run"] != self.run:
            raise ValueError("retake needs the picture to come from the open run")
        from ..pipeline.motion import to_stage
        from ..pipeline.imaging import focus_sweep
        x, y, w, h = a["bbox"]
        H, W = img.shape[:2]
        st = json.loads(row["settings"] or "{}")
        ro = self.session.readouts()
        ddx, ddy = to_stage(self.session, x + w / 2 - W / 2, y + h / 2 - H / 2, row["pixel"])
        k = 0.6 * min(W / max(w, 1), H / max(h, 1))
        mag = float(min((st.get("mag") or ro["mag"]) * k, 200000))
        with self._lock:
            self.session.set(stageX=st["stage"]["x"] + ddx, stageY=st["stage"]["y"] + ddy, mag=mag,
                             _reason="retake: centre the structure and zoom so it fills the view")
            focus_sweep(self.session, self.session.readouts()["focus"], max(1e-6 * 300 / mag * 10, 2e-7), 5, 25)
            frames = [self.session.acquire("reference", _reason=f"retake: frame {i + 1} of 4")[0].astype(np.float64)
                      for i in range(4)]
            avg = (sum(frames) / 4).clip(0, 65535).astype(np.uint16)
            ro = self.session.readouts()
        iid = self.store.save_image(self.run, avg, ro.get("pixel"), {"mag": ro.get("mag"), "stage": ro.get("stage"),
                                                                    "focus": ro.get("focus")}, "reference")
        bw, bh = w * k, h * k
        geom = [W / 2 - bw / 2, H / 2 - bh / 2, bw, bh]
        return self.ann.add(iid, "box", geom, "agent", a.get("label") or "", "retaken clean picture of the taught box",
                            parent=a["id"], source={"by": "retake", "from": a["id"]}, actor="agent")

    def go_to_reference(self, reference_id: str, fill: float = 0.6, reason: str = "") -> dict:
        """Return to where a reference was taught: stage position, magnification and scan rotation, then check by
        matching that the structure is in view. Exact on the same specimen and seed; elsewhere only a starting guess."""
        from ..pipeline import reference as refmatch
        run = self._need_run()
        r = self.refs.get(reference_id)
        place = json.loads(r["place"]) if r.get("place") else None
        if not place:
            raise ValueError("this reference has no stored place; use measure (it searches for the reference)")
        cur = self.store.one("SELECT specimen FROM runs WHERE id=?", run)
        exact = cur["specimen"] == r["specimen"] and place.get("seed") is not None and place.get("seed") == getattr(self, "seed", None)
        size = json.loads(r["size_m"])
        mag = float(min(max(0.127 * float(min(max(fill, 0.2), 0.9)) / max(size[0], size[1] * 1024 / 768), 100), 300000))
        values = {"stageX": place["stageX"], "stageY": place["stageY"], "mag": mag}
        if place.get("srot") is not None:
            values["srot"] = place["srot"]
        with self._lock:
            self.session.set(**values, _reason=reason or f"go to where reference {reference_id} was taught")
            img, ro = self.session.acquire("roi", _reason="check that the taught structure is in view")
            m = refmatch.match(img, ro["pixel"], self.refs.image(r), r["pixel"], (0.0, -3.0, 3.0))
        self.store.add_step(run, "agent", "check", "go_to_reference", {"reference": reference_id},
                            {k: m.get(k) for k in ("status", "score", "box")}, "ok" if m["status"] in ("found", "ambiguous") else "warn",
                            m["why"] if "why" in m else "", image=self.session.last_image)
        return {"exact_place": exact, "match": {k: m.get(k) for k in ("status", "score", "second", "box", "why")},
                "image": self.session.last_image, "mag": round(ro["mag"]),
                "note": None if exact else "different specimen or seed: the stored place is only a guess; measure will search"}

    def decide(self, annotation_id: str, accept: bool, reason: str = "", by: str = "agent") -> dict:
        out = self.ann.summary(self.ann.decide(annotation_id, accept, reason, by=by))
        if accept:
            try:                               # the decision stands even if the training check fails
                out["sam_training"] = self.models.maybe_train(f"new accepted outlines (last: {annotation_id})",
                                                              scored_open=bool(self.session and self.session.challenge))
            except Exception as e:
                out["sam_training"] = {"started": False, "why": f"training check failed: {type(e).__name__}: {e}"}
        return out

    def teach_status(self, quantity: str | None = None, feature: str | None = None, specimen: str | None = None) -> dict:
        """The standard teaching checklist for one task: what is done and the next step. The same for every task."""
        r = self.store.one("SELECT * FROM runs WHERE id=?", self.run) if self.run else None
        spec = self.spec.to_dict() if self.spec else {}
        q, f = quantity or spec.get("quantity"), feature or spec.get("feature")
        sp = specimen or (r["specimen"] if r else None)
        if not q or not f or not sp:
            raise ValueError("say the quantity, the feature and the specimen (or set_spec in an open run)")
        mine = [x for x in self.refs.recall(f"{q}:{f}", sp, scored=False, k=10) if x["specimen"] == sp and x["author"] == "agent"]
        steps = []
        best = mine[0] if mine else None
        place = json.loads(best["place"]) if best and best.get("place") else {}
        outline = self.ann.get(place["outline"]) if place.get("outline") else None
        uses = self.store.rows("SELECT u.run, u.success FROM ref_uses u WHERE u.ref=?", best["id"]) if best else []
        other = [u for u in uses if u["run"] != best["run"]] if best else []
        checks = [
            ("1 survey and propose regions in a sandbox of this specimen", bool(best)),
            ("2 box only the structure that holds the feature, with a specific label", bool(best)),
            ("3 save_reference (stores label, place and a SAM outline)", bool(best)),
            ("4 look at the SAM outline and accept or reject it", bool(outline and outline["status"] in ("accepted", "rejected"))),
            ("5 measure on a second seed: confident with this reference", any(u["success"] for u in other)),
            ("6 a remembered measuring magnification", bool(place.get("measure_mag"))),
        ]
        for name, done in checks:
            steps.append({"step": name, "done": done})
        nxt = next((s["step"] for s in steps if not s["done"]), None)
        return {"task": f"{q}:{f}", "specimen": sp, "reference": best["id"] if best else None,
                "label": best["label"] if best else None, "steps": steps,
                "ready_for_scored_run": nxt is None, "next": nxt or "taught and verified: ready for a scored run"}

    def trace_reference(self, reference_id: str) -> dict:
        return self.refs.trace(reference_id)

    def label(self, annotation_id: str, label: str, note: str = "", author: str = "agent") -> dict:
        """Change a shape's label. Saved as a new version (same geometry) so the history is kept; it starts as a draft."""
        a = self.ann.get(annotation_id)
        if not label.strip():
            raise ValueError("give a label")
        new = self.ann.add(a["image"], a["kind"], a["geometry"], author, label.strip()[:80], note or f"relabelled as {label}",
                           parent=annotation_id, source={"relabel_of": annotation_id})
        return self.ann.summary(new)

    def propose_regions(self, image_id: str | None = None, grid: tuple[int, int] = (8, 6), max_regions: int = 12,
                        min_score: float = 0.7, author: str = "agent") -> dict:
        """Ask SAM what is in a picture: one click per grid cell, duplicates merged, tiny and huge outlines dropped,
        similar outlines grouped (a group of many alike is usually a repeating feature). Each kept outline is saved as a
        draft labelled 'proposal-<group>' so it can be looked at, relabelled, accepted or used as a region."""
        img, row = self._image(image_id)
        H, W = img.shape[:2]
        t0 = time.time()
        found, model = [], None
        for gy in range(grid[1]):
            for gx in range(grid[0]):
                x, y = (gx + 0.5) * W / grid[0], (gy + 0.5) * H / grid[1]
                try:
                    got = self.seg.segment(img, row["path"], row["sha"], None, [[x, y, 1]], "sam")
                except ValueError:
                    continue
                model = got["model"]
                m = got["mask"].astype(bool)
                area = int(m.sum())
                if got["score"] < min_score or area < 0.0005 * W * H or area > 0.6 * W * H:
                    continue
                if any((m & f["mask"]).sum() / max((m | f["mask"]).sum(), 1) > 0.7 for f in found):
                    continue
                ys, xs = np.nonzero(m)
                bw, bh = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
                found.append({"mask": m, "score": float(got["score"]), "area": area, "bbox": [int(xs.min()), int(ys.min()), bw, bh],
                              "aspect": round(max(bw, bh) / max(1, min(bw, bh)), 2)})
        groups: list[list[dict]] = []
        for f in sorted(found, key=lambda f: -f["area"]):
            for gp in groups:
                r = gp[0]
                if 0.7 < f["area"] / r["area"] < 1.43 and 0.75 < f["aspect"] / r["aspect"] < 1.33:
                    gp.append(f)
                    break
            else:
                groups.append([f])
        groups.sort(key=lambda gp: (-len(gp), -gp[0]["area"]))
        px = row["pixel"]
        out, kept = [], 0
        for gi, gp in enumerate(groups):
            for f in gp:
                if kept >= max_regions:
                    break
                a = self.ann.add(row["id"], "mask", encode(f["mask"]), "sam", f"proposal-{gi + 1}",
                                 f"SAM proposal, group {gi + 1} of {len(gp)} alike", source={"model": model, "score": f["score"],
                                                                                            "proposal_group": gi + 1},
                                 actor="agent" if author == "agent" else "user")
                kept += 1
                out.append({"annotation": a["id"], "group": gi + 1, "group_size": len(gp), "bbox": f["bbox"],
                            "area_px": f["area"], "size_um": [round(f["bbox"][2] * px * 1e6, 3), round(f["bbox"][3] * px * 1e6, 3)] if px else None,
                            "aspect": f["aspect"], "score": round(f["score"], 3)})
        return {"image": row["id"], "model": model, "proposals": out, "groups": len(groups),
                "seconds": round(time.time() - t0, 1),
                "note": "drafts only: look(show_annotations=true) to check them before relying on any"}

    def retire_reference(self, reference_id: str, reason: str, by: str = "agent") -> dict:
        """Stop using a reference. The agent may retire its own trial references, not ones a person approved."""
        r = self.refs.get(reference_id)
        if by == "agent" and r["status"] == "approved":
            raise ValueError("a person approved this reference; only a person can retire it")
        out = self.refs.set_status(reference_id, "retired")
        if self.run:
            self.store.add_step(self.run, by, "plan", "retire_reference", {"reference": reference_id}, out, "ok", reason)
        return out

    def references(self, quantity: str | None = None, feature: str | None = None, specimen: str | None = None) -> list[dict]:
        rows = self.refs.all()
        return [r for r in rows if (not quantity or r["key"].startswith(quantity + ":"))
                and (not feature or r["key"].endswith(":" + feature)) and (not specimen or r["specimen"] == specimen)]

    # ---- looking ----
    def steps(self, only_problems: bool = False, last: int = 30) -> list[dict]:
        out = self.store.steps(self._need_run(), only_problems)[-last:]
        return [{k: s[k] for k in ("id", "seq", "actor", "name", "status", "reason", "input", "output", "image")} for s in out]

    def candidates(self, image_id: str | None = None) -> list[dict]:
        img, _ = self._image(image_id)
        return regions(img)[:8]

    def look(self, image_id: str | None = None, box: list[int] | None = None, size: int = 512,
             show_annotations: bool = False, enhance: bool = False) -> tuple[dict, str]:
        """An 8-bit view for Claude to see: optional crop, at most `size` pixels. Never used for measuring.
        With show_annotations, outlines are drawn: green accepted, amber drafts."""
        img, row = self._image(image_id)
        marks = self.ann.on(row["id"]) if show_annotations else []
        if box:
            x, y, w, h = box
            img = img[max(0, y):y + h, max(0, x):x + w]
        a = img.astype(np.float32)
        lo, hi = np.percentile(a, (0.5, 99.5))
        v = np.clip((a - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
        if enhance:                       # for the eye only: denoise, then local contrast; measurements never see this
            v = cv2.fastNlMeansDenoising(v, None, 12, 7, 21)
            v = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(v)
        k = max(1.0, max(v.shape) / size)
        if k > 1:
            v = cv2.resize(v, (int(v.shape[1] / k), int(v.shape[0] / k)), interpolation=cv2.INTER_AREA)
        if marks:
            v = cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)
            ox, oy = (box[0], box[1]) if box else (0, 0)
            for m in marks:
                colour = (90, 200, 90) if m["status"] == "accepted" else (40, 170, 240)
                shapes = self.ann.outline(m) if m["kind"] == "mask" else \
                    [m["geometry"]] if m["kind"] == "polygon" else \
                    [[[m["bbox"][0], m["bbox"][1]], [m["bbox"][0] + m["bbox"][2], m["bbox"][1]],
                      [m["bbox"][0] + m["bbox"][2], m["bbox"][1] + m["bbox"][3]], [m["bbox"][0], m["bbox"][1] + m["bbox"][3]]]] \
                    if m["kind"] == "box" else []
                for poly in shapes:
                    pts = np.array([[(x - ox) / k, (y - oy) / k] for x, y in poly], np.int32)
                    cv2.polylines(v, [pts], True, colour, 1)
                if m["kind"] == "points":
                    for x, y, lab in m["geometry"]:
                        cv2.circle(v, (int((x - ox) / k), int((y - oy) / k)), 3, (90, 200, 90) if lab else (60, 60, 230), -1)
        ok, png = cv2.imencode(".png", v)
        info = {"image": row["id"], "pixel_m": row["pixel"] * k if row["pixel"] else None, "shown_px": [v.shape[1], v.shape[0]],
                "annotations_drawn": len(marks),
                "scale_from_original": k, "settings": json.loads(row["settings"] or "{}")}
        return info, base64.b64encode(png.tobytes()).decode()

    def acquire_avg(self, frames: int = 1, reason: str = "") -> dict:
        """Take `frames` pictures at the current settings and phase-register + average them (noise falls as sqrt(frames)
        without drift blur). Picture-taking costs no writes."""
        from ..pipeline.measure import structure_snr
        from ..pipeline.actions import streaks
        from ..pipeline.imaging import is_full_resolution, register_and_average
        frames = max(1, min(int(frames), 32))
        with self._lock:
            run = self._need_run()
            stack, last, ro = [], None, None
            for k in range(frames):
                last, ro = self.session.acquire("probe", _reason=reason or f"agent picture, frame {k + 1} of {frames}")
                stack.append(last)
            avg, shifts = register_and_average(stack)
            settings = {k: ro.get(k) for k in ("mag", "hv", "spot", "dwell", "detector", "focus", "pixel")}
            settings["frames"] = frames
            iid = self.store.save_image(run, np.clip(np.rint(avg), 0, 65535).astype(np.uint16), ro["pixel"], settings, "agent_avg") if frames > 1 \
                else self.session.last_image
        from ..pipeline.imaging import sharpness
        try:
            sharp = round(float(sharpness(avg, 256)), 4)
        except Exception:
            sharp = None
        return {"image_id": iid, "frames": frames, "pixel_nm": round(ro["pixel"] * 1e9, 3), "sharpness": sharp,
                "focus_m": ro.get("focus"), "wd_m": (ro.get("stage") or {}).get("wd"),
                "field_um": round(avg.shape[1] * ro["pixel"] * 1e6, 2), "size_px": [int(avg.shape[1]), int(avg.shape[0])],
                "full_resolution": is_full_resolution(last),
                "max_drift_px": round(max((float(np.hypot(dx, dy)) for dx, dy in shifts), default=0.0), 2),
                "structure_strength": round(structure_snr(avg, ro["pixel"]), 1), "streaks": round(float(streaks(last)), 3),
                "settings": settings, "writes_used": getattr(self.session, "writes", None),
                "note": "structure_strength: ~10 noise only, >= 40 clear repeating structure. Look at a full-resolution crop to see it yourself."}

    def analyze(self, image_id: str | None, box: list | None, quantity: str, phase: str = "bright",
                period_hint_m: float | None = None, method: str | None = None,
                edge_criterion: str | None = None) -> dict:
        """Every measuring method on one picture (or a box in it): what each one finds, so you can judge which is right."""
        from ..pipeline import measure as M
        img, row = self._image(image_id)
        px = float(row["pixel"])
        if box:
            x, y, w, h = [int(v) for v in box]
            img = img[max(0, y):y + h, max(0, x):x + w]
        a = img.astype(np.float64)
        out = {"image_id": row["id"], "pixel_nm": round(px * 1e9, 3), "area_px": [int(a.shape[1]), int(a.shape[0])],
               "structure_strength": round(M.structure_snr(a, px, period_hint_m), 1)}
        def res(r):
            if r is None:
                return None
            d = {"value_nm": round(r.value * 1e9, 2) if quantity != "duty" else round(r.value, 4), "count": r.count,
                 "method": r.method}
            if getattr(r, "feature_px", None):
                d["feature_px"] = round(float(r.feature_px), 1)
            return d
        try:
            out["standard"] = res(M.measure(a, px, quantity, phase))
            if method:
                out["method_" + method] = res(M.measure(a, px, quantity, phase, method=method,
                                                        outer=True if method == "square" else None))
        except Exception as e:
            out["standard"] = f"error: {e}"
        try:
            lat_res, lat_cands = M.lattice_candidates(a, px, period_m=period_hint_m)
            out["lattice_2d"] = res(lat_res)
            if lat_cands:
                out["lattice_candidates"] = [
                    {k: c[k] for k in ("multiple", "period_nm", "period_px", "spec_snr", "ac_score", "chosen")}
                    for c in lat_cands
                ]
        except Exception as e:
            out["lattice_2d"] = f"error: {e}"
        if quantity in ("width", "gap", "duty") or edge_criterion:
            try:
                ev = M.stripe_edge_variants(a, px, "dark" if quantity == "gap" else phase)
                if ev:
                    out["edge_variants"] = {
                        k: {
                            "value_nm": round(v["value"] * 1e9, 2) if v["value"] is not None else None,
                            "count": v["count"],
                            "spread_nm": round(v["spread"] * 1e9, 2) if v["spread"] is not None else None,
                        }
                        for k, v in ev.items()
                    }
                    if edge_criterion and edge_criterion in out["edge_variants"]:
                        out["selected_edge"] = {edge_criterion: out["edge_variants"][edge_criterion]}
            except Exception as e:
                out["edge_variants"] = f"error: {e}"
        # Report 3-level tilt bands (total width = top + sidewall, plus direct sidewall/sin(t) height) when tilted or requested
        st_row = json.loads(row["settings"] or "{}")
        tilt_rad = float((st_row.get("stage") or {}).get("tilt") or 0.0)
        if method == "tilt_width" or abs(tilt_rad) > 0.05:
            try:
                from ..pipeline.shapes import tilt_profile_bands
                tb = tilt_profile_bands(a, px, tilt_rad=tilt_rad if abs(tilt_rad) > 0.05 else None, phase=phase)
                if tb:
                    out["tilt_bands"] = {
                        "total_width_nm": round(tb["total_width_m"] * 1e9, 2),
                        "top_width_nm": round(tb["top_width_m"] * 1e9, 2),
                        "sidewall_band_nm": round(tb["sidewall_band_m"] * 1e9, 2),
                        "direct_height_nm": round(tb["direct_height_m"] * 1e9, 2) if tb["direct_height_m"] is not None else None,
                        "count": tb["count"],
                        "sidewall_side": tb["sidewall_side"],
                    }
            except Exception as e:
                out["tilt_bands"] = f"error: {e}"
        p = M.profile_stripes(a, px, phase, period_hint_m)
        out["averaged_profile"] = p and {"period_nm": round(p["period_m"] * 1e9, 2), "width_nm": round(p["width_m"] * 1e9, 2),
                                         "gap_nm": round(p["gap_m"] * 1e9, 2), "duty": round(p["duty"], 4), "periods": p["n"],
                                         "spread": round(p["spread"], 3)}
        eb = M.edge_blur_nm(a, px)
        if eb is not None:
            out["edge_blur"] = eb
        out["note"] = ("A real structure gives the same value in nm from different methods and at different magnifications; "
                       "noise gives values that change with the pixel size. Features under ~10 px are not trustworthy.")
        return out

    def _policies(self):
        from ..pipeline.executor import PolicyStore
        return PolicyStore(Path(self.store.folder) / "policies.json")

    def read_policy(self, challenge_id: str) -> dict:
        """The fast-executor policy for a challenge (defaults filled in), as Claude last wrote it."""
        from ..pipeline.executor import DEFAULT_POLICY
        pol = self._policies().get(challenge_id)
        return {"challenge": challenge_id, "policy": {**DEFAULT_POLICY, **pol}, "written_by_claude": bool(pol)}

    def edit_policy(self, challenge_id: str, patch_json: str, note: str) -> dict:
        """Claude writes (part of) the policy the fast executor runs in scored runs. Recorded as an agent step."""
        patch = json.loads(patch_json)
        if not isinstance(patch, dict):
            raise ValueError("patch_json must be a JSON object")
        out = self._policies().save(challenge_id, patch, author="claude")
        if self.run:
            self.store.add_step(self.run, "agent", "plan", "edit_policy", {"challenge": challenge_id, "patch": patch},
                                out, "ok", note[:300])
        return {"challenge": challenge_id, "saved": patch, "note": note}

    def _policy_locator(self, challenge_id: str):
        """Claude's eyes for the fast executor: box the target on a survey tile (one quick call, effort low)."""
        factory = getattr(self, "claude_factory", None)
        if factory is None:
            return None
        from . import eyes
        card = self.ledger.card(challenge_id) or {}
        atlas = self.ledger.atlas(card.get("specimen")) if card.get("specimen") else None
        _, ex = self.atlas_pictures(card.get("specimen")) if card.get("specimen") else ({}, None)
        client = factory()

        def locate(img, ro):
            out = eyes.box_target(client, img, ro["pixel"], card, atlas, ex, effort="low")
            self.store.add_step(self.run, "agent", "plan", "eyes_box", {"executor": True}, out,
                                "ok" if out.get("found") else "warn", (out.get("reason") or "")[:200])
            return out if out.get("found") else None      # is_target False = a context region holding the target
        return locate

    def run_policy(self, challenge_id: str, submit: bool = False) -> dict:
        """Run the fast deterministic executor with Claude's policy on the open run (sandbox or scored). It submits
        only when submit=True, the run is scored and the value is confident (both magnifications agree)."""
        from ..pipeline.executor import FastExecutor
        pol = self._policies().get(challenge_id)
        if not pol:
            return {"error": "no policy written for this challenge yet: learn it in the sandbox and edit_policy first"}
        with self._lock:
            run = self.store.one("SELECT * FROM runs WHERE id=?", self._need_run())
            scored = run["kind"] == "scored"
            ex = FastExecutor(self.session, pol, auto_submit=bool(submit), is_scored=scored,
                              locate_fn=self._policy_locator(challenge_id))
            try:
                ev = ex.run()
            except Exception as e:
                ev = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}", "trace": ex.trace}
        slim = {k: v for k, v in ev.items() if k != "trace"}
        slim["trace"] = [str(t)[:160] for t in (ev.get("trace") or [])][-25:]
        self.store.add_step(self.run, "code", "plan", "run_policy", {"challenge": challenge_id, "submit": submit},
                            {k: v for k, v in slim.items() if k != "trace"}, "ok" if ev.get("confident") else "warn",
                            f"fast executor: value {ev.get('value')}, confident {ev.get('confident')}, "
                            f"agreement {ev.get('agreement_pct')}%, {ev.get('wall_s')} s")
        return slim

    def submit_value(self, value: float, reason: str) -> dict:
        """Submit the answer on the open SCORED run (one attempt). Only after the operator has agreed in the chat."""
        with self._lock:
            run = self.store.one("SELECT * FROM runs WHERE id=?", self._need_run())
            if run["kind"] != "scored":
                return {"error": "not a scored run: in the sandbox report the value instead"}
            got = self.session.submit(value=float(value), _reason=reason)
        return {"submitted": float(value), "server": got}

    def _image(self, image_id):
        row = self.store.one("SELECT * FROM images WHERE id=?", image_id) if image_id else \
            self.store.one("SELECT * FROM images WHERE run=? ORDER BY created DESC LIMIT 1", self._need_run())
        if row is None:
            raise ValueError("no such picture")
        return cv2.imread(row["path"], cv2.IMREAD_UNCHANGED), row

    def _need_run(self) -> str:
        if not self.run:
            raise ValueError("start a sandbox or a challenge first")
        return self.run
