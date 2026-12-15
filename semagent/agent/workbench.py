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


class Workbench:
    def __init__(self, client, store: Store, on_event=None, segmenter: Segmenter | None = None):
        self.client, self.store = client, store
        self.book, self.memory = RecipeBook(store), Memory(store)
        self.ann = Annotations(store)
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
    def open_sandbox(self, specimen: str, seed: int, brief: str) -> dict:
        """Each operator may have one sandbox, so the previous one is closed first."""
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
        return self._attach(s, "sandbox", None, specimen, brief)

    def open_challenge(self, challenge_id: str) -> dict:
        self.challenge = self.read_challenge(challenge_id)
        s = self.client.start(challenge_id)
        return self._attach(s, "scored", challenge_id, self.challenge.get("specimen"), self.challenge["brief"])

    def _attach(self, s, kind: str, cid: str | None, specimen: str | None, brief: str) -> dict:
        self.run = self.store.start_run(kind, cid, specimen, brief, self.conversation)
        self.session = TrackedSession(s, self.store, self.run)
        self.tell("run", {"run": self.run, "kind": kind})
        return {"run": self.run, "kind": kind, "specimen": specimen, "brief": brief}

    # ---- planning ----
    def set_spec(self, spec: dict | None = None, reason: str = "") -> dict:
        """Claude's reading of the request, or the rules-based reading when none is given."""
        brief = self.store.one("SELECT brief FROM runs WHERE id=?", self._need_run())["brief"]
        got = read_brief(brief) if not spec else Spec(**{**read_brief(brief).to_dict(), **spec, "source": "agent"})
        self.spec = got
        self.store.update_run(self.run, spec=got.to_dict())
        self.store.add_step(self.run, "agent" if spec else "code", "plan", "spec", spec, got.to_dict(), "ok", reason or "read the request")
        return got.to_dict()

    def recall(self) -> dict:
        r = self.store.one("SELECT * FROM runs WHERE id=?", self._need_run())
        key = f"{self.spec.quantity}:{self.spec.feature}"
        rid, why = self.book.choose(self.spec.quantity, self.spec.feature, r["specimen"])
        return {"recipe": rid, "recipe_why": why, "recipe_body": self.book.body(rid) if rid else DEFAULT,
                "episodes": self.memory.recall(key, r["specimen"], r["brief"]), "lessons": self.memory.lessons(key)}

    # ---- doing ----
    def measure(self, changes: dict | None = None, submit: bool = False, reason: str = "", auto_finish: bool = False,
                roi: str | None = None, actor: str = "code") -> dict:
        """Run the pipeline with the best recipe plus `changes`. Submits only on a scored run when asked and sure.
        With roi (an annotation ID), go to that region first and measure only inside it."""
        with self._lock:
            run = self._need_run()
            if self.spec is None:
                self.set_spec()
            r = self.store.one("SELECT * FROM runs WHERE id=?", run)
            base_id, _ = self.book.choose(self.spec.quantity, self.spec.feature, r["specimen"])
            body = validate(_merge(self.book.body(base_id) if base_id else DEFAULT, changes or {}))
            body.pop("specimen", None)
            rec = self.book.propose(self.spec.quantity, self.spec.feature, body, "agent" if changes else "default", r["specimen"], base_id)
            self.store.update_run(run, recipe=rec)
            self.store.add_step(run, "agent" if changes else "code", "plan", "recipe", changes, {"recipe": rec}, "ok",
                                reason or "use the best recipe for this task")
            tol = (self.challenge or {}).get("answer_format", {}).get("tolerance")
            t0 = time.time()
            roi_m, arrival = None, None
            if roi:
                arrival = self.go_to_roi(roi, 0.6, "measure inside the chosen region", actor)
                roi_m = tuple(arrival["size_m"])
                off = arrival["offset_m"]
            out = Runner(self.session, self.store, run, self.spec, body, tol,
                         submit and r["kind"] == "scored").go(roi_m, off if roi else (0.0, 0.0))
            used = self.session.state().get("run", {}).get("time_used")
            result = {"value": out.value, "confident": out.confident, "submitted": out.submitted, "reason": out.reason,
                      "wall_s": round(time.time() - t0, 1), "time_used": used, "recipe": rec}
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

    def finish(self, outcome: str, value: float | None = None, failure: str | None = None) -> dict:
        """Close the run's record: outcome, recipe statistics, and an episode for later recall."""
        run = self._need_run()
        r = self.store.one("SELECT * FROM runs WHERE id=?", run)
        st = (self.session.state() if self.session else {}).get("run", {})
        self.store.update_run(run, outcome=outcome, status="done", value=value, failure=failure,
                              time_used=st.get("time_used"), ended=time.time())
        if r["recipe"]:
            self.book.record(r["recipe"], run, outcome == "success", None, st.get("time_used"), r["kind"])
        eid = self.memory.write_episode(run)
        self.tell("finished", {"run": run, "outcome": outcome})
        return {"episode": eid}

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
        got = self.seg.segment(img, row["path"], row["sha"], box, pts or None, prefer)
        mask = got["mask"]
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
            plan = roiplan.plan_view(a["bbox"], W, H, row["pixel"], st["stage"], fill)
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
                s.set(stageX=ro["stage"]["x"] - off[0] * ro["pixel"], stageY=ro["stage"]["y"] - off[1] * ro["pixel"],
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

    # ---- looking ----
    def steps(self, only_problems: bool = False, last: int = 30) -> list[dict]:
        out = self.store.steps(self._need_run(), only_problems)[-last:]
        return [{k: s[k] for k in ("id", "seq", "actor", "name", "status", "reason", "input", "output", "image")} for s in out]

    def candidates(self, image_id: str | None = None) -> list[dict]:
        img, _ = self._image(image_id)
        return regions(img)[:8]

    def look(self, image_id: str | None = None, box: list[int] | None = None, size: int = 512,
             show_annotations: bool = False) -> tuple[dict, str]:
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
