"""Runs one measurement from a recipe: set up, find, focus, zoom, measure, check, and submit only if sure.

Every phase writes a step with its reason, so the console and Claude can see why each thing was done.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from ..store.db import Store
from ..twin.tracked import TrackedSession
from ..annotate import roi as roiplan
from . import actions as act
from . import motion
from . import parts as partsmod
from . import reference as refmatch
from .imaging import box_blur, focus_sweep, is_full_resolution, register_and_average, set_contrast
from .measure import Result, measure, repeat_size
from .spec import Spec

MAX_MAG = 300000
MIN_REPEATS = 6          # a repeat is trusted only when it shows this many times across the view
MIN_FEATURE_PX = 8       # below this, two magnifications can agree on a wrong number: never sure
GOOD_FEATURE_PX = 50     # zoom so one feature (e.g. a finger) spans about this many pixels
LOW_FEATURE_PX = 30      # below this the measuring picture is zoomed in before measuring
VIEW_REPEATS = 10        # zoom so about this many repeats stay in view: a repeat estimated at half its true size
                         # (fingers and gaps counted separately) still leaves about 5 real ones


@dataclass
class Outcome:
    value: float | None
    confident: bool
    submitted: dict | None
    reason: str


class Runner:
    def __init__(self, session: TrackedSession, store: Store, run: str, spec: Spec, recipe: dict, tolerance: float | None,
                 submit: bool = True, refs: list | None = None, mark=None, outline=None, outline_box=None, ref_masks=None):
        """refs: [(reference row, reference crop)] taught examples to search for first.
        mark(image_id, box, label, note) -> annotation id: draws what the search found, for the record."""
        self.s, self.store, self.run, self.spec, self.r = session, store, run, spec, recipe
        self.tol = tolerance if tolerance else 0.05
        self.submit_allowed = submit
        self.excluded = []                      # [(lo, hi)] answers the server has already judged wrong
        self.refs, self.mark, self.outline = refs or [], mark, outline   # outline(image_id, x, y, label) -> (mask, score)
        self.outline_box, self.ref_masks = outline_box, ref_masks or {}  # SAM from a box; each reference's taught outline
        self.used_ref: str | None = None
        self.roi_m, self.roi_off = None, (0.0, 0.0)
        from . import imaging
        imaging.FRAME["mode"] = recipe.get("focus", {}).get("frame", "small")

    SEARCH_RESERVE = 80      # a search never spends these: the agent needs them to recover, measure and check

    def left(self) -> int:
        """Writes still allowed in this run (a large number when there is no limit)."""
        lim = getattr(self.s, "write_limit", None)
        return 10 ** 6 if lim is None else lim - getattr(self.s, "writes", 0)

    def note(self, name: str, reason: str, out=None, status: str = "ok"):
        self.store.add_step(self.run, "code", "phase", name, None, out, status, reason, (self.s.last_readouts or {}).get("t"))

    def go(self, roi_m: tuple[float, float] | None = None, roi_offset_m: tuple[float, float] = (0.0, 0.0)) -> Outcome:
        """roi_m: size [m] of a region of interest in view, its centre roi_offset_m [m] from the middle (what the
        arrival check measured). Then finding is skipped and only that region is measured, at both magnifications."""
        self.roi_m, self.roi_off = roi_m, roi_offset_m
        try:
            if roi_m is None and self.r["search"].get("mode") == "agent":
                self.prepare()
                self.s.acquire("survey", _reason="survey picture for the agent to choose the region")
                self.note("handoff", "agent-first: instrument corrected; the agent chooses the region on the survey picture",
                          {"writes_left": self.left()})
                return Outcome(None, False, None, "agent_first")
            if roi_m is None:
                self.prepare()
                if not (self.refs and self.find_by_reference()):
                    if self.refs and self.r["search"].get("after_reference", "handoff") == "handoff":
                        # Path 2 is faster and cheaper than a blind search: hand over to the agent with writes intact.
                        self.note("reference", "taught reference not found: handing over to the agent (box the structure "
                                  "on the survey picture) instead of a blind search", {"writes_left": self.left()}, "warn")
                        return Outcome(None, False, None, "the taught reference was not found")
                    if self.refs:
                        self.note("reference", "no taught reference was found: falling back to the general search", None, "warn")
                    self.find()
                elif self.uses_parts():
                    self.zoom_for_parts()
                else:
                    self.zoom_inside_roi()
            else:
                self.note("roi", f"measure only inside the region of interest, {roi_m[0] * 1e6:.3g} × {roi_m[1] * 1e6:.3g} µm, "
                          "already centred and focused", {"size_m": list(roi_m)})
                self.zoom_inside_roi()
            res = self.measure_here()
            # (pitch is read over many periods, so a small period is fine; and a reading under 4 px is noise, never a
            # reason to zoom tens of times)
            if (res is not None and 4 <= res.value / res.pixel < LOW_FEATURE_PX and self.left() > 40
                    and not self.uses_parts() and self.spec.quantity != "pitch"):
                ro = self.s.readouts()
                f = self.r["focus"]
                new = float(min(ro["mag"] * min(GOOD_FEATURE_PX / (res.value / res.pixel), 4.0), MAX_MAG))
                self.s.set(mag=new, _reason=f"features only {res.value / res.pixel:.1f} px wide: zoom in before measuring")
                focus_sweep(self.s, ro["focus"], max(f["fine_step"] * 300 / new * 10, 2e-7), f.get("fine_n", 5), f["rsize"])
                res = self.measure_here("measure")
            if (res is None or res.count < self.r["measure"]["features_min"]) and self.left() > 40 and not self.uses_parts():
                ro = self.s.readouts()
                f = self.r["focus"]
                why = "nothing measurable" if res is None else f"only {res.count} features measured"
                self.s.set(mag=ro["mag"] / 2, _reason=f"{why}: zoom out by 2 to bring more features into view")
                focus_sweep(self.s, ro["focus"], max(f["fine_step"] * 300 / (ro["mag"] / 2) * 10, 2e-7), f.get("fine_n", 5), f["rsize"])
                res = self.measure_here("measure")
            if (self.spec.quantity == "gap" and self.uses_parts() and res is not None
                    and self.r.get("parts", {}).get("gap_close", True) and getattr(self, "parts_layout", None)):
                close = self.gap_close(res)
                if close is not None:
                    res = close
            if res is None:
                self.note("measure", "nothing measurable in view", status="error")
                return Outcome(None, False, None, "nothing measurable was found")
            value, sure, why = self.check(res)
            if getattr(self, "gap_mode", False) and getattr(self, "wide_gap", None):
                off = abs(value - self.wide_gap) / self.wide_gap
                if off > 0.15:
                    sure, why = False, (f"close-view gap {value * 1e6:.3f} um is {off:.0%} from the wide-view estimate "
                                        f"{self.wide_gap * 1e6:.3f} um: the close view may not show the comb gaps")
            if self.spec.radius:
                value /= 2
            self.note("decide", why, {"value": value, "confident": sure, "writes_used": getattr(self.s, "writes", None)},
                      "ok" if sure else "warn")
            if not sure or not self.submit_allowed:
                return Outcome(value, sure, None, why)
            bad = next(((lo, hi) for lo, hi in self.excluded if lo <= value <= hi), None)
            if bad:
                why2 = (f"{value:.4g} lies in {bad[0]:.4g}-{bad[1]:.4g}, a range an earlier wrong answer on this challenge "
                        "already ruled out: not submitted")
                self.note("decide", why2, {"value": value, "excluded": list(bad)}, "warn")
                return Outcome(value, False, None, why2)
            got = self.s.submit(value=value, _reason="the checks agree")
            return Outcome(value, True, got, got.get("reason", ""))
        except Exception as e:
            from ..twin.tracked import BudgetLow
            if isinstance(e, BudgetLow):
                self.note("stopped", f"{e}: no answer without both checks", status="error")
                return Outcome(None, False, None, str(e))
            self.note("stopped", f"{type(e).__name__}: {e}", status="error")
            raise

    # ---- phases ----
    def prepare(self):
        ro = self.s.readouts()
        if ro.get("vacuum") not in ("vac", None):
            self.s.act("pump", _reason="chamber not pumped")
            self.s.wait(30)
        if ro.get("beam") is False:
            self.s.act("beamOn", _reason="beam off")
        p = self.r.get("prepare", {})
        ctrl = self.s.get()
        wd = float((ro.get("stage") or {}).get("wd", 0.01))
        self.wd = wd

        # 1-write batched init: set res, voltage, detector, spot, dwell, mag, geometry, and initial focus near wd - 90 um
        setup = {k: v for k, v in self.r["setup"].items() if k in ("hv", "spot", "dwell", "detector", "contrast", "brightness")}
        init_vals: dict = {
            **setup,
            "res": self.r["setup"].get("res", "1024x768"),
            "mag": self.r["search"]["survey_mag"],
            "reduced": False,
            "tvScan": False,
            "focus": float(np.clip(wd - 90e-6, 0.002, 0.03)),
        }
        if p.get("level"):
            init_vals["tilt"] = 0.0
        if p.get("beam_shift", True):
            init_vals["bsX"] = 0.0
            init_vals["bsY"] = 0.0
        if p.get("unrotate", True):
            if "rot" in ctrl:
                init_vals["rot"] = 0.0
                init_vals["srot"] = 0.0
            else:
                rot = float((ro.get("stage") or {}).get("rot") or 0.0)
                rot = (rot + math.pi) % (2 * math.pi) - math.pi
                if abs(rot) >= 0.005:
                    init_vals["srot"] = float(np.clip(-rot, -math.pi, math.pi))
        # Filter to controls supported by this instrument/session
        init_vals = {k: v for k, v in init_vals.items() if k in ctrl}
        if init_vals:
            self.s.set(**init_vals, _reason="batched 1-write init (full res, optics, geometry, focus near WD)")
            self.note("init", f"batched init ({len(init_vals)} controls in 1 write)", {"keys": sorted(init_vals)})

        if p.get("align_gun"):
            got = act.align_gun(self.s)
            self.note("align_gun", f"gun transmission {got['before']} -> {got['after']}", got,
                      "ok" if got["after"] >= 0.5 else "warn")
        self.gun_ok("after batched init")
        if p.get("contrast", True):
            set_contrast(self.s)
        f = self.r["focus"]
        if f.get("method", "sweep") != "none":
            self.focus = focus_sweep(self.s, wd - 90e-6, min(f["coarse_step"], 6e-5), min(f["n"], 5),
                                     f["rsize"], max_offset=200e-6)
        else:
            self.focus = float(self.s.readouts().get("focus", wd - 90e-6))
        self.note("prepare", f"coarse focus at {self.focus * 1e3:.3f} mm (wd {wd * 1e3:.3f} mm)")
        if p.get("calibrate_motion", False) and motion.rotated(self.s.readouts()):
            got = motion.calibrate(self.s)
            self.note("calibrate_motion", f"stage is rotated: picture-to-stage map {got['used']}"
                      + (f", rotation {got['rotation_deg']} deg" if got["ok"] else ""), got, "ok" if got["ok"] else "warn")

    def find(self):
        """Centre the most structured place and zoom until the repeat of the feature is clear and big enough.

        A repeat is trusted only when it shows at least 6 times across the view and spans at least 6 pixels:
        at low magnification the strongest pattern is often the patterned area itself, not its features.
        """
        mag = float(self.r["search"]["survey_mag"])
        for _ in range(10):
            if self.left() < self.SEARCH_RESERVE:
                self.note("found", f"search stopped: {self.left()} writes left are kept for recovering and measuring", None, "warn")
                break
            img, ro = self.s.acquire("survey", _reason=f"look for the {self.spec.feature} at {mag:.0f}x")
            u, v, filled = structured_place(img)
            px, hfw = ro["pixel"], ro["hfw"]
            if filled < 0.9:
                ddx, ddy = motion.to_stage(self.s, u - 512, v - 384, px)
                self.s.set(stageX=ro["stage"]["x"] + ddx, stageY=ro["stage"]["y"] + ddy,
                           _reason=f"centre the structure ({filled:.0%} of the view)")
            rep = repeat_size(img, px) if filled > 0.6 else None
            clear = rep is not None and rep < hfw / MIN_REPEATS and rep / px > 6
            if clear:
                target = self.target_mag(rep)
                if target <= mag * 1.25:
                    self.note("found", f"the {self.spec.feature}s repeat every {rep * 1e6:.3g} µm, {rep / px:.0f} px",
                              {"repeat_m": rep, "mag": mag})
                    break
                new = min(target, mag * 8, MAX_MAG)
            else:
                new = min(mag * 4, MAX_MAG)
            if new <= mag:
                self.note("found", "highest magnification reached", {"mag": mag}, "warn")
                break
            mag = new
            self.s.set(mag=mag, _reason="zoom in: " + ("towards the measuring magnification" if clear else "no clear repeat yet"))
            f = self.r["focus"]
            self.focus = focus_sweep(self.s, self.focus, max(f["fine_step"] * 300 / mag * 10, 2e-7), f.get("fine_n", 5), f["rsize"])

    def find_by_reference(self) -> bool:
        """Look for a taught reference at the survey magnification, go to the best match, confirm it, and make it
        the region to measure in. Zooms in when the references are still too small to match."""
        mag = float(self.r["search"]["survey_mag"])
        f = self.r["focus"]
        rings = int(self.r["search"].get("spiral_rings", 1))
        role = lambda r: (json.loads(r["place"]).get("role") if r.get("place") else None) or "search"
        search = [(r, i) for r, i in self.refs if role(r) == "search"] or [(r, i) for r, i in self.refs if role(r) == "detail"]
        details = [(r, i) for r, i in self.refs if role(r) == "detail"]
        negatives = [(r, i) for r, i in self.refs if role(r) == "negative"]
        self._rejected = []                       # (stage x, stage y, box) of places proved wrong
        for _ in range(6 + (2 * rings + 1) ** 2):
            if self.left() < self.SEARCH_RESERVE:
                self.note("reference", f"search stopped: {self.left()} writes left are kept for recovering and measuring", None, "warn")
                return False
            img, ro = self.s.acquire("survey", _reason=f"look for the taught {self.spec.feature} at {mag:.0f}x")
            px, H, W = ro["pixel"], img.shape[0], img.shape[1]
            img = self._mask_rejected(img, ro)
            best, too_small = None, True
            look = act.assess(img, px)
            off = look["line_deg"] - min((0, 90, -90), key=lambda t: abs(look["line_deg"] - t))
            angles = (0.0, off, -off) if look["line_strength"] > 0.05 and abs(off) > 0.7 else (0.0,)
            for ref, rimg in search:
                m = refmatch.match(img, px, rimg, ref["pixel"], angles)
                if m["status"] != "out_of_range" or (ref["pixel"] / px) * min(rimg.shape[:2]) > refmatch.MIN_SIDE:
                    too_small = False
                self.note("reference", f"{ref['id']}: {m['why']}",
                          {"ref": ref["id"], **{k: m.get(k) for k in ("status", "score", "second", "scale", "angle", "box")}},
                          "ok" if m["status"] in ("found", "ambiguous") else "warn")
                if m["status"] in ("found", "ambiguous") and (best is None or m["score"] > best[1]["score"]):
                    best = (ref, m)
            if best is None and not too_small and not getattr(self, "_spiral", None):
                self._spiral = act.spiral_offsets(int(self.r["search"].get("spiral_rings", 1)))
                next(self._spiral)                    # the start is where we are
                self._spiral_home = (ro["stage"]["x"], ro["stage"]["y"], ro["hfw"])
            if best is None and getattr(self, "_spiral", None) is not None:
                nxt = next(self._spiral, None)
                if nxt is not None:
                    x0, y0, hfw = self._spiral_home
                    step = 0.8 * hfw
                    self.s.set(stageX=float(np.clip(x0 + nxt[0] * step, -6e-4, 6e-4)), stageY=float(np.clip(y0 + nxt[1] * step, -6e-4, 6e-4)),
                               _reason=f"search the next field ({nxt[0]}, {nxt[1]}): nothing taught is in view")
                    continue
                self._spiral = None
                return False
            if best is None:
                if too_small and mag * 4 <= MAX_MAG:
                    mag *= 4
                    self.s.set(mag=mag, _reason="zoom in: the taught reference is still too small to recognise")
                    self.focus = focus_sweep(self.s, self.focus, max(f["fine_step"] * 300 / mag * 10, 2e-7), f.get("fine_n", 5), f["rsize"])
                    continue
                return False
            ref, m = best
            # a place that looks more like a taught "not this" example is rejected without moving (no writes)
            neg = self._negative_score(img, px, m["box"], negatives)
            if neg is not None and neg[1] >= m["score"]:
                self.note("reference", f"match at {[round(v) for v in m['box']]} looks more like negative example {neg[0]} "
                          f"({neg[1]:.2f} vs {m['score']:.2f}): rejected", {"negative": neg[0]}, "warn")
                self._rejected.append((ro["stage"]["x"], ro["stage"]["y"], m["box"]))
                continue
            if self.mark:
                self.mark(self.s.last_image, m["box"], self.spec.feature,
                          f"matched reference {ref['id']} ({m['score']:.2f})")
            survey_place = (ro["stage"]["x"], ro["stage"]["y"], mag, m["box"])
            sub = self._detail_box(ref, m["box"], details, px)
            if sub is not None:
                # the measured detail sits at a known place inside the found structure (e.g. teeth at the taper's end)
                d_ref, dbox = sub
                self.note("reference", f"detail {d_ref['id']} sits at {[round(v) for v in dbox]} inside the found structure: "
                          "going there", {"detail_box": dbox})
                m = {**m, "box": dbox}
            plan = roiplan.plan_view(m["box"], W, H, px, ro["stage"], 0.6, self.s)
            self.s.set(stageX=plan["stageX"], stageY=plan["stageY"], _reason=f"centre the match of reference {ref['id']}")
            while abs(mag - plan["mag"]) > 0.01 * plan["mag"]:
                mag = min(plan["mag"], mag * 8) if plan["mag"] > mag else plan["mag"]
                self.s.set(mag=mag, _reason="zoom towards the matched structure")
                self.focus = focus_sweep(self.s, self.focus, max(f["fine_step"] * 300 / mag * 10, 2e-7), f.get("fine_n", 5), f["rsize"])
            img, ro = self.s.acquire("roi", _reason="confirm the matched structure close up")
            px, H, W = ro["pixel"], img.shape[0], img.shape[1]
            m2 = refmatch.match(img, px, self.refs[[r["id"] for r, _ in self.refs].index(ref["id"])][1], ref["pixel"],
                                (m.get("angle", 0.0),) if not m.get("angle") else (m["angle"], 0.0, -m["angle"]))
            if m2["status"] in ("found", "ambiguous"):
                du, dv = m2["u"] - W / 2, m2["v"] - H / 2
                if np.hypot(du, dv) > 0.03 * W:
                    ddx, ddy = motion.to_stage(self.s, du, dv, px)
                    self.s.set(stageX=ro["stage"]["x"] + ddx, stageY=ro["stage"]["y"] + ddy,
                               _reason=f"correct the remaining offset of {np.hypot(du, dv):.0f} px")
                    du = dv = 0.0
                self.roi_m = (m2["box"][2] * px, m2["box"][3] * px)
                self.roi_off = (du * px, dv * px)
                why, status = f"arrival confirmed: {m2['why']}", "ok"
            else:
                self.roi_m = tuple(plan["size_m"])
                self.roi_off = (0.0, 0.0)
                why, status = f"arrival not confirmed ({m2['why']}): measuring the planned region", "warn"
            if self.mark:
                bw, bh = self.roi_m[0] / px, self.roi_m[1] / px
                self.mark(self.s.last_image, [W / 2 + self.roi_off[0] / px - bw / 2, H / 2 + self.roi_off[1] / px - bh / 2, bw, bh],
                          self.spec.feature, why)
            self.arrival_check(ref, m2)
            if details and not self.confirm_detail(details):
                sx, sy, smag, sbox = survey_place
                self._rejected.append((sx, sy, sbox))
                self.s.set(stageX=sx, stageY=sy, mag=smag, _reason="the close-up did not show the taught detail: back to "
                           "the survey to try the next candidate")
                mag = smag
                continue
            if self.r.get("prepare", {}).get("straighten"):
                self._straighten("at the structure")
            self.used_ref = ref["id"]
            self.note("found", why, {"ref": ref["id"], "score": m2.get("score"), "size_m": list(self.roi_m), "mag": mag}, status)
            return True
        return False

    def _mask_rejected(self, img, ro):
        """Blank places already proved wrong (same stage position), so the search finds the next candidate."""
        out = None
        for sx, sy, box in getattr(self, "_rejected", []):
            if abs(sx - ro["stage"]["x"]) < 2 * ro["pixel"] and abs(sy - ro["stage"]["y"]) < 2 * ro["pixel"]:
                out = img.copy() if out is None else out
                x, y, w, h = (int(round(v)) for v in box)
                out[max(0, y):y + h, max(0, x):x + w] = int(np.median(img))
        return img if out is None else out

    def _negative_score(self, img, px, box, negatives):
        """Best match of any negative example in the neighbourhood of `box` (ref id, score), or None."""
        if not negatives:
            return None
        x, y, w, h = box
        H, W = img.shape[:2]
        x0, y0 = max(0, int(x - 0.5 * w)), max(0, int(y - 0.5 * h))
        crop = img[y0:min(H, int(y + 1.5 * h)), x0:min(W, int(x + 1.5 * w))]
        best = None
        for r, rimg in negatives:
            m = refmatch.match(crop, px, rimg, r["pixel"])
            if m.get("score") is not None and (best is None or m["score"] > best[1]):
                best = (r["id"], float(m["score"]))
        return best

    def _detail_box(self, search_ref, box, details, px):
        """Where a close-up reference sits inside a found search structure, from where both were taught (same picture
        orientation after unrotating). Returns (detail ref, [x, y, w, h] in the current picture) or None."""
        sp = json.loads(search_ref["place"]) if search_ref.get("place") else {}
        if not sp.get("stageX") is not None:
            pass
        for d, _ in details:
            dp = json.loads(d["place"]) if d.get("place") else {}
            if sp.get("stageX") is None or dp.get("stageX") is None or sp.get("seed") != dp.get("seed"):
                continue
            ssize = json.loads(search_ref["size_m"]); dsize = json.loads(d["size_m"])
            # picture offset of the detail centre from the search-box centre, as a fraction of the search box
            fx = -(dp["stageX"] - sp["stageX"]) / ssize[0]
            fy = -(dp["stageY"] - sp["stageY"]) / ssize[1]
            if abs(fx) > 0.75 or abs(fy) > 0.75:          # not inside the structure: the two were taught apart
                continue
            x, y, w, h = box
            cx, cy = x + w * (0.5 + fx), y + h * (0.5 + fy)
            k = w / (ssize[0] / px) if ssize[0] else 1.0    # the match's scale (specimens vary a little)
            dw, dh = dsize[0] / px * k, dsize[1] / px * k
            return d, [cx - dw / 2, cy - dh / 2, dw, dh]
        return None

    def confirm_detail(self, details) -> bool:
        """Zoom (if needed) to the magnification a close-up reference was taught at and check that it is there."""
        for r, rimg in details:
            place = json.loads(r["place"]) if r.get("place") else {}
            want = float(place.get("mag") or 0)
            ro = self.s.readouts()
            if want and want > ro["mag"] * 1.3 and self.left() > self.SEARCH_RESERVE // 2:
                self.s.set(mag=want, _reason=f"zoom to where the close-up reference {r['id']} was taught ({want:.0f}x)")
                f = self.r["focus"]
                self.focus = focus_sweep(self.s, self.s.readouts()["focus"], max(f["fine_step"] * 300 / want * 10, 2e-7),
                                         f.get("fine_n", 5), f["rsize"])
            img, ro = self.s.acquire("detail", _reason=f"close-up to confirm the detail of {r['id']}")
            m = refmatch.match(img, ro["pixel"], rimg, r["pixel"], (0.0,))
            ok = m["status"] in ("found", "ambiguous")
            self.note("detail_check", f"close-up reference {r['id']}: {m.get('why', m['status'])}",
                      {"ref": r["id"], "score": m.get("score"), "status": m["status"]}, "ok" if ok else "warn")
            if ok:
                return True
        return False

    def arrival_check(self, ref: dict, m2: dict):
        """SAM outlines the structure found at arrival and compares its shape with the outline taught with the reference
        (both scaled to a common box). Similar shapes confirm the right structure; a low score is a warning the agent sees."""
        if not self.outline_box or m2.get("status") not in ("found", "ambiguous") or not m2.get("box"):
            return
        got = self.outline_box(self.s.last_image, m2["box"], self.spec.feature)
        if not got:
            return
        mask, score, aid = got
        x, y, w, h = (int(round(v)) for v in m2["box"])
        found = mask[max(0, y):y + h, max(0, x):x + w]
        taught = self.ref_masks.get(ref["id"])
        if taught is None or found.size == 0 or taught.size == 0:
            self.note("arrival_check", f"SAM outlined the found structure (score {score}); no taught outline to compare",
                      {"sam_score": score, "outline": aid})
            return
        import cv2
        a = cv2.resize(found.astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST).astype(bool)
        b = cv2.resize(taught.astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST).astype(bool)
        iou = float((a & b).sum() / max((a | b).sum(), 1))
        ok = iou >= 0.6
        self.arrival_shape = iou
        self.note("arrival_check", f"found structure outline vs taught outline: shape overlap {iou:.2f} "
                  f"({'same structure' if ok else 'different shape: check that this is the taught structure'})",
                  {"shape_iou": round(iou, 3), "sam_score": score, "outline": aid}, "ok" if ok else "warn")

    def _straighten(self, where: str):
        got = act.straighten(self.s)
        self.note("straighten", (f"scan turned {got['turned_deg']}°: lines {got['off_axis_before']}° -> {got['off_axis_after']}° off axis"
                                 if got["changed"] else f"rotation kept: {got.get('why')}") + f" ({where})", got)

    def zoom_inside_roi(self):
        """The region says where; the recipe says how closely. Zoom on the region's centre until features are big enough."""
        img, ro = self.s.acquire("roi", _reason="look inside the region to choose the measuring magnification")
        crop = roi_crop(img, ro["pixel"], self.roi_m, self.roi_off)
        remembered = next((json.loads(r["place"]).get("measure_mag") for r, _ in self.refs
                           if r["id"] == self.used_ref and r.get("place")), None) if self.used_ref else None
        rep, how = self.stripe_repeat(crop, ro["pixel"])
        if self.spec.quantity in ("pitch", "duty"):  # for pitch, the pitch measurement itself is the best repeat estimate
            from .measure import stripe_pitch
            got = stripe_pitch(crop, ro["pixel"], self.spec.phase or "bright")
            if got is not None and got.count >= 5:
                rep, how = got.value, f"pitch measured on the region picture ({got.count} periods, {got.method})"
        width_px = self.stripe_width_px(crop)
        if rep is not None and width_px:
            self.note("structure", f"{how}: regular stripes, each about {width_px:.1f} px wide, every {rep / ro['pixel']:.1f} px",
                      {"stripe_width_px": round(width_px, 1), "repeat_px": round(rep / ro["pixel"], 1)})
        elif self.used_ref is None:
            self.note("structure", "no regular stripes in the region: it may not hold the measured feature", None, "warn")
        if rep is None:
            rep, how = repeat_size(crop, ro["pixel"]), "frequency estimate"
        self.note("repeat", f"features repeat every {rep / ro['pixel']:.1f} px ({how})" if rep else "no repeat found",
                  {"repeat_m": rep, "how": how})
        if not rep or rep / ro["pixel"] < 2:
            self.note("zoom", "no clear repeat inside the region: measuring at this magnification", None, "warn")
            return
        target = self.target_mag(rep)
        if self.spec.quantity in ("pitch", "duty") and rep and not remembered:
            # pitch is centre to centre: many periods matter more than wide features. Keep >= 15 periods in view
            # with >= 12 px each; zoom only if a period is under 12 px.
            per_px = rep / ro["pixel"]
            target = ro["mag"] * (8.0 / per_px) if per_px < 8 else ro["mag"]   # the pattern period needs >= 8 px
            target = float(min(target, 0.127 / (15 * rep), MAX_MAG))
            self.note("zoom", f"pitch: a period spans {per_px:.1f} px; keep >= 15 periods of >= 8 px in view (target {target:.0f}x)",
                      {"target": target, "period_px": round(per_px, 1)})
            width_px = None
        if width_px and not remembered:
            # zoom from the feature itself: one feature about GOOD_FEATURE_PX wide, at least 4 repeats still in view
            by_width = ro["mag"] * GOOD_FEATURE_PX / width_px
            keep4 = 0.127 / (4.5 * rep)
            target = float(min(by_width, keep4, MAX_MAG))
            self.note("zoom", f"features are {width_px:.1f} px wide: zoom to about {target:.0f}x so each spans ~{GOOD_FEATURE_PX} px",
                      {"target": target})
        floor = self.r["measure"].get("min_mag")
        if remembered:
            self.note("zoom", f"memory: this reference last measured confidently at {remembered:.0f}x "
                      f"(the picture suggests {target:.0f}x); using memory", {"remembered": remembered, "estimate": target})
            target = float(remembered)
        if floor and target < floor:                # the learned minimum always wins (applied last)
            self.note("zoom", f"imaging memory: this specimen's feature needs at least {floor:.0f}x", {"min_mag": floor})
            target = float(floor)
        confirmed = how.startswith("pitch measured") or how.startswith("regular") or bool(remembered) or \
            bool(floor and target <= float(floor) * 1.01)          # going to the learned minimum is not a guess
        if not confirmed and target > ro["mag"] * 8:
            self.note("zoom", f"repeat only estimated ({how}): zoom capped at 8x ({ro['mag'] * 8:.0f}x instead of "
                      f"{target:.0f}x) until a pattern is confirmed", {"wanted": target}, "warn")
            target = float(ro["mag"] * 8)
        if target <= ro["mag"] * 1.25:
            self._stigmate()
            return
        f = self.r["focus"]
        mag, focus = ro["mag"], ro["focus"]
        while mag < target * 0.99:
            mag = min(target, mag * 8)
            self.s.set(mag=mag, _reason=f"zoom on the region's centre: features repeat every {rep / ro['pixel']:.0f} px, too small to measure")
            focus = focus_sweep(self.s, focus, max(f["fine_step"] * 300 / mag * 10, 2e-7), f.get("fine_n", 5), f["rsize"])
        self._stigmate()

    def _stigmate(self):
        if not self.r.get("prepare", {}).get("stigmate"):
            return
        if self.left() < 45:                  # optional: keep the writes for measuring and the check
            self.note("stigmate", f"skipped: only {self.left()} writes left", None, "warn")
            return
        got = act.stigmate(self.s)
        self.note("stigmate", f"stigmators set to {got['stigX']}, {got['stigY']} (sharpness gain {got['stigX_gain']}, {got['stigY_gain']})", got)
        f = self.r["focus"]
        mag = self.s.readouts()["mag"]
        focus_sweep(self.s, self.s.readouts()["focus"], max(f["fine_step"] * 300 / mag * 5, 1e-7), f.get("fine_n", 5), f["rsize"])

    def uses_parts(self) -> bool:
        """Pitch and gap between interleaved parts (or a width of one set) are measured part by part."""
        # interleaved sets (e.g. moving and fixed MEMS fingers) only when the request names one; plain pitch otherwise
        return bool(getattr(self, "roi_m", None)) and bool(self.spec.group) and not getattr(self, "gap_mode", False)

    def zoom_for_parts(self):
        """Zoom so the structure's length fills most of the view: both ends of every stripe stay visible."""
        ro = self.s.readouts()
        fill = float(self.r.get("parts", {}).get("fill", 0.8))
        target = float(min(0.127 * fill / self.roi_m[0], MAX_MAG))
        f = self.r["focus"]
        mag, focus = ro["mag"], ro["focus"]
        while abs(mag - target) > 0.02 * target:
            mag = min(target, mag * 8) if target > mag else target
            self.s.set(mag=mag, _reason=f"zoom so the structure fills {fill:.0%} of the view: every part's ends stay visible")
            focus = focus_sweep(self.s, focus, max(f["fine_step"] * 300 / mag * 10, 2e-7), f.get("fine_n", 5), f["rsize"])
        self._stigmate()

    def measure_parts(self, img, ro, label: str):
        """Find the stripes in the region, outline each (SAM when available), group them by the side they are
        attached to, choose the group the request names, and measure between parts with edge positions."""
        px = ro["pixel"]
        H, W = img.shape[:2]
        bw, bh = self.roi_m[0] / px, self.roi_m[1] / px
        cx, cy = W / 2 + self.roi_off[0] / px, H / 2 + self.roi_off[1] / px
        box = [max(0.0, cx - bw / 2), max(0.0, cy - bh / 2), min(bw, W), min(bh, H)]
        stripes = partsmod.stripe_rows(img, box, self.spec.phase if self.spec.quantity != "gap" else "bright")
        image_id = self.s.last_image
        seg = (lambda x, y: self.outline(image_id, x, y, self.spec.feature)) if self.outline else None
        lab = partsmod.attachment(img, box, stripes, seg)
        perf = {side: partsmod.perforation(img, box, side) for side in ("left", "right")}
        rule = self.spec.group or self.r.get("parts", {}).get("group") or "moving"
        moving = max(perf, key=perf.get)
        strong = perf[moving] >= 10 and perf[moving] >= 2 * min(perf.values())
        if strong:
            self.moving_side = moving
        elif getattr(self, "moving_side", None):
            moving = self.moving_side                 # weak evidence here: keep the side decided on a clearer picture
        group = moving if rule == "moving" else {"left": "right", "right": "left"}[moving]
        q = self.spec.quantity if self.spec.quantity in ("pitch", "gap") else "width"
        got = partsmod.group_measure(lab, group, q, px)
        sides = "".join({"left": "L", "right": "R", "both": "B", "none": "-", "unsure": "?"}[s["side"]] for s in lab)
        agreed = sum(s.get("agreed", False) for s in lab)
        self.note(label + "_parts", f"{len(lab)} stripes {sides}; {group} side is {rule} (grid strength {perf}); "
                  f"SAM agreed on {agreed} of {len(lab)}", {"sides": sides, "perforation": perf, "group": group,
                                                              "sam_agreed": agreed, "box": [round(v) for v in box]},
                  "ok" if got else "warn")
        try:                                           # where the two combs overlap: every gap there is moving/fixed
            mine = [s for s in lab if s["side"] == group and "run_px" in s]
            theirs = [s for s in lab if s["side"] not in (group, "none") and "run_px" in s]
            # where both sets are present: from the chosen set's free ends to the other set's free ends
            if group == "right":
                ends_r = [s["run_px"][0] for s in mine]
                ends_l = [s["run_px"][1] for s in theirs]
            else:
                ends_r = [s["run_px"][0] for s in theirs]
                ends_l = [s["run_px"][1] for s in mine]
            ys = [s["centre"] for s in lab]
            if ends_l and ends_r and ys:
                x0, x1 = float(np.median(ends_r)), float(np.median(ends_l))
                if x1 > x0 + 10:
                    # the narrowest gap beside a member of the chosen group: the close view centres on it
                    best = None
                    for a_, b_ in zip(lab, lab[1:]):
                        if group in (a_["side"], b_["side"]) and a_["side"] != b_["side"] and "none" not in (a_["side"], b_["side"]):
                            g = b_["top"] - a_["bottom"]
                            if g > 0 and (best is None or g < best[0]):
                                best = (g, (a_["bottom"] + b_["top"]) / 2)
                    self.parts_layout = {"cx": (x0 + x1) / 2, "cy": best[1] if best else float(np.median(ys)),
                                         "W": W, "H": H, "overlap_px": x1 - x0, "pixel": px,
                                         "gap_px": best[0] if best else None}
        except Exception:
            pass
        if got is None:
            return None
        r = Result(got["value"], got["spread"], got["count"], f"{q} between parts ({group} = {rule})")
        r.pixel = px
        r.notes = f"{got['value'] / px:.1f} px"
        return r

    def _stripes_any_way(self, crop):
        """Stripes in the region, read across rows or across columns, whichever is more regular. Noise and scan
        streaks give irregular spacing, so a set whose spacing varies by more than 20% is not trusted."""
        best, best_cv = [], 1e9
        for a in (crop, crop.T):
            try:
                st = partsmod.stripe_rows(a, [0, 0, a.shape[1], a.shape[0]], self.spec.phase)
            except Exception:
                st = []
            if len(st) < 4:
                continue
            d = np.diff([x["centre"] for x in st])
            cv = float(np.std(d) / max(np.mean(d), 1e-9))
            if cv < 0.2 and cv < best_cv:
                best, best_cv = st, cv
        return best

    def stripe_width_px(self, crop):
        """Median width (pixels) of the stripes in the region, either orientation, or None."""
        st = self._stripes_any_way(crop)
        if len(st) < 3:
            return None
        return float(np.median([x["width_px"] for x in st]))

    def stripe_repeat(self, crop, pixel):
        """The spacing of the stripes actually in the region (median centre-to-centre of at least 4 stripes).
        Preferred to the frequency estimate, which can lock onto texture or holes instead of the features."""
        st = self._stripes_any_way(crop)
        if len(st) < 4:
            return None, ""
        gaps = np.diff([x["centre"] for x in st])
        rep = float(np.median(gaps))
        if rep <= 2 or np.std(gaps) > 0.35 * rep:      # irregular: not a clean set of stripes
            return None, ""
        return rep * pixel, f"{len(st)} stripes in the region"

    def target_mag(self, repeat: float | None) -> float:
        """Big enough that one feature spans px_per_feature pixels, small enough to keep MIN_REPEATS repeats in view."""
        if not repeat:
            return MAX_MAG
        want_px = self.r["measure"]["px_per_feature"]
        by_size = 0.127 * want_px / (1024 * 0.5 * repeat)
        by_count = 0.127 / ((VIEW_REPEATS + 0.5) * repeat)
        return float(min(by_size, by_count, MAX_MAG))

    def quality_gate(self, img, ro, label):
        """A picture too dark or too flat holds no measurement. Fix it first: brightness and contrast; at low voltage a
        secondary-electron detector instead of BSE (BSE needs higher voltage); then more beam current."""
        q = picture_quality(img)
        if q["ok"]:
            return img, ro
        self.note("quality", f"picture {q['why']}: fixing the imaging before measuring", q, "warn")
        fixes = [("contrast", None)]
        if (ro.get("hv") or 5000) < 4000 and (ro.get("detector") or "") == "bse":
            fixes.append(("detector", "etd"))
        spot = ro.get("spot") or 3
        if spot < 7:
            fixes.append(("spot", min(10, spot + 3)))
        for kind, val in fixes:
            if self.left() < 30:
                break
            if kind == "detector":
                self.s.set(detector=val, _reason="BSE gives almost no signal at low voltage: secondary electrons instead")
            elif kind == "spot":
                self.s.set(spot=val, _reason="too little signal: a larger spot gives more beam current")
            set_contrast(self.s)
            self.s.set(dwell=self.r["measure"]["dwell"], _reason="measuring scan speed again")
            img, ro = self.s.acquire(label, _reason=f"picture to measure after fixing the imaging ({kind})")
            q = picture_quality(img)
            self.note("quality", f"after {kind}: picture {q['why'] if not q['ok'] else 'usable'}", q, "ok" if q["ok"] else "warn")
            if q["ok"]:
                break
        return img, ro

    def gap_close(self, wide: Result):
        """Gaps measured where they are big enough: move to the middle of the finger overlap (every gap there lies
        between a moving and a fixed finger), zoom until a gap spans ~50 px, turn the scan 90 deg so gaps are read along
        the fast axis, and read the narrow gap family. The wide-view value stays as a sanity check."""
        L = self.parts_layout
        ro = self.s.readouts()
        px = ro["pixel"]
        gap_px = wide.value / px
        k = float(min(5.0, max(1.5, self.r.get("parts", {}).get("gap_px", 50) / max(gap_px, 1e-6))))
        if self.left() < 50:
            self.note("gap_close", "too few writes left for the close view: keeping the wide-view reading", None, "warn")
            return None
        du, dv = L["cx"] - L["W"] / 2, L["cy"] - L["H"] / 2
        ddx, ddy = motion.to_stage(self.s, du, dv, px)
        self.s.set(stageX=ro["stage"]["x"] + ddx, stageY=ro["stage"]["y"] + ddy,
                   _reason="centre the middle of the finger overlap, where every gap lies between moving and fixed fingers")
        new = float(min(ro["mag"] * k, MAX_MAG))
        self.s.set(mag=new, _reason=f"gaps are only {gap_px:.0f} px here: zoom {k:.1f}x so each spans ~{gap_px * k:.0f} px")
        f = self.r["focus"]
        focus_sweep(self.s, ro["focus"], max(f["fine_step"] * 300 / new * 10, 2e-7), f.get("fine_n", 5), f["rsize"])
        self._stigmate()
        srot = float(self.s.get().get("srot", 0.0))
        self.s.set(srot=float((srot + np.pi / 2 + np.pi) % (2 * np.pi) - np.pi),
                   _reason="turn the scan 90 deg so the gaps are read along the fast scan axis")
        self.gap_mode, self.wide_gap, self.roi_m = True, wide.value, None
        self.note("gap_close", f"close view: overlap centre, {k:.1f}x zoom, scan turned; wide-view gap "
                  f"{wide.value * 1e6:.3f} um kept as a check", {"zoom": k, "wide_gap": wide.value})
        res = self.measure_here("measure")
        return res

    def zoom_band(self, n: int, fill: float = 0.7) -> dict:
        """Choose the n-th band from the left while the whole window is in view, centre on it and zoom so it fills
        about `fill` of the width. Afterwards the measuring picture holds only that band's features."""
        from .shapes import bands
        from .imaging import focus_sweep
        for attempt in range(3):
            img, ro = self.s.acquire("roi", _reason=f"the window, to find band {n} from the left")
            bs = bands(img)
            self.note("bands", f"{len(bs)} bands at {ro['mag']:.0f}x: {bs}", {"bands": bs, "mag": ro["mag"]},
                      "ok" if len(bs) >= n else "warn")
            if len(bs) >= n:
                break
            self.s.set(mag=float(ro["mag"]) * 0.6, _reason=f"only {len(bs)} bands in view: zoom out to see the whole window")
        else:
            raise RuntimeError(f"band {n} not found in the window")
        x0, x1 = bs[n - 1]
        W, H = img.shape[1], img.shape[0]
        du, dv = (x0 + x1) / 2 - W / 2, 0.0
        ddx, ddy = motion.to_stage(self.s, du, dv, ro["pixel"])
        new = float(min(ro["mag"] * fill * W / max(x1 - x0, 8), MAX_MAG))
        floor = self.r["measure"].get("min_mag")
        if floor:
            new = max(new, float(floor))
        self.s.set(stageX=ro["stage"]["x"] + ddx, stageY=ro["stage"]["y"] + ddy, mag=new,
                   _reason=f"centre band {n} (x {x0}-{x1} of {W} px) and zoom into it")
        f = self.r["focus"]
        focus_sweep(self.s, self.s.readouts()["focus"], max(f["fine_step"] * 300 / new * 10, 2e-7), f.get("fine_n", 5), f["rsize"])
        self._stigmate()
        self.band_framed = n
        return {"bands": len(bs), "band": [x0, x1], "mag": new}

    def gun_ok(self, when: str) -> None:
        """Pictures are noise when the gun passes little beam (e.g. after a voltage change). Realign if needed."""
        tr = float(self.s.readouts().get("gunTransmission", 1.0))
        if tr < 0.5:
            got = act.align_gun(self.s)
            self.note("align_gun", f"gun transmission {tr:.2f} {when}: realigned to {got['after']}", got,
                      "ok" if got["after"] >= 0.5 else "warn")

    def measure_here(self, label: str = "measure") -> Result | None:
        self.gun_ok(f"before the {label} picture")
        m = self.r["measure"]
        # P0-1: Always ensure full 1024x768 resolution before acquiring measuring frames
        meas_set = {"dwell": m["dwell"], "reduced": False, "tvScan": False}
        ctrl = self.s.get()
        if "res" in ctrl and ctrl.get("res") != "1024x768":
            meas_set["res"] = "1024x768"
        meas_set = {k: v for k, v in meas_set.items() if k in ctrl}
        self.s.set(**meas_set, _reason="full 1024x768 resolution and measuring dwell")
        img, ro = self.s.acquire(label, _reason=f"picture to measure the {self.spec.quantity}")
        if not is_full_resolution(img) and "res" in ctrl:
            self.note("resolution", "pixel-doubled frame detected: forcing res=1024x768 and retaking", None, "warn")
            self.s.set(res="1024x768", reduced=False, tvScan=False, _reason="force genuine 1024x768")
            img, ro = self.s.acquire(label, _reason=f"full-res retake for {self.spec.quantity}")
        img, ro = self.quality_gate(img, ro, label)
        if self.spec.quantity == "width" and not self.uses_parts() and not getattr(self, "fast_axis", False):
            from .measure import line_direction
            ang = line_direction(img.astype(np.float64))
            if abs(ang) > np.deg2rad(45):          # lines run left-right: their width lies along the slow scan axis
                srot = float(self.s.get().get("srot", 0.0))
                new = (srot + np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
                self.s.set(srot=float(new), _reason="turn the scan 90 deg so the width lies along the fast scan axis: "
                           "drift during the slow scan then cannot stretch or squeeze it")
                self.fast_axis = True
                self.note("fast_axis", "scan turned 90 deg: widths are now read along each scan line (fast axis), "
                          "immune to slow drift", {"srot_before": round(srot, 4), "srot": round(float(new), 4)})
                img, ro = self.s.acquire(label, _reason=f"picture to measure the {self.spec.quantity}, fast axis")
        if self.uses_parts() and self.r.get("parts", {}).get("fast_axis", True) and getattr(self, "fast_k", None) is None:
            # gaps and pitches between horizontal fingers lie along the slow scan axis, where drift distorts them:
            # turn the scan 90 deg, and turn the picture back in software so the parts code sees the usual layout.
            # The way back is found by matching the picture taken before the turn (no sign convention assumed).
            before = img.astype(np.float64)
            srot = float(self.s.get().get("srot", 0.0))
            new = (srot + np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
            self.s.set(srot=float(new), _reason="turn the scan 90 deg so gaps lie along the fast scan axis")
            after, ro = self.s.acquire(label, _reason=f"picture to measure the {self.spec.quantity}, fast axis")
            small = lambda x: cv2.resize(x.astype(np.float32), (256, 192) if x.shape[1] >= x.shape[0] else (192, 256))
            b0 = small(before)
            best_k, best_c = None, -2.0
            for k in (1, -1):
                r_ = small(np.rot90(after, k))
                if r_.shape != b0.shape:
                    r_ = cv2.resize(r_, (b0.shape[1], b0.shape[0]))
                c = float(np.corrcoef(b0.ravel(), r_.ravel())[0, 1])
                if c > best_c:
                    best_k, best_c = k, c
            if best_c >= 0.3:
                self.fast_k = best_k
                img = after
                self.note("fast_axis", f"scan turned 90 deg for {self.spec.quantity}: read along the fast axis, picture "
                          f"turned back in software (match {best_c:.2f})", {"k": best_k, "match": round(best_c, 3)})
            else:                                   # cannot tell how the view turned: go back to the usual scan
                self.s.set(srot=float(srot), _reason="scan turn could not be matched: back to the usual scan")
                img, ro = self.s.acquire(label, _reason=f"picture to measure the {self.spec.quantity}")
                self.fast_k = 0
                self.note("fast_axis", f"scan turn not matched ({best_c:.2f}): measuring on the usual scan", None, "warn")
        frames = int(m.get("frames", 1))
        from .actions import streaks, CHARGING_STREAKS
        st = streaks(img)
        if st > CHARGING_STREAKS:              # charging: a slow scan makes it worse. Fast scans, more of them, averaged.
            self.charging = True
            fast = self.r["setup"].get("dwell", 1e-6)
            self.note("charging", f"scan-line streaks {st:.2f} (charging above {CHARGING_STREAKS}): fast scans averaged, "
                      "no zooming in", {"streaks": round(st, 3), "dwell": fast}, "warn")
            self.s.set(dwell=fast, _reason="charging: fast scan")
            img, ro = self.s.acquire(label, _reason="fast picture after charging was seen")
            frames = max(frames, 4)
        stack = [img]
        for k in range(frames - 1):     # extra frames at the same place: phase-registered average, noise drops, no writes
            more, _ = self.s.acquire(label, _reason=f"frame {k + 2} to average")
            stack.append(more)
        img, _ = register_and_average(stack)
        if getattr(self, "fast_k", 0):
            img = np.ascontiguousarray(np.rot90(img, self.fast_k))
        full_img = img
        if label == "measure":
            self.measure_mag = ro["mag"]
        if getattr(self, "view_is_target", False):
            pass                                  # the view was confirmed to be the target: no crop to an older box
        elif getattr(self, "roi_m", None) and not self.uses_parts() and not getattr(self, "fast_axis", False):
            img = roi_crop(img, ro["pixel"], self.roi_m, self.roi_off)
        elif getattr(self, "roi_m", None) and getattr(self, "fast_axis", False):
            w_, h_ = self.roi_m                    # the region turned with the scan: its sides swap
            img = roi_crop(img, ro["pixel"], (h_, w_), (0.0, 0.0))
        if getattr(self, "gap_mode", False):
            from .measure import centred_gap
            res = centred_gap(img, ro["pixel"], getattr(self, "wide_gap", None))
        else:
            res = self.measure_parts(img, ro, label) if self.uses_parts() else measure(
                img, ro["pixel"], self.spec.quantity, self.spec.phase,
                None if (getattr(self.spec, "method", None) == "band" and getattr(self, "band_framed", None))
                else getattr(self.spec, "method", None),
                getattr(self.spec, "band", None), getattr(self.spec, "outer", None))
        if res is None and getattr(self, "confirmed", False) and not self.uses_parts() and full_img is not img:
            # the crop to an earlier box can miss after a zoom or scan turn; the view itself was confirmed to hold the
            # target, so read the whole view
            full = measure(full_img, ro["pixel"], self.spec.quantity, self.spec.phase)
            if full is not None and full.count >= 3:
                self.note(label, f"crop held nothing; the confirmed view gives {full.count} features: using it",
                          {"value": full.value, "count": full.count}, "warn")
                res = full
        if res is None and self.spec.quantity == "pitch" and getattr(self, "roi_m", None) and not self.uses_parts():
            # the carried region can miss after a weak arrival; a repeating pattern is recognisable on its own, so
            # read the whole view (the magnification check still has to agree)
            full = measure(full_img, ro["pixel"], "pitch", self.spec.phase)
            if full is not None and full.count >= 5:
                self.note(label, f"region crop held no pattern; the whole view has {full.count} periods: using it",
                          {"value": full.value, "count": full.count}, "warn")
                res = full
        out = None if res is None else {"value": res.value, "spread": res.spread, "count": res.count, "method": res.method,
                                        "feature_px": round(getattr(res, "feature_m", res.value) / ro["pixel"], 1)}
        if res is not None:
            res.notes = f"{getattr(res, 'feature_m', res.value) / ro['pixel']:.1f} px"
            res.pixel = ro["pixel"]
        self.note(label, f"{res.count} {self.spec.feature}s measured with {res.method}" if res else "no measurement",
                  out, "ok" if res and res.count >= m["features_min"] else "warn")
        return res

    def check(self, first: Result) -> tuple[float, bool, str]:
        """Measure again at another magnification. Submit only if the two agree.

        On insulators/charging specimens, shifts the stage by 1.5*HFW to a fresh unexposed area before taking
        the second magnification. Does NOT use pixel-linear extrapolation (SEM blur is fixed in nm, not pixels).
        """
        ro = self.s.readouts()
        ratio = self.r["check"]["second_mag_ratio"]
        new = ro["mag"] * ratio
        fpx = lambda r: getattr(r, "feature_m", r.value) / r.pixel          # a ratio keeps its feature size apart
        if fpx(first) * ratio < LOW_FEATURE_PX and not self.uses_parts() and not getattr(self, "charging", False):
            new = ro["mag"] / ratio
        if new < 100 * 1.05:                   # cannot zoom out below the instrument's lowest magnification: zoom in instead
            new = ro["mag"] / ratio
        set_kw = {"mag": float(new)}
        if getattr(self, "charging", False) or self.r["check"].get("fresh_patch", False):
            hfw_new = 0.127 / max(float(new), 1.0)
            st = ro.get("stage") or {}
            sx = float(st.get("x", 0.0))
            shift = 1.5 * hfw_new
            new_x = sx + shift if sx + shift <= 5.5e-4 else sx - shift
            set_kw["stageX"] = float(np.clip(new_x, -5.5e-4, 5.5e-4))
        self.s.set(**set_kw, _reason="second magnification to check the first reading" + (" (fresh area)" if "stageX" in set_kw else ""))
        if abs(self.s.readouts()["mag"] - ro["mag"]) < 0.02 * ro["mag"]:
            return first.value, False, "the check could not change the magnification, so it proves nothing"
        second = self.measure_here("check")
        limit = self.r["check"]["max_disagreement"] * self.tol
        if second is None:
            return first.value, False, "the check picture could not be measured"
        small = min(fpx(first), fpx(second))
        if small < MIN_FEATURE_PX:
            return first.value, False, f"features span only {small:.1f} px: too small to trust, zoom in further"
        diff = abs(first.value - second.value) / first.value
        value = (first.value * first.count + second.value * second.count) / (first.count + second.count)
        if diff <= limit:
            return value, True, f"two magnifications agree within {diff:.2%} (limit {limit:.2%})"
        return value, False, f"two magnifications differ by {diff:.2%} (limit {limit:.2%})"

    def extrapolate(self, first: Result, second: Result, limit: float, diff: float) -> tuple[float, bool, str]:
        """Edge blur shifts each edge by a roughly fixed number of pixels, so a width reads w + b * pixel. A third
        magnification lets us fit that line: the value at zero pixel size is the width, and the fit must be straight
        (each point within the agreement limit) with a plausible bias (|b| <= 2 px), or nothing is claimed."""
        ro = self.s.readouts()
        mags = sorted([first.pixel, second.pixel])
        # third point beyond the two, on the side with more pixels per feature if possible
        # third point between the first two magnifications' neighbours, never so far in that few features stay in view:
        # take the first picture's magnification and step 30% the other way from the second
        m1 = ro["mag"] * (second.pixel / first.pixel)          # the first measuring picture's magnification
        new = m1 * 0.7 if second.pixel < first.pixel else m1 / 0.7
        if self.uses_parts():                                   # parts need every finger end and the plate in view
            new = min(m1, ro["mag"]) * 0.75
        if first.value / first.pixel * (new / m1) < LOW_FEATURE_PX:   # would make features too small: go the other way
            new = m1 / 0.7
        new = float(min(max(new, 100), MAX_MAG))
        self.s.set(mag=new, _reason=f"two magnifications differ by {diff:.2%}: a third one to separate the edge bias from the width")
        third = self.measure_here("check3")
        pts = [r for r in (first, second, third)
               if r is not None and r.value / r.pixel >= MIN_FEATURE_PX and r.count >= self.r["measure"]["features_min"]]
        if len(pts) < 3:
            return first.value, False, f"two magnifications differ by {diff:.2%} and the third could not be measured"
        p = np.array([r.pixel for r in pts])
        w = np.array([r.value for r in pts])
        b, w0 = np.polyfit(p, w, 1)                     # w = w0 + b * pixel
        resid = float(np.max(np.abs(w - (w0 + b * p))) / w0)
        bias_px = float(b)
        out = {"points": [{"pixel_nm": round(x * 1e9, 2), "value_um": round(y * 1e6, 4)} for x, y in zip(p, w)],
               "bias_px": round(bias_px, 3), "value_at_zero_pixel": w0, "max_residual": round(resid, 5)}
        self.note("extrapolate", f"width = {w0 * 1e6:.4f} um + ({bias_px:.2f} px) x pixel size; worst point off the line by {resid:.2%}",
                  out, "ok" if resid <= limit and abs(bias_px) <= 2 else "warn")
        shift = abs(w0 - float(np.mean(w))) / float(np.mean(w))
        if shift > 0.5 * self.tol:
            # the points sit close together in pixel size, so a long extrapolation to zero amplifies their noise. Trust
            # what was measured: the finest-pixel reading, if the two finest readings agree
            order = np.argsort(p)
            f1, f2 = w[order[0]], w[order[1]]
            agree = abs(f1 - f2) / f1
            self.note("extrapolate", f"extrapolation would move the answer {shift:.2%} beyond every reading (limit "
                      f"{0.5 * self.tol:.2%}): using the finest-pixel reading instead",
                      {"finest": float(f1), "next": float(f2), "agree": round(agree, 5)}, "warn")
            if agree <= limit:
                return float(f1), True, (f"finest-pixel reading {f1 * 1e6:.4f} um ({p[order[0]] * 1e9:.1f} nm pixels), "
                                         f"next finest within {agree:.2%} (limit {limit:.2%}); long extrapolation not trusted")
            return float(f1), False, f"finest readings differ by {agree:.2%} and the extrapolation is too long to trust"
        if resid <= limit and abs(bias_px) <= 2 and w0 > 0:
            return float(w0), True, (f"three magnifications fit width + fixed edge bias ({bias_px:.2f} px) within {resid:.2%} "
                                     f"(limit {limit:.2%}); width extrapolated to zero pixel size")
        return float(w0), False, f"three magnifications do not fit a fixed edge bias (worst {resid:.2%}, bias {bias_px:.2f} px)"


def picture_quality(img) -> dict:
    """Is this picture worth measuring? Mean brightness, used range and scan streaks (charging)."""
    from .actions import streaks, CHARGING_STREAKS
    a = img.astype(np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    lo, hi = np.percentile(a, (1, 99))
    mean, span, st = float(a.mean() / 65535), float((hi - lo) / 65535), float(streaks(a))
    why = []
    if mean < 0.08:
        why.append(f"too dark (mean {mean:.0%})")
    if span < 0.10:
        why.append(f"too flat (range {span:.0%})")
    if st > CHARGING_STREAKS:
        why.append(f"streaky (charging {st:.2f})")
    return {"ok": not (mean < 0.08 or span < 0.10), "mean": round(mean, 3), "range": round(span, 3),
            "streaks": round(st, 3), "why": ", ".join(why) or "usable"}


def roi_crop(img: np.ndarray, pixel: float, size_m, offset_m=(0.0, 0.0), margin: float = 0.1) -> np.ndarray:
    """The region of interest, with a small margin, in this picture's pixels. Zooming keeps the optical axis, so a
    physical offset from the middle stays the same at every magnification."""
    h, w = img.shape
    cx, cy = w / 2 + offset_m[0] / pixel, h / 2 + offset_m[1] / pixel
    hw, hh = size_m[0] / pixel * (0.5 + margin), size_m[1] / pixel * (0.5 + margin)
    x0, x1 = int(max(0, cx - hw)), int(min(w, cx + hw))
    y0, y1 = int(max(0, cy - hh)), int(min(h, cy + hh))
    return img[y0:y1, x0:x1]


def regions(img: np.ndarray, scale: int = 8) -> list[dict]:
    """Places that differ from the background in brightness or in texture, largest first.

    At low magnification a patterned area can be finer than a pixel and look like a smooth grey patch, so
    brightness counts as much as fine detail. Each candidate has its centre, area share and box.
    """
    import cv2
    a = img.astype(np.float64)
    mean = box_blur(a, scale)
    tex = np.sqrt(np.maximum(box_blur((a - box_blur(a, 2)) ** 2, scale), 0))
    def z(m):
        med = np.median(m)
        mad = 1.4826 * np.median(np.abs(m - med)) + 1e-9
        return np.abs(m - med) / mad
    score = np.maximum(z(mean), z(tex))
    mask = (score > 4).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 200:
            continue
        out.append({"u": float(cent[i][0]), "v": float(cent[i][1]), "share": float(area / mask.size),
                    "box": [int(x), int(y), int(w), int(h)], "score": float(score[lab == i].mean())})
    return sorted(out, key=lambda r: -r["share"])


def structured_place(img: np.ndarray) -> tuple[float, float, float]:
    """Centre of the largest region that stands out, and its share of the view (1 when nothing stands out
    because the whole view is structure, or the whole view is plain)."""
    found = regions(img)
    if not found:
        return 512.0, 384.0, 1.0
    areas = np.array([r["share"] for r in found])
    if len(found) >= 6 and areas.std() < 0.35 * areas.mean():
        return 512.0, 384.0, 1.0            # many alike: a repeating pattern that fills the view
    r = found[0]
    return r["u"], r["v"], r["share"]
