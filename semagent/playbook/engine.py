"""Playbook engine: stages, checks, checkpoints, backtracking, budget. It calls the existing pipeline phases
(`Runner.prepare`, `find_by_reference`, `measure_here`, `check`, ...) and changes none of them."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np

# instrument settings a checkpoint saves and restores (only those the session reports are used)
SNAPSHOT_KEYS = ("stageX", "stageY", "mag", "focus", "stigX", "stigY", "hv", "detector", "spot", "srot", "dwell",
                 "contrast", "brightness")

# Default playbooks per kind of task. Stages: id, goal, checks, try (ranked ways), optional (failure does not stop).
_FIND = {"id": "find", "goal": "the structure is in view and chosen as the region",
         "checks": ["found"], "try": [{"do": "reference_search"}, {"do": "general_search"}]}
_PREP = {"id": "prepare", "goal": "the column is usable", "checks": ["gun>=0.9"],
         "try": [{"do": "prepare"}, {"do": "prepare", "with": {"realign": True}}]}
_VERIFY = {"id": "verify", "goal": "a confident value", "checks": ["confident", "not_ruled_out"],
           "try": [{"do": "check_zooms"}]}
_SUBMIT = {"id": "submit", "goal": "answer sent", "checks": ["submitted"], "try": [{"do": "submit"}]}
DEFAULT_PLAYBOOKS = {
    "gap": {"stages": [
        _PREP, {**_FIND, "try": [{"do": "reference_search"}]},
        {"id": "frame", "goal": "whole fingers and the plate in view", "checks": [], "try": [{"do": "zoom_parts"}]},
        {"id": "measure", "goal": "a first gap from the layout", "checks": ["has_result"],
         "try": [{"do": "measure_here"}, {"do": "measure_here", "with": {"adaptive": True, "zoom": 0.8}}]},
        {"id": "refine", "goal": "gaps big enough to measure well", "checks": ["has_result", "feature_px>=30"],
         "try": [{"do": "gap_close_view"}], "optional": True},
        _VERIFY, _SUBMIT]},
    "parts": {"stages": [
        _PREP, {**_FIND, "try": [{"do": "reference_search"}]},
        {"id": "frame", "goal": "whole parts and their anchors in view", "checks": [], "try": [{"do": "zoom_parts"}]},
        {"id": "measure", "goal": "a first value", "checks": ["has_result"],
         "try": [{"do": "measure_here"}, {"do": "measure_here", "with": {"adaptive": True, "zoom": 0.8}}]},
        _VERIFY, _SUBMIT]},
    "plain": {"stages": [
        _PREP, _FIND,
        {"id": "frame", "goal": "features big enough", "checks": [], "try": [{"do": "zoom_roi"}]},
        {"id": "measure", "goal": "a first value", "checks": ["has_result", "count>=2"],
         "try": [{"do": "measure_here"}, {"do": "measure_here", "with": {"zoom": 0.5}}, {"do": "measure_here", "with": {"zoom": 2.0}}]},
        _VERIFY, _SUBMIT]},
}
# rough cost of each action in writes (control changes), so the engine never starts what it cannot finish
COST = {"improve_picture": 20, "steer": 30, "prepare": 45, "reference_search": 40, "general_search": 60, "zoom_parts": 15, "zoom_roi": 15,
        "measure_here": 6, "gap_close_view": 25, "check_zooms": 25, "submit": 1}
ESSENTIAL = {"measure_here", "check_zooms", "submit"}     # may use the reserve


def playbook_for(spec, recipe: dict) -> dict:
    """The default playbook for this task: gap, interleaved parts, or a plain feature."""
    if spec.quantity == "gap" and spec.group:
        kind = "gap"
    elif spec.group:
        kind = "parts"
    else:
        kind = "plain"
    pb = copy.deepcopy(DEFAULT_PLAYBOOKS[kind])
    pb["kind"] = kind
    return pb


class StageFailed(Exception):
    def __init__(self, msg: str, cause: str | None = None, keep: bool = False):
        super().__init__(msg)
        self.cause, self.keep = cause, keep          # keep: do not undo what this attempt changed (e.g. going deeper)


class Engine:
    def __init__(self, runner, playbook: dict, stats=None, reserve: int = 20, max_backtracks: int = 2,
                 time_budget_s: float | None = None, ask_agent=None):
        self.r, self.pb, self.stats = runner, playbook, stats
        self.reserve, self.max_back, self.time_budget = reserve, max_backtracks, time_budget_s
        self.ask_agent = ask_agent
        self.ctx = {"res": None, "value": None, "sure": False, "why": "", "submitted": None, "found": False}
        self.t0 = time.time()
        self.attempts = []
        self.candidates = []          # every real measurement, kept across backtracks

    # ---- instrument checkpoints ----
    def snapshot(self) -> dict:
        try:
            got = self.r.s.get()
        except Exception:
            return {}
        vals = {k: got[k] for k in SNAPSHOT_KEYS if k in got}
        return vals

    def restore(self, snap: dict, why: str) -> None:
        if not snap:
            return
        try:
            now = self.r.s.get()
            diff = {k: v for k, v in snap.items() if now.get(k) != v}
        except Exception:
            diff = dict(snap)
        if diff:
            self.r.s.set(**diff, _reason=f"back to the last good checkpoint: {why}")

    # ---- actions: thin wrappers around the existing pipeline phases ----
    def act(self, do: str, w: dict) -> None:
        r, c = self.r, self.ctx
        if do == "prepare":
            if w.get("realign"):
                from ..pipeline import actions as act
                act.align_gun(r.s)
            r.prepare()
        elif do == "reference_search":
            if not r.refs:
                raise StageFailed("no taught reference for this feature", "not_found")
            c["found"] = bool(r.find_by_reference())
            if not c["found"]:
                c["cause"] = "not_found"
        elif do == "general_search":
            r.find()
            c["found"] = r.roi_m is not None or bool(getattr(r, "found_place", False))
        elif do == "survey_box":
            # the agent chooses the region on a survey picture: inside a compiled run there is nobody to ask, so the
            # run stops here with the picture, and the agent boxes it (then teaches a reference so the next run finds it)
            if w.get("zoom_out"):
                ro = r.s.readouts()
                r.s.set(mag=max(100.0, float(ro["mag"]) * float(w["zoom_out"])), _reason="wider survey for the eyes")
            if self.ask_agent is None:
                img, ro = r.s.acquire("survey", _reason="survey picture: the agent's eyes choose the target")
                raise StageFailed(f"no eyes in this run: box the target on survey picture {r.s.last_image}", "not_found")
            got, looked = None, 0
            tiles = int(w.get("tiles", 1))
            if w.get("home"):
                r.s.set(stageX=0.0, stageY=0.0, _reason="survey from the stage centre")
            from ..pipeline.actions import spiral_offsets
            offs = list(spiral_offsets(2))[:max(1, tiles)]
            ro0 = r.s.readouts()
            x0, y0 = ro0["stage"]["x"], ro0["stage"]["y"]
            for (i, j) in offs:
                if r.left() < 40:
                    break
                if (i, j) != (0, 0):
                    step = 0.9 * float(ro0["pixel"]) * 1024
                    r.s.set(stageX=float(np.clip(x0 + i * step, -6e-4, 6e-4)), stageY=float(np.clip(y0 + j * step, -6e-4, 6e-4)),
                            _reason=f"survey tile ({i},{j}) for the eyes")
                img, ro = r.s.acquire("survey", _reason="survey picture: the agent's eyes choose the target")
                c["survey_image"] = r.s.last_image
                looked += 1
                got = self.ask_agent("box", {"image": r.s.last_image, "img": img, "ro": ro})
                if got:
                    break
            if not got:
                raise StageFailed(f"the eyes did not find the target in {looked} survey view(s)", "not_found")
            r.roi_m, r.roi_off = got["roi_m"], got["off"]
            c["found"] = True
            r.note("eyes", f"eyes boxed the target: {got.get('reason', '')[:160]}", {"box": got.get("box"), "confidence": got.get("confidence")})
        elif do == "confirm_target":
            # after zooming into the box: the references decide (detail = the target close up, negative = a
            # look-alike); without detail references the eyes judge the view
            img, ro = r.s.acquire("probe", _reason="is this the target? check before measuring")
            details = [(x, i) for x, i in r.refs if (json.loads(x["place"]).get("role") if x.get("place") else None) == "detail"]
            verdict, why, j_roi = None, "", None
            ref_ok = r.confirm_detail(details) if (details and not w.get("eyes_only")) else None
            if self.ask_agent is None and ref_ok:
                verdict, why = "measure", "matches the taught detail reference (no eyes in this run)"
            if self.ask_agent is not None:           # the eyes always decide; the reference is supporting evidence
                j = self.ask_agent("judge", {"image": r.s.last_image, "img": img, "ro": ro}) or {}
                verdict, why = j.get("verdict"), j.get("reason", "") + (" [reference agrees]" if ref_ok else
                                                                          " [reference does not match]" if ref_ok is False else "")
                if j.get("roi_m"):
                    j_roi = (j["roi_m"], j["off"])
            r.note("confirm", f"{verdict or 'unsure'}: {why[:160]}", {"verdict": verdict}, "ok" if verdict == "measure" else "warn")
            if verdict == "measure":
                r.confirmed = True                  # the eyes or the references confirmed this view holds the target
            if verdict in ("measure", "deeper") and j_roi:
                r.roi_m, r.roi_off = j_roi          # centred on the target's part of the view: measure inside it
                r.view_is_target = False
            elif verdict == "measure":
                r.view_is_target = True           # confirmed: the whole view is the target, measure all of it
            if verdict == "deeper":
                ro = r.s.readouts()
                r.s.set(mag=float(ro["mag"]) * float(w.get("deeper", 1.8)), _reason="the target is there but too small: go deeper")
                raise StageFailed("going deeper: check again", "too_small", keep=True)
            if verdict != "measure":
                c["found"] = False
                raise StageFailed(f"not the target ({why[:80]})", "wrong_identity")
        elif do == "steer":
            # the agent steers: at each step Claude sees the view (and where it is on the overview) and picks one move;
            # the code only carries it out. Ends when Claude says measure (the view is ready) or gives up.
            if self.ask_agent is None:
                raise StageFailed("no agent to steer", "ambiguous")
            hist = self.ctx.setdefault("steer_log", [])
            for _ in range(int(w.get("max_steps", 10))):
                left = r.left()
                if left < 25:
                    raise StageFailed(f"only {left} writes left: stop steering", "budget")
                img, ro = r.s.acquire("probe", _reason="the agent looks before choosing its next move")
                d = self.ask_agent("steer", {"image": r.s.last_image, "img": img, "ro": ro, "history": list(hist),
                                             "writes_left": left, "runner": r}) or {}
                a = d.get("action")
                hist.append(f"{len(hist) + 1}. at {ro['pixel'] * 1e9:.0f} nm/px, {left} writes left: {a} - {(d.get('reason') or '')[:140]}")
                r.note("steer", f"{a}: {(d.get('reason') or '')[:170]}", {"action": a, "box": d.get("box"),
                       "pixel_m": d.get("pixel_m")}, "ok" if a != "give_up" else "warn")
                if a == "measure":
                    # check the agent's size judgement with a number measured from the picture before accepting it
                    from ..pipeline.measure import profile_stripes
                    need = float(w.get("min_feature_px") or 0)
                    if need:
                        crop = img
                        bx = d.get("box_px")
                        if bx and len(bx) == 4:
                            x0, y0, bw, bh = [int(round(q)) for q in bx]
                            crop = img[max(y0, 0):y0 + bh, max(x0, 0):x0 + bw]
                        ps = profile_stripes(crop, ro["pixel"], getattr(r.spec, "phase", "bright") or "bright",
                                             w.get("period_m"))
                        if ps:
                            feat = min(ps["width_m"], ps["gap_m"]) / ro["pixel"]
                            if feat < need:
                                hist.append(f"   MEASURED (not a guess): features are {feat:.1f} px (period "
                                            f"{ps['period_m'] * 1e9:.0f} nm = {ps['period_m'] / ro['pixel']:.1f} px). The "
                                            f"rule needs >= {need:.0f} px, so this is NOT ready: zoom to about "
                                            f"{ro['pixel'] * feat / need * 1e9 * 0.85:.1f} nm per pixel or closer.")
                                r.note("steer", f"not ready: features {feat:.1f} px, need {need:.0f}", None, "warn")
                                continue
                    r.confirmed = True
                    if d.get("roi_m"):
                        r.roi_m, r.roi_off, r.view_is_target = d["roi_m"], d["off"], False
                    else:
                        r.view_is_target = True
                    return
                if a == "give_up":
                    c["found"] = False
                    raise StageFailed(f"the agent gave up: {(d.get('reason') or '')[:100]}", "wrong_identity")
            raise StageFailed("steering did not reach a measurable view", "too_small")
        elif do == "improve_picture":
            # the imaging protocol: measure how strongly the structure shows, and if too weak climb a ladder of
            # setting changes (more frames, bigger spot, other detector, longer dwell if no charging), keeping a
            # change only if it helped. The settings that worked are kept for the card.
            from ..pipeline.measure import structure_snr
            from ..pipeline.actions import streaks, CHARGING_STREAKS
            need, per = float(w.get("snr", 8)), w.get("period_m")
            frames = int(r.r.get("measure", {}).get("frames", 4))

            def look(nf):
                acc, last, ro = None, None, None
                for k in range(nf):
                    last, ro = r.s.acquire("probe", _reason=f"imaging check, frame {k + 1} of {nf}")
                    acc = last.astype(np.float64) if acc is None else acc + last
                return structure_snr(acc / nf, ro["pixel"], per), streaks(last), ro

            q, stk, ro = look(frames)
            log = [f"start: structure {q:.1f} (need {need:.0f}), streaks {stk:.2f}, {frames} frames"]
            ladder = w.get("ladder") or [{"frames": 2}, {"set": {"spot": 6}}, {"set": {"detector": "inlens"}},
                                         {"frames": 2}, {"set": {"spot": 8}}, {"set": {"dwell": 3e-6}, "no_charging": True},
                                         {"frames": 2}]
            charging = stk > CHARGING_STREAKS
            for step in ladder:
                if q >= need or r.left() < 40:
                    break
                if step.get("no_charging") and charging:
                    continue
                if "frames" in step:
                    nf = min(frames * int(step["frames"]), 32)
                    q2, stk2, _ = look(nf)
                    log.append(f"frames {frames}->{nf}: structure {q2:.1f}")
                    if q2 > q:
                        q, frames = q2, nf
                    continue
                key, val = next(iter(step["set"].items()))
                before = ro.get(key)
                r.s.set(**{key: val}, _reason=f"imaging protocol: try {key} = {val}")
                q2, stk2, ro2 = look(frames)
                log.append(f"{key} {before}->{val}: structure {q2:.1f}, streaks {stk2:.2f}")
                if q2 > q * 1.1 and stk2 <= max(stk, CHARGING_STREAKS):
                    q, stk, ro = q2, stk2, ro2
                else:                                  # did not help (or charged): put it back
                    if before is not None:
                        r.s.set(**{key: before}, _reason=f"imaging protocol: {key} did not help, back to {before}")
                charging = charging or stk2 > CHARGING_STREAKS
            r.r.setdefault("measure", {})["frames"] = frames
            ro = r.s.readouts()
            r.imaging_found = {"detector": ro.get("detector"), "spot": ro.get("spot"), "dwell": ro.get("dwell"),
                               "frames": frames, "structure": round(q, 1), "ok": q >= need}
            r.note("imaging", "; ".join(log)[:600] + f" => {'OK' if q >= need else 'still weak'} ({q:.1f})",
                   r.imaging_found, "ok" if q >= need else "warn")
            if q < need:
                raise StageFailed(f"structure only {q:.1f} of {need:.0f} after the imaging ladder", "dark", keep=True)
        elif do == "zoom_parts":
            if r.roi_m is None:
                raise StageFailed("no region chosen")
            r.zoom_for_parts()
        elif do == "zoom_band":
            n = int(w.get("band") or getattr(r.spec, "band", 0) or 0)
            if not n:
                raise StageFailed("which band? give with.band or spec.band", "ambiguous")
            try:
                r.zoom_band(n, float(w.get("fill", 0.7)))
            except RuntimeError as e:
                raise StageFailed(str(e), "not_found")
        elif do == "zoom_to":
            # one jump: centre the chosen region and set the magnification that gives the wanted pixel size, then one
            # quick focus. Replaces a staircase of zoom-focus-check steps that eats the write budget.
            if r.roi_m is None:
                raise StageFailed("no region chosen", "not_found")
            from ..pipeline.imaging import focus_sweep
            from ..pipeline import motion
            ro = r.s.readouts()
            px_now = float(ro["pixel"])
            ox, oy = r.roi_off or (0.0, 0.0)
            ddx, ddy = motion.to_stage(r.s, ox / px_now, oy / px_now, px_now)
            want = float(w.get("pixel_m", 35e-9))
            mag = float(min(ro["mag"] * px_now / want, 400000))
            r.s.set(stageX=ro["stage"]["x"] + ddx, stageY=ro["stage"]["y"] + ddy, mag=mag,
                    _reason=f"one jump: centre the region and zoom to {want * 1e9:.0f} nm per pixel")
            r.roi_off = (0.0, 0.0)
            ro = r.s.readouts()
            f = r.r["focus"]
            focus_sweep(r.s, ro["focus"], max(f["fine_step"] * 300 / mag * 10, 2e-7), 3, f["rsize"])
            r.view_is_target = False
        elif do == "zoom_roi":
            if r.roi_m is not None:
                r.zoom_inside_roi()
        elif do == "measure_here":
            zoom = w.get("zoom")
            if w.get("adaptive") and c.get("cause"):
                zoom = {"too_few": 0.7, "too_small": 1.6}.get(c["cause"], zoom)
            if zoom:
                ro = r.s.readouts()
                r.s.set(mag=float(ro["mag"]) * float(zoom), _reason=f"playbook: {c.get('cause') or 'another'} -> try {zoom}x")
            c["res"] = r.measure_here("measure")
            self._why_failed(c["res"])
        elif do == "gap_close_view":
            if c["res"] is None or not getattr(r, "parts_layout", None):
                raise StageFailed("no wide-view gap or layout to start from")
            close = r.gap_close(c["res"])
            if close is None:
                raise StageFailed("the close view gave no gaps", "too_few")
            c["res"] = close
        elif do == "check_zooms":
            if c["res"] is None:
                raise StageFailed("nothing measured to check")
            value, sure, why = r.check(c["res"])
            if not sure and "too small" in why:
                c["cause"] = "too_small"
            elif not sure and ("could not be measured" in why or "few" in why):
                c["cause"] = "too_few"
            if r.spec.radius:
                value /= 2
            if getattr(r, "gap_mode", False) and getattr(r, "wide_gap", None):
                off = abs(value - r.wide_gap) / r.wide_gap
                if off > 0.15:
                    sure, why = False, f"close-view gap {off:.0%} from the wide-view estimate"
            c["value"], c["sure"], c["why"] = value, sure, why
            if value:                                    # every real measurement is kept, sure or not
                self.candidates.append({"value": float(value), "sure": bool(sure), "why": why,
                                                       "feature_px": getattr(c["res"], "feature_px", None)})
            r.note("decide", why, {"value": value, "confident": sure, "writes_used": getattr(r.s, "writes", None)},
                   "ok" if sure else "warn")
        elif do in ("tilt_height", "tilt_ratio"):
            self._tilt(do, w)
        elif do == "check_fit":
            res = c["res"]
            if res is None or not getattr(res, "fit", None):
                raise StageFailed("no tilt fit to check", "too_few")
            fit = res.fit
            n = len(fit.get("tilts_deg", []))
            rel = fit["max_residual_m"] / max(abs(fit.get("height_m") or res.value), 1e-12)
            limit = 0.3 * float(r.tol)
            c["value"], c["sure"] = res.value, n >= 3 and rel <= limit
            c["why"] = (f"tilt fit over {n} tilts: worst residual {rel:.2%} of the height (limit {limit:.2%})")
            r.note("decide", c["why"], {"value": res.value, "confident": c["sure"]}, "ok" if c["sure"] else "warn")
        elif do == "improve_visibility":
            self._visibility(w)
        elif do == "submit":
            if not c["sure"]:
                raise StageFailed("not confident: nothing submitted")
            bad = next(((lo, hi) for lo, hi in r.excluded if lo <= c["value"] <= hi), None)
            if bad:
                c["sure"] = False
                raise StageFailed(f"{c['value']:.4g} is inside a range already ruled out")
            if not r.submit_allowed:
                c["submitted"] = None
                return
            c["submitted"] = r.s.submit(value=c["value"], _reason="the checks agree")
        else:
            raise StageFailed(f"unknown action {do}")

    def _tilt(self, do: str, w: dict) -> None:
        """Widths at several stage tilts, then W(t) = w cos t + h sin t gives the true height (and the top width).
        The measured lines must run along the tilt axis; if the widths do not change, they do not."""
        import math
        from ..pipeline.measure import measure as m_measure, Result
        from ..pipeline.shapes import height_from_tilt, measure_in_band
        from ..pipeline.imaging import focus_sweep
        r, c = self.r, self.ctx
        spec = r.spec
        tilts = [float(t) for t in (w.get("tilts_deg") or getattr(spec, "tilts_deg", None) or (0, 20, 35))]
        parts = [w["a"], w["b"]] if do == "tilt_ratio" else [w.get("region") or {}]
        widths = [[] for _ in parts]
        f = r.r["focus"]
        try:
            for t in tilts:
                r.s.set(tilt=math.radians(t), _reason=f"tilt {t:.0f} deg to see the sidewall")
                ro = r.s.readouts()
                focus_sweep(r.s, ro["focus"], max(f["fine_step"] * 300 / ro["mag"] * 10, 2e-7), 3, f["rsize"])
                img, ro = r.s.acquire("measure", _reason=f"widths at tilt {t:.0f} deg")
                for i, part in enumerate(parts):
                    if part.get("band"):
                        res = measure_in_band(img, ro["pixel"], int(part["band"]), part.get("phase", spec.phase))
                    else:
                        res = m_measure(img, ro["pixel"], "width", part.get("phase", spec.phase),
                                        getattr(spec, "method", None) if getattr(spec, "method", None) != "tilt" else None,
                                        getattr(spec, "band", None))
                    if res is None:
                        raise StageFailed(f"no width at tilt {t:.0f} deg", "too_few")
                    widths[i].append(res.value)
        finally:
            r.s.set(tilt=0.0, _reason="stage level again after the tilt series")
        fits = [height_from_tilt(ws, [math.radians(t) for t in tilts]) for ws in widths]
        for fit in fits:
            if abs(fit["height_m"]) < 0.02 * abs(fit["top_width_m"]):
                raise StageFailed("widths do not change with tilt: the lines may not run along the tilt axis "
                                  "(turn the stage or scan so they do)", "ambiguous")
        if do == "tilt_ratio":
            val = fits[0]["height_m"] / fits[1]["height_m"]
            res = Result(float(val), float("nan"), len(tilts), "height ratio from tilt fits",
                         f"heights {fits[0]['height_m'] * 1e6:.3f} / {fits[1]['height_m'] * 1e6:.3f} um")
            res.fit = {"tilts_deg": fits[0]["tilts_deg"], "height_m": fits[1]["height_m"],
                       "max_residual_m": max(x["max_residual_m"] for x in fits)}
            res.feature_m = min(abs(x["height_m"]) for x in fits)
        else:
            fit = fits[0]
            res = Result(float(fit["height_m"]), float("nan"), len(tilts), "height from tilt fit",
                         f"top width {fit['top_width_m'] * 1e6:.3f} um")
            res.fit, res.feature_m = fit, abs(fit["height_m"])
        res.pixel = r.s.readouts().get("pixel", 1.0)
        r.note("tilt", res.notes, {"widths_m": widths, "tilts_deg": tilts, "value": res.value})
        c["res"] = res

    def _visibility(self, w: dict) -> None:
        """Make a faint repeating structure visible enough to find and measure: frames, contrast, detector for the
        voltage, then zoom so the period spans 8-15 px. Each rung is checked; the first that works is kept."""
        from ..pipeline.shapes import period_visibility
        from ..pipeline.imaging import set_contrast
        r, c = self.r, self.ctx
        want = float(w.get("snr", 8))
        expect_m = w.get("period_m") or (c["res"].value if c.get("res") is not None and r.spec.quantity in ("pitch", "duty") else None)

        def score():
            img, ro = r.s.acquire("probe", _reason="how visible is the structure")
            px = expect_m / ro["pixel"] if expect_m else None
            v = period_visibility(img, px)
            return v, ro
        v, ro = score()
        rungs = []
        if v["snr"] < want:
            for rung in ("frames", "contrast", "detector", "zoom"):
                if rung == "frames":
                    r.r["measure"]["frames"] = max(int(r.r["measure"].get("frames", 1)), 6)
                    imgs = [r.s.acquire("probe", _reason="frames averaged for visibility")[0].astype(float) for _ in range(4)]
                    v = period_visibility(sum(imgs) / len(imgs), expect_m / ro["pixel"] if expect_m else None)
                elif rung == "contrast":
                    set_contrast(r.s)
                    v, ro = score()
                elif rung == "detector":
                    det = ro.get("detector")
                    new = ("etd" if det == "bse" else "bse") if (ro.get("hv") or 5000) >= 4000 else ("inlens" if det != "inlens" else "etd")
                    r.s.set(detector=new, _reason=f"structure faint with {det}: try {new}")
                    set_contrast(r.s)
                    v, ro = score()
                elif rung == "zoom" and expect_m:
                    per_px = expect_m / ro["pixel"]
                    if per_px < 8 or per_px > 20:
                        r.s.set(mag=float(ro["mag"]) * 12 / per_px, _reason=f"period {per_px:.1f} px: zoom so it spans ~12 px")
                        v, ro = score()
                rungs.append({"rung": rung, "snr": v["snr"]})
                if v["snr"] >= want:
                    break
        c["visibility"] = v["snr"]
        r.note("visibility", f"visibility {v['snr']:.1f} (want {want:.0f}) after {[x['rung'] for x in rungs] or 'nothing'}",
               {"snr": v["snr"], "rungs": rungs}, "ok" if v["snr"] >= want else "warn")
        if v["snr"] < want:
            raise StageFailed(f"structure still faint (visibility {v['snr']:.1f})", "blurred")

    def _why_failed(self, res) -> None:
        """Name the cause of a weak measurement, so the next way can act on it (zoom out, zoom in)."""
        c = self.ctx
        if res is None:
            c["cause"] = c.get("cause") or "too_few"
            return
        px = getattr(res, "feature_m", res.value) / res.pixel if getattr(res, "pixel", None) else None
        if px is not None and px < 12:
            c["cause"] = "too_small"
        elif res.count < 2:
            c["cause"] = "too_few"
        else:
            c["cause"] = None
        if px is not None and px >= 12 and (c.get("best") is None or res.count >= c["best"].count):
            c["best"] = res                                  # best defensible reading so far

    # ---- checks ----
    def check(self, name: str) -> tuple[bool, str]:
        r, c = self.r, self.ctx
        if name.startswith("gun>="):
            g = float(r.s.readouts().get("gunTransmission", 1.0))
            return g >= float(name[5:]), f"gun {g:.2f}"
        if name == "found":
            return bool(c["found"]), "found" if c["found"] else "not found"
        if name == "has_result":
            return c["res"] is not None, "measured" if c["res"] is not None else "nothing measured"
        if name.startswith("feature_px>="):
            if c["res"] is None:
                return False, "nothing measured"
            px = getattr(c["res"], "feature_m", c["res"].value) / c["res"].pixel
            return px >= float(name[12:]), f"{px:.0f} px"
        if name.startswith("count>="):
            n = c["res"].count if c["res"] is not None else 0
            return n >= int(name[7:]), f"{n} features"
        if name == "confident":
            return bool(c["sure"]), c["why"]
        if name == "not_ruled_out":
            v = c["value"]
            bad = v is not None and any(lo <= v <= hi for lo, hi in r.excluded)
            return not bad, "ruled out" if bad else "allowed"
        if name == "submitted":
            if not r.submit_allowed:
                return True, "practice: not submitted"
            ok = isinstance(c["submitted"], dict) and c["submitted"].get("correct") is True
            return ok, json.dumps(c["submitted"])[:80]
        if name.startswith("visible>="):
            v = float(c.get("visibility") or 0)
            return v >= float(name[9:]), f"visibility {v:.1f}"
        if name == "in_range":
            v = c["value"] if c.get("value") is not None else (c["res"].value if c.get("res") is not None else None)
            lo, hi = getattr(r.spec, "expected_min", None), getattr(r.spec, "expected_max", None)
            if v is None:
                return False, "no value"
            ok = (lo is None or v >= lo) and (hi is None or v <= hi)
            return ok, f"{v:.4g} in [{lo}, {hi}]"
        if name == "picture_ok":
            from ..pipeline.runner import picture_quality
            return True, "checked by the quality gate"
        return False, f"unknown check {name}"

    # ---- budget ----
    def affordable(self, do: str) -> tuple[bool, str]:
        left = self.r.left()
        need = COST.get(do, 10) + (0 if do in ESSENTIAL else self.reserve)
        if left < need:
            return False, f"needs ~{need} writes, {left} left"
        if self.time_budget and do not in ESSENTIAL and time.time() - self.t0 > 0.85 * self.time_budget:
            return False, "time nearly used: only measuring and submitting now"
        return True, ""

    def order(self, stage: dict) -> list:
        tries = list(stage["try"])
        if self.stats is not None:
            tries.sort(key=lambda t: self.stats.rank(stage["id"], t))
        return tries

    # ---- the run ----
    def run(self):
        from ..twin.tracked import BudgetLow, Stopped
        stages = self.pb["stages"]
        i, backs = 0, 0
        checkpoints = {-1: (self.snapshot(), copy.copy(self.ctx), self._runner_facts())}
        tried = {s["id"]: set() for s in stages}
        while i < len(stages):
            st = stages[i]
            done = False
            queue = self.order(st)
            n = 0
            while n < len(queue):
                alt = queue[n]
                n += 1
                key = json.dumps(alt, sort_keys=True)
                if key in tried[st["id"]]:
                    continue
                ok_budget, why_budget = self.affordable(alt["do"])
                if not ok_budget:
                    self._record(st, alt, False, [("budget", why_budget)], 0, 0.0, "skipped")
                    tried[st["id"]].add(key)
                    continue
                w0, t0 = getattr(self.r.s, "writes", 0), time.time()
                err, keep_state = None, False
                try:
                    self.act(alt["do"], alt.get("with", {}))
                    results = [(c, *self.check(c)) for c in st.get("checks", [])]
                    passed = all(ok for _, ok, _ in results)
                except (Stopped, BudgetLow):
                    raise
                except StageFailed as e:
                    results, passed, err = [], False, str(e)
                    keep_state = e.keep
                    if e.cause:
                        self.ctx["cause"] = e.cause
                except Exception as e:                       # server errors and the like: back to the checkpoint
                    results, passed, err = [], False, f"{type(e).__name__}: {str(e)[:120]}"
                    self.ctx["cause"] = "server_error"
                cost_w, cost_s = getattr(self.r.s, "writes", 0) - w0, time.time() - t0
                details = [(c, d) for c, _, d in results] + ([("error", err)] if err else [])
                self._record(st, alt, passed, details, cost_w, cost_s, "passed" if passed else "failed")
                if self.stats is not None:
                    self.stats.record(st["id"], alt, passed, cost_w, cost_s)
                tried[st["id"]].add(key)
                if not passed:                               # the card says how to recover from this cause
                    for way in reversed((st.get("recover") or {}).get(self.ctx.get("cause") or "", [])):
                        k2 = json.dumps(way, sort_keys=True)
                        if k2 not in tried[st["id"]] and way not in queue:
                            queue.insert(n, way)
                if passed:
                    checkpoints[i] = (self.snapshot(), copy.copy(self.ctx), self._runner_facts())
                    done = True
                    break
                if keep_state:
                    continue
                snap, ctx, facts = checkpoints.get(i - 1, checkpoints[-1])
                self.restore(snap, f"{st['id']} by {alt['do']} failed")
                self.ctx = copy.copy(ctx)
                self._set_runner_facts(facts)
            if done:
                i += 1
                continue
            if st.get("optional"):
                self.r.note("playbook", f"stage {st['id']} could not be completed: continuing without it", None, "warn")
                i += 1
                continue
            cands = self.candidates
            if st["id"] in ("verify", "submit") and cands and not self.ctx.get("sure"):
                # measured, but the checks did not agree: keep the best measurement for a person to sign off instead
                # of throwing it away and spending the budget looking for it again
                best = max(cands, key=lambda x: x.get("feature_px") or 0)
                self.ctx.update(value=best["value"], sure=False, unconfirmed=True,
                                why=f"unconfirmed, needs sign-off: {best['why']}")
                self.r.note("decide", f"kept {best['value']:.4g} for sign-off ({len(cands)} measurements): {best['why']}",
                            {"value": best["value"], "confident": False, "candidates": cands}, "warn")
                break
            # back to the nearest earlier stage that still has a way not tried: re-running a stage with nothing new
            # to try only repeats the same failure
            j = next((k for k in range(i - 1, 0, -1)
                      if stages[k]["id"] != "prepare" and any(json.dumps(t, sort_keys=True) not in tried[stages[k]["id"]]
                                                              for t in stages[k]["try"])), None)
            if j is not None and backs < self.max_back:
                backs += 1
                self.r.note("playbook", f"stage {st['id']} failed every way: back to {stages[j]['id']}, which still has "
                            "another way to try", None, "warn")
                for k in range(j + 1, i + 1):
                    tried[stages[k]["id"]] = set()
                snap, ctx, facts = checkpoints.get(j - 1, checkpoints[-1])
                self.restore(snap, f"backtrack from {st['id']} to {stages[j]['id']}")
                self.ctx = copy.copy(ctx)
                self._set_runner_facts(facts)
                i = j
                continue
            self.r.note("playbook", f"stage {st['id']} failed every way: stopping without an answer", None, "error")
            break
        return self.ctx

    # facts the runner keeps between phases (the region, the layout): saved with each checkpoint
    _FACTS = ("confirmed", "view_is_target", "roi_m", "roi_off", "parts_layout", "gap_mode", "wide_gap", "fast_axis", "fast_k", "moving_side", "charging",
              "band_framed")

    def _runner_facts(self) -> dict:
        return {k: copy.copy(getattr(self.r, k, None)) for k in self._FACTS}

    def _set_runner_facts(self, facts: dict) -> None:
        for k, v in facts.items():
            setattr(self.r, k, copy.copy(v))

    def _record(self, st, alt, passed, details, cost_w, cost_s, status):
        item = {"stage": st["id"], "do": alt["do"], "with": alt.get("with", {}), "status": status,
                "checks": details, "writes": cost_w, "seconds": round(cost_s, 1),
                "cause": self.ctx.get("cause") if status == "failed" else None}
        self.attempts.append(item)
        self.r.store.add_step(self.r.run, "code", "playbook", st["id"], {"do": alt["do"], "with": alt.get("with", {})},
                              item, "ok" if passed else ("warn" if status == "skipped" else "error"),
                              f"{st['id']}: {alt['do']} {status}" + (f" ({'; '.join(f'{c}: {d}' for c, d in details)})" if details else ""))


class Stats:
    """Success counts and average cost per (task key, stage, way), so ways that work and cost little go first."""
    def __init__(self, folder: str | Path, key: str):
        self.f = Path(folder) / "playbook_stats.json"
        self.key = key
        self.data = json.loads(self.f.read_text()) if self.f.exists() else {}

    def _k(self, stage, alt):
        return f"{self.key}|{stage}|{json.dumps(alt, sort_keys=True)}"

    def record(self, stage, alt, ok, writes, seconds):
        e = self.data.setdefault(self._k(stage, alt), {"n": 0, "ok": 0, "writes": 0.0, "seconds": 0.0})
        e["n"] += 1
        e["ok"] += int(ok)
        e["writes"] += writes
        e["seconds"] += seconds
        self.f.write_text(json.dumps(self.data, indent=1))

    def rank(self, stage, alt):
        e = self.data.get(self._k(stage, alt))
        if not e:
            return (-0.5, 0.0)                        # untried: between proven and failing ways
        p = (e["ok"] + 1) / (e["n"] + 2)
        return (-p, e["seconds"] / max(e["n"], 1))
