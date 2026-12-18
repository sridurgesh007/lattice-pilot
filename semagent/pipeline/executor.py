"""Fast deterministic universal metrology executor + agent-written policy store (Agreed A3).

Offline (sandbox): Claude explores, runs calibration sweeps (A4), validates 5/5 seeds (A5), and writes a typed
specimen/task policy into PolicyStore (never per-seed answers).
Online (scored): FastExecutor runs that policy end-to-end in ~5-20 s with 0 LLM calls on the happy path,
gating every measurement with 0-write verify_state() (A2) and invoking an optional Claude recovery callback
only when a gate fails. Auto-submit is a switch (default=False).
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from . import actions as act
from . import motion
from .imaging import focus_sweep, is_full_resolution, register_and_average
from .measure import (
    Result,
    measure,
    pillar_diameter_folded,
    stripe_edge_variants,
    stripes,
)
from .runner import structured_place
from .shapes import bands, height_from_tilt, select_clean_strips
from .verify import verify_state

DEFAULT_POLICY: dict[str, Any] = {
    "author": "default",
    "specimen": None,
    "quantity": "width",
    "phase": "bright",
    "method": None,               # None | "band" | "envelope" | "square" | "folded_pillar" | "tilt"
    "band": None,                 # 1..4 for ASIC M1..M4
    "outer": True,                # outer boundary for square bond pads
    "edge_criterion": "half",     # "half" | "maxgrad" | "rim" (locked by A4 calibration)
    "hv": 5000.0,
    "detector": "bse",
    "spot": 3,
    "survey_dwell": 1e-6,
    "measure_dwell": 1e-6,
    "survey_mag": 100.0,
    "survey_res": "256x192",
    "measure_mag": 1600.0,
    "second_mag_ratio": 0.8,
    "frames": 1,
    "insulator": False,
    "fresh_patch": False,
    "focus_offset_m": 0.0,         # A8-1: measured per specimen by Claude (metalens best at wd, soimems wd-65um)
    "do_focus_sweep": True,
    "do_stigmate": False,
    "stig_step": 0.025,
    "max_blur_nm": None,          # A9-1: if set, triggers coarse->fine stig+focus recovery when edge_blur_nm exceeds limit
    "rotate_fast_axis": False,    # decided by A4 sweep (>0.3% fast/slow difference)
    "clean_strips": False,        # ASIC clean-strip selector
    "locate_mode": "structured",  # "structured" | "band" | "beside_disc" | "stage_hint"
    "stage_hint": None,           # optional [x_m, y_m] canonical specimen landmark at rot=0
    "tilts_deg": [0.0, 20.0, 35.0],
    "tolerance": 0.02,
    "max_disagreement": 0.5,      # fraction of tolerance
    "min_feature_px": 8.0,
    "period_hint_m": None,
    "validated_seeds": [],
    "expected_min": None,         # A8-1 identity gate: value range written by Claude from 2+ sandbox seeds
    "expected_max": None,
    "expected_roi_m": None,       # expected size of the boxed target (0.3-3x accepted)
    "survey_tiles": 9,
    "min_count": 4,
    "max_rel_spread": 0.10,
}


class PolicyStore:
    """Stores agent-authored specimen/task policies as JSON (no per-seed answers)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def all(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def get(self, challenge_id: str) -> dict[str, Any]:
        base = copy.deepcopy(DEFAULT_POLICY)
        saved = self.all().get(challenge_id)
        if saved:
            base.update(saved)
        return base

    def save(self, challenge_id: str, patch: dict[str, Any], author: str = "claude") -> dict[str, Any]:
        data = self.all()
        cur = copy.deepcopy(DEFAULT_POLICY)
        cur.update(data.get(challenge_id, {}))
        unknown = set(patch) - set(DEFAULT_POLICY)
        if unknown:
            raise ValueError(f"unknown policy keys: {sorted(unknown)}")
        cur.update(patch)
        cur["author"] = author
        cur["updated_at"] = time.time()
        data[challenge_id] = cur
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        return cur


def _measure_with_policy(img: np.ndarray, pixel: float, pol: dict[str, Any]) -> Result | None:
    """Run the universal metrology kernel configured by `pol` on a full-res 1024x768 frame."""
    qty = pol["quantity"]
    phase = pol.get("phase") or ("dark" if qty == "gap" else "bright")
    method = pol.get("method")
    work = img
    strip_note = ""
    if pol.get("clean_strips") and qty in ("width", "gap", "duty"):
        work, sinfo = select_clean_strips(img)
        strip_note = f"clean strips {sinfo['kept']}/{sinfo['total']}"

    if method == "folded_pillar":
        r = pillar_diameter_folded(work, pixel, phase, pol.get("period_hint_m"))
        return r

    if qty in ("width", "gap") and pol.get("edge_criterion") in ("maxgrad", "rim") and method is None:
        ev = stripe_edge_variants(work, pixel, "dark" if qty == "gap" else phase)
        crit = pol["edge_criterion"]
        if ev and ev.get(crit) and ev[crit]["value"] is not None:
            v = ev[crit]
            r = Result(float(v["value"]), float(v["spread"] or 0.0), int(v["count"]), f"stripe {crit}", strip_note)
            r.feature_m = r.value
            r.feature_px = r.value / pixel
            return r

    if qty == "pitch" and method in (None, "lattice") and pol.get("expected_min") and pol.get("expected_max"):
        from .measure import lattice_period
        r_band = lattice_period(
            work, pixel,
            period_m=pol.get("period_hint_m"),
            expected_min=float(pol["expected_min"]),
            expected_max=float(pol["expected_max"]),
        )
        if r_band is not None:
            r_band.feature_px = getattr(r_band, "feature_m", r_band.value) / pixel
            return r_band

    r = measure(work, pixel, qty, phase, method=method, band=pol.get("band"), outer=pol.get("outer"))
    if r is not None:
        if strip_note:
            r.notes = (r.notes + "; " if r.notes else "") + strip_note
        if not hasattr(r, "feature_m"):
            r.feature_m = r.value
        r.feature_px = getattr(r, "feature_m", r.value) / pixel
    return r


class FastExecutor:
    """Executes an agent-written policy deterministically in ~5-20 s with 0 LLM calls on the happy path."""

    def __init__(
        self,
        session,
        policy: dict[str, Any],
        *,
        auto_submit: bool = False,
        is_scored: bool = False,
        on_gate_failure: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
        locate_fn: Callable[[np.ndarray, dict[str, Any]], dict[str, Any] | None] | None = None,
    ):
        self.s = session
        self.pol = {**DEFAULT_POLICY, **policy}
        self.auto_submit = auto_submit
        self.is_scored = is_scored
        self.on_gate_failure = on_gate_failure
        self.locate_fn = locate_fn            # Claude's eyes: (survey image, readouts) -> {"box": [x, y, w, h]} or None
        self.trace: list[dict[str, Any]] = []

    def _is_tracked(self) -> bool:
        return hasattr(self.s, "store")

    def _set(self, reason: str, **kw):
        if self._is_tracked():
            return self.s.set(_reason=reason, **kw)
        return self.s.set(**kw)

    def _act(self, name: str, reason: str):
        if self._is_tracked():
            return self.s.act(name, _reason=reason)
        return self.s.act(name)

    def _acquire(self, role: str, reason: str):
        if self._is_tracked():
            return self.s.acquire(role, _reason=reason)
        return self.s.acquire()

    def _submit(self, value: float, reason: str):
        if self._is_tracked():
            return self.s.submit(value=value, _reason=reason)
        return self.s.submit(value=value)

    def _log(self, phase: str, ok: bool, detail: dict[str, Any]):
        self.trace.append({"phase": phase, "ok": ok, "t_wall_s": round(time.perf_counter() - self._t0, 3), **detail})

    def _batched_init(self) -> tuple[dict[str, Any], dict[str, Any]]:
        ro = self.s.readouts()
        if ro.get("vacuum") not in ("vac", None):
            self._act("pump", "chamber not pumped")
            self.s.wait(30)
        if ro.get("beam") is False:
            self._act("beamOn", "beam off")
        ctrl = self.s.get()
        wd = float((ro.get("stage") or {}).get("wd", 0.01))
        pol = self.pol
        init_vals: dict[str, Any] = {
            "hv": float(pol["hv"]),
            "detector": pol["detector"],
            "spot": int(pol["spot"]),
            "dwell": float(pol["survey_dwell"]),
            "res": pol["survey_res"],
            "mag": float(pol["survey_mag"]),
            "reduced": False,
            "tvScan": False,
            "focus": float(np.clip(wd - float(pol["focus_offset_m"]), 0.002, 0.03)),
            "contrast": 50.0,
            "brightness": 0.0,
            "stageX": 0.0,
            "stageY": 0.0,
            "bsX": 0.0,
            "bsY": 0.0,
        }
        if pol.get("method") != "tilt":
            init_vals["tilt"] = 0.0
        if "rot" in ctrl:
            init_vals["rot"] = 0.0
            init_vals["srot"] = 0.0
        else:
            rot = float((ro.get("stage") or {}).get("rot") or 0.0)
            rot = (rot + math.pi) % (2 * math.pi) - math.pi
            if abs(rot) >= 0.005:
                init_vals["srot"] = float(np.clip(-rot, -math.pi, math.pi))
        init_vals = {k: v for k, v in init_vals.items() if k in ctrl}
        self._set("fast executor 1-write batched init", **init_vals)
        self._log("init", True, {"keys_set": len(init_vals), "wd_mm": round(wd * 1e3, 4)})
        if float(self.s.readouts().get("gunTransmission", 1.0)) < 0.95:
            gun = act.align_gun(self.s, target=0.95)
            self._log("align_gun", gun["after"] >= 0.9, gun)
        return self.s.readouts(), self.s.get()

    def _locate_by_agent(self, ro: dict[str, Any]) -> dict[str, Any] | None:
        """A8-1: low-res survey at the stage home, then a spiral of tiles; Claude boxes the target on the first tile
        that shows it. The box size is checked against the policy's expected_roi_m before zooming."""
        pol = self.pol
        st = ro.get("stage") or {}
        x0, y0 = float(st.get("x", 0.0)), float(st.get("y", 0.0))
        offs = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
        tiles = int(pol.get("survey_tiles", 9))
        mag0 = float(ro.get("mag", pol.get("survey_mag", 100.0)))
        hfw0 = float(ro.get("hfw") or 0.127 / max(mag0, 1.0))      # tile spacing from the SURVEY field, fixed
        for i, (ix, iy) in enumerate(offs[:max(1, tiles)]):
            if i:
                self._set(f"survey tile {i + 1}", stageX=float(np.clip(x0 + ix * 0.8 * hfw0, -5.8e-4, 5.8e-4)),
                          stageY=float(np.clip(y0 + iy * 0.8 * hfw0, -5.8e-4, 5.8e-4)), mag=mag0)
            img, ro = self._acquire("survey", f"survey tile {i + 1} for the agent to box the target")
            got = None
            try:
                got = self.locate_fn(img, ro)
            except Exception as e:
                self._log("locate_agent_error", False, {"error": f"{type(e).__name__}: {str(e)[:120]}"})
            if not got or len(got.get("box") or []) != 4:
                self._log("locate_tile", False, {"tile": i + 1})
                continue
            x, y, w, h = [float(q) for q in got["box"]]
            px = float(ro["pixel"])
            roi_m = max(w, h) * px
            depth = 0
            while got is not None and got.get("is_target") is False and depth < 3:
                # Claude boxed a CONTEXT region that holds the target: centre on it, zoom so it fills ~70% of the
                # view, and ask again (a person searches the same way: find the window, then the teeth in it)
                depth += 1
                st = ro.get("stage") or {}
                sx, sy = float(st.get("x", 0.0)), float(st.get("y", 0.0))
                ddx, ddy = motion.to_stage(self.s, x + w / 2 - img.shape[1] / 2, y + h / 2 - img.shape[0] / 2, px)
                fill = max(w / img.shape[1], h / img.shape[0], 1e-3)
                new_mag = float(min(float(ro.get("mag", 100.0)) * 0.7 / fill, float(pol["measure_mag"])))
                self._set(f"agent boxed a context region: centre and zoom in (level {depth})",
                          stageX=float(np.clip(sx + ddx, -5.8e-4, 5.8e-4)), stageY=float(np.clip(sy + ddy, -5.8e-4, 5.8e-4)),
                          mag=new_mag)
                self._log("locate_context", True, {"level": depth, "label": got.get("label"), "mag": round(new_mag)})
                img, ro = self._acquire("survey", f"closer look inside the context region (level {depth})")
                try:
                    got = self.locate_fn(img, ro)
                except Exception:
                    got = None
                if not got or len(got.get("box") or []) != 4:
                    got = None
                    break
                x, y, w, h = [float(q) for q in got["box"]]
                px = float(ro["pixel"])
                roi_m = max(w, h) * px
            if got is None or got.get("is_target") is False:
                self._log("locate_tile", False, {"tile": i + 1, "note": "context found but not the target"})
                continue
            exp = pol.get("expected_roi_m")
            if exp and not (0.15 * float(exp) <= roi_m <= 6.0 * float(exp)):
                self._log("identity_roi", False, {"tile": i + 1, "roi_um": round(roi_m * 1e6, 2),
                                                  "expected_um": round(float(exp) * 1e6, 2)})
                continue
            st = ro.get("stage") or {}
            sx, sy = float(st.get("x", 0.0)), float(st.get("y", 0.0))
            ddx, ddy = motion.to_stage(self.s, x + w / 2 - img.shape[1] / 2, y + h / 2 - img.shape[0] / 2, px)
            self._set("agent boxed the target: centre and jump to measure mag", stageX=float(np.clip(sx + ddx, -5.8e-4, 5.8e-4)),
                      stageY=float(np.clip(sy + ddy, -5.8e-4, 5.8e-4)), mag=float(pol["measure_mag"]))
            self._log("locate", True, {"mode": "agent", "tile": i + 1, "roi_um": round(roi_m * 1e6, 2),
                                       "label": got.get("label"), "confidence": got.get("confidence")})
            return self.s.readouts()
        return None

    def _locate_and_jump(self, ro: dict[str, Any]) -> dict[str, Any]:
        pol = self.pol
        mode = pol.get("locate_mode", "structured")
        if self.locate_fn is not None and mode in ("agent", "structured", "beside_disc"):
            got = self._locate_by_agent(ro)
            if got is not None:
                return got
            raise RuntimeError("the agent did not find the target on any survey tile")
        if mode == "stage_hint" and pol.get("stage_hint"):
            tx, ty = float(pol["stage_hint"][0]), float(pol["stage_hint"][1])
            self._set("jump to canonical stage landmark", stageX=tx, stageY=ty, mag=float(pol["measure_mag"]))
            self._log("locate", True, {"mode": mode, "stage": [tx, ty], "mag": pol["measure_mag"]})
            return self.s.readouts()

        img, ro = self._acquire("survey", "fast low-res survey to locate target")
        px = float(ro["pixel"])
        st = ro.get("stage") or {}
        sx, sy = float(st.get("x", 0.0)), float(st.get("y", 0.0))

        if mode == "band" and pol.get("band"):
            # Center structured window first, then pick band n from left
            u, v, filled = structured_place(img)
            if filled < 0.85:
                ddx, ddy = motion.to_stage(self.s, u - img.shape[1] / 2, v - img.shape[0] / 2, px)
                self._set("frame full stepped window", stageX=sx + ddx, stageY=sy + ddy, mag=160.0)
                img, ro = self._acquire("survey", "locate band inside stepped window")
                px = float(ro["pixel"])
                st = ro.get("stage") or {}
                sx, sy = float(st.get("x", 0.0)), float(st.get("y", 0.0))
            bs = bands(img)
            n = int(pol["band"])
            if len(bs) >= n:
                x0, x1 = bs[n - 1]
                du = (x0 + x1) / 2.0 - img.shape[1] / 2.0
                ddx, ddy = motion.to_stage(self.s, du, 0.0, px)
                self._set(f"jump to band {n} of {len(bs)}", stageX=sx + ddx, stageY=sy + ddy, mag=float(pol["measure_mag"]))
                self._log("locate", True, {"mode": "band", "bands": len(bs), "band": n, "mag": pol["measure_mag"]})
                return self.s.readouts()

        # Default structured-region locator (works across MEMS, optics, metalens, photonic, ASIC)
        u, v, filled = structured_place(img)
        ddx, ddy = motion.to_stage(self.s, u - img.shape[1] / 2, v - img.shape[0] / 2, px)
        tx = float(np.clip(sx + ddx, -5.8e-4, 5.8e-4))
        ty = float(np.clip(sy + ddy, -5.8e-4, 5.8e-4))
        self._set("centre target and jump to measure mag", stageX=tx, stageY=ty, mag=float(pol["measure_mag"]))
        self._log("locate", True, {"mode": mode, "u": round(u, 1), "v": round(v, 1), "filled": round(filled, 2), "mag": pol["measure_mag"]})
        return self.s.readouts()

    def _focus_and_stig(self) -> None:
        pol = self.pol
        if not pol.get("do_focus_sweep") and not pol.get("do_stigmate"):
            return
        ro = self.s.readouts()
        wd = float((ro.get("stage") or {}).get("wd", 0.01))
        st = ro.get("stage") or {}
        sx, sy = float(st.get("x", 0.0)), float(st.get("y", 0.0))
        hfw = float(ro.get("hfw") or (0.127 / max(float(ro.get("mag", 100.0)), 1.0)))
        shifted = False
        if pol.get("insulator") or pol.get("fresh_patch"):
            # Move off-target to a sacrificial spot so sweeps never charge or contaminate the measurement patch
            axis = str(pol.get("fresh_axis") or "x").lower()
            if axis == "y":
                off_y = sy + 2.0 * hfw if sy + 2.0 * hfw <= 5.5e-4 else sy - 2.0 * hfw
                self._set("off-target Y shift for sacrificial focus/stig", stageY=float(np.clip(off_y, -5.5e-4, 5.5e-4)))
            else:
                off_x = sx + 2.0 * hfw if sx + 2.0 * hfw <= 5.5e-4 else sx - 2.0 * hfw
                self._set("off-target shift for insulator focus/stig", stageX=float(np.clip(off_x, -5.5e-4, 5.5e-4)))
            shifted = True
        if pol.get("do_focus_sweep"):
            foc = focus_sweep(self.s, wd - float(pol["focus_offset_m"]), 4e-5, n=5, max_offset=180e-6, mode="small")
            self._log("focus", True, {"focus_mm": round(foc * 1e3, 4), "off_target": shifted})
        if pol.get("do_stigmate"):
            sg = act.stigmate(self.s, step=float(pol.get("stig_step", 0.025)), n=5, mode="small")
            self._log("stigmate", True, {**sg, "off_target": shifted})
        # A9-1 resolution gate: if max_blur_nm is set, check physical edge blur and run coarse->fine stig+focus if blurred
        max_blur = pol.get("max_blur_nm")
        if max_blur is not None:
            from .measure import edge_blur_nm
            img_b, ro_b = self._acquire("probe", "A9-1 edge-blur resolution check")
            eb = edge_blur_nm(img_b, float(ro_b["pixel"]))
            self._log("edge_blur_check", True, eb or {"blur_nm": None})
            if eb and (eb["blur_nm"] > float(max_blur) or (eb.get("anisotropy") or 1.0) > 1.35):
                sg_c = act.stigmate(self.s, step=0.20, n=5, mode="small")
                foc2 = focus_sweep(self.s, wd - float(pol["focus_offset_m"]), 6e-5, n=5, max_offset=220e-6, mode="small")
                sg_f = act.stigmate(self.s, step=0.025, n=5, mode="small")
                self._log("a9_blur_recovery", True, {"coarse": sg_c, "focus_mm": round(foc2 * 1e3, 4), "fine": sg_f})
        if shifted:
            self._set("return to fresh target patch after off-target focus/stig", stageX=sx, stageY=sy)

    def _acquire_verified(self, label: str, mag: float | None = None, shift_fresh: bool = False) -> tuple[np.ndarray, dict, dict]:
        pol = self.pol
        ctrl = self.s.get()
        ro = self.s.readouts()
        req: dict[str, Any] = {
            "res": "1024x768",
            "dwell": float(pol["measure_dwell"]),
            "reduced": False,
            "tvScan": False,
        }
        if mag is not None:
            req["mag"] = float(mag)
        if shift_fresh:
            m_use = float(mag if mag is not None else ro.get("mag", 1000.0))
            hfw_new = 0.127 / max(m_use, 1.0)
            st = ro.get("stage") or {}
            axis = str(pol.get("fresh_axis") or "x").lower()
            step = 1.5 * hfw_new
            if axis == "y":
                sy = float(st.get("y", 0.0))
                req["stageY"] = float(np.clip(sy - step if sy - step >= -5.5e-4 else sy + step, -5.5e-4, 5.5e-4))
            else:
                sx = float(st.get("x", 0.0))
                req["stageX"] = float(np.clip(sx + step if sx + step <= 5.5e-4 else sx - step, -5.5e-4, 5.5e-4))
        req = {k: v for k, v in req.items() if k in ctrl}
        self._set(f"{label}: full 1024x768 resolution" + (" (fresh area)" if shift_fresh else ""), **req)

        n_frames = max(1, int(pol.get("frames", 1)))
        stack = []
        last_ro = None
        for k in range(n_frames):
            im, last_ro = self._acquire(label, f"{label} frame {k + 1}/{n_frames}")
            stack.append(im)
        avg, shifts = register_and_average(stack)
        gate = verify_state(
            avg,
            last_ro,
            self.s.get(),
            require_full_res=True,
            expect_flat=(pol.get("method") != "tilt"),
            expect_unrotated=(pol.get("method") != "tilt"),
            focus_offset_m=float(pol["focus_offset_m"]),
            expect_vertical=bool(pol.get("rotate_fast_axis")),
            expect_period_m=pol.get("period_hint_m"),
        )
        gate["max_drift_px"] = round(max((float(np.hypot(dx, dy)) for dx, dy in shifts), default=0.0), 2)
        if not gate["ok"] and set(gate.get("flags") or []) == {"charging"}:
            # the microscope raises its charging flag after a few scans on an insulator even when the picture is
            # clean: judge the picture itself (scan-line streaks) instead of stopping on the flag alone
            from .actions import streaks, CHARGING_STREAKS
            stk = float(streaks(stack[0]))
            gate["streaks_first_frame"] = round(stk, 3)
            if stk <= CHARGING_STREAKS:
                gate["ok"] = True
                gate["note"] = f"server charging flag ignored: picture clean (streaks {stk:.3f} <= {CHARGING_STREAKS})"
        self._log(f"verify_{label}", gate["ok"], gate)
        return avg, last_ro, gate

    def run(self) -> dict[str, Any]:
        """Run the full autonomous measurement pipeline and return the evidence record."""
        self._t0 = time.perf_counter()
        pol = self.pol
        ro, _ = self._batched_init()
        ro = self._locate_and_jump(ro)
        self._focus_and_stig()

        # Optional in-place 90-deg scan rotation (only after centering inside the target!)
        if pol.get("rotate_fast_axis"):
            # turn the scan so the features' long axis is vertical (widths along the fast axis): check the picture
            # instead of assuming the sign, and do nothing if the lines already run up and down
            from .measure import line_direction
            ctrl = self.s.get()
            if "srot" in ctrl:
                srot0 = float(ctrl.get("srot", 0.0))
                img_r, _ = self._acquire("probe", "which way do the lines run?")
                ang = math.degrees(line_direction(img_r.astype(np.float64)))
                if abs(ang) > 45.0:
                    for turn in (math.pi / 2.0, -math.pi / 2.0):
                        new_srot = (srot0 + turn + math.pi) % (2 * math.pi) - math.pi
                        self._set("in-place 90 deg fast-axis rotation", srot=float(new_srot))
                        img_r, _ = self._acquire("probe", "lines vertical now?")
                        ang = math.degrees(line_direction(img_r.astype(np.float64)))
                        if abs(ang) <= 15.0:
                            break
                self._log("fast_axis", abs(ang) <= 15.0, {"line_dir_deg": round(ang, 1)})

        # Tilt height mode
        if pol.get("method") == "tilt":
            return self._run_tilt()

        # Primary measurement at measure_mag
        img1, ro1, gate1 = self._acquire_verified("measure", mag=float(pol["measure_mag"]), shift_fresh=False)
        if not gate1["ok"] and len(gate1.get("flags") or []) == 1 and str(gate1["flags"][0]).startswith("not_vertical:"):
            # Auto-recover from a 90-deg orientation miss on the low-res probe: flip srot +90 deg once and re-acquire
            cur_srot = float(self.s.get().get("srot", 0.0))
            new_srot = (cur_srot + math.pi / 2.0 + math.pi) % (2 * math.pi) - math.pi
            self._set("auto-flip srot +90 deg after not_vertical gate", srot=float(new_srot))
            img1, ro1, gate1 = self._acquire_verified("measure", mag=float(pol["measure_mag"]), shift_fresh=False)
        if not gate1["ok"]:
            return self._handle_failure("verify_measure_failed", gate1)
        r1 = _measure_with_policy(img1, float(ro1["pixel"]), pol)
        if r1 is None:
            return self._handle_failure("measure_none", {"mag": ro1.get("mag")})

        # Second magnification cross-check
        mag2 = float(ro1["mag"]) * float(pol.get("second_mag_ratio", 0.8))
        if mag2 < 105.0:
            mag2 = float(ro1["mag"]) / max(float(pol.get("second_mag_ratio", 0.8)), 0.5)
        shift_fresh = bool(pol.get("fresh_patch"))   # only when the policy asks: a whole-disc view must stay put
        img2, ro2, gate2 = self._acquire_verified("check", mag=mag2, shift_fresh=shift_fresh)
        if not gate2["ok"]:
            return self._handle_failure("verify_check_failed", gate2, partial_value=r1.value)
        r2 = _measure_with_policy(img2, float(ro2["pixel"]), pol)
        if r2 is None:
            return self._handle_failure("check_none", {"mag2": mag2}, partial_value=r1.value)

        min_px = min(float(getattr(r1, "feature_px", r1.value / ro1["pixel"])),
                     float(getattr(r2, "feature_px", r2.value / ro2["pixel"])))
        tol = float(pol.get("tolerance", 0.02))
        limit = float(pol.get("max_disagreement", 0.5)) * tol
        diff = abs(r1.value - r2.value) / max(abs(r1.value), 1e-18)
        value = (r1.value * max(r1.count, 1) + r2.value * max(r2.count, 1)) / max(r1.count + r2.count, 1)
        confident = (min_px >= float(pol.get("min_feature_px", 8.0))) and (diff <= limit)
        # A8-1 identity gate: never confident on the wrong structure
        identity = {"in_range": True, "regular": True}
        lo, hi = pol.get("expected_min"), pol.get("expected_max")
        if (lo is not None and value < float(lo)) or (hi is not None and value > float(hi)):
            identity["in_range"] = False
        if pol.get("quantity") in ("width", "gap", "pitch", "duty"):
            for r in (r1, r2):
                if r.count < int(pol.get("min_count", 4)) or (r.value and r.spread / abs(r.value) >= float(pol.get("max_rel_spread", 0.10))):
                    identity["regular"] = False
        confident = confident and identity["in_range"] and identity["regular"]

        submitted = None
        if confident and self.auto_submit and self.is_scored:
            submitted = self._submit(float(value), f"fast executor confident ({diff:.2%} <= {limit:.2%})")
            self._log("submit", bool(submitted.get("correct")), submitted)

        evidence = {
            "ok": confident,
            "confident": confident,
            "value": float(value),
            "mag1": {"mag": ro1["mag"], "pixel_nm": round(ro1["pixel"] * 1e9, 3), "value": r1.value, "count": r1.count, "method": r1.method},
            "mag2": {"mag": ro2["mag"], "pixel_nm": round(ro2["pixel"] * 1e9, 3), "value": r2.value, "count": r2.count, "method": r2.method},
            "agreement_pct": round(diff * 100.0, 3),
            "identity": identity,
            "needs_signoff": not confident,
            "limit_pct": round(limit * 100.0, 3),
            "min_feature_px": round(min_px, 1),
            "verify1": gate1,
            "verify2": gate2,
            "wall_s": round(time.perf_counter() - self._t0, 2),
            "writes": getattr(self.s, "writes", getattr(self.s, "actions", None)),
            "policy_author": pol.get("author"),
            "submitted": submitted,
            "trace": self.trace,
        }
        return evidence

    def _run_tilt(self) -> dict[str, Any]:
        pol = self.pol
        # Stage tilt is around the X axis: fingers/lines MUST physically run horizontally (parallel to X, |ang| >= 75 deg)
        # so tilting exposes the full sidewall along Y. Rotate STAGE `rot` (NOT scan `srot`) +-90 deg if vertical.
        from .measure import line_direction
        ctrl = self.s.get()
        if "rot" in ctrl:
            rot0 = float(ctrl.get("rot", 0.0))
            img_r, _ = self._acquire("probe", "check line orientation for X-axis tilt")
            ang = math.degrees(line_direction(img_r.astype(np.float64)))
            if abs(ang) < 45.0:
                for turn in (math.pi / 2.0, -math.pi / 2.0):
                    new_rot = (rot0 + turn + math.pi) % (2 * math.pi) - math.pi
                    self._set("rotate stage 90 deg so fingers are parallel to X tilt axis", rot=float(new_rot))
                    img_r, _ = self._acquire("probe", "lines horizontal now?")
                    ang = math.degrees(line_direction(img_r.astype(np.float64)))
                    if abs(ang) >= 75.0:
                        break
            self._log("tilt_orient", abs(ang) >= 75.0, {"line_dir_deg": round(ang, 1)})

        tilts_rad, widths_m = [], []
        for deg in pol.get("tilts_deg", [0.0, 20.0, 35.0]):
            self._set(f"tilt stage to {deg} deg", tilt=math.radians(float(deg)))
            img, ro, gate = self._acquire_verified(f"tilt_{deg}", mag=float(pol["measure_mag"]), shift_fresh=False)
            if not gate["ok"]:
                return self._handle_failure(f"verify_tilt_{deg}_failed", gate)
            r = _measure_with_policy(img, float(ro["pixel"]), {**pol, "method": "tilt_width", "quantity": "width"})
            if r is None:
                return self._handle_failure(f"tilt_{deg}_unmeasured", {"deg": deg})
            tilts_rad.append(math.radians(float(deg)))
            widths_m.append(float(r.value))
        fit = height_from_tilt(widths_m, tilts_rad)
        val = fit["height_m"]
        tol = float(pol.get("tolerance", 0.03))
        rel_res = fit["max_residual_m"] / max(abs(val), 1e-18)
        lo, hi = pol.get("expected_min"), pol.get("expected_max")
        in_range = (lo is None or val >= float(lo)) and (hi is None or val <= float(hi))
        confident = val > 0 and rel_res <= 0.5 * tol and in_range
        submitted = None
        if confident and self.auto_submit and self.is_scored:
            submitted = self._submit(float(val), f"tilt height fit residual {rel_res:.2%}")
            self._log("submit", bool(submitted.get("correct")), submitted)
        return {
            "ok": confident,
            "confident": confident,
            "value": float(val),
            "tilt_fit": fit,
            "wall_s": round(time.perf_counter() - self._t0, 2),
            "writes": getattr(self.s, "writes", getattr(self.s, "actions", None)),
            "policy_author": pol.get("author"),
            "submitted": submitted,
            "trace": self.trace,
        }

    def _handle_failure(self, reason: str, detail: dict[str, Any], partial_value: float | None = None) -> dict[str, Any]:
        ctx = {
            "ok": False,
            "confident": False,
            "reason": reason,
            "detail": detail,
            "value": partial_value,
            "wall_s": round(time.perf_counter() - self._t0, 2),
            "writes": getattr(self.s, "writes", None),
            "policy_author": self.pol.get("author"),
            "submitted": None,
            "trace": self.trace,
        }
        if self.on_gate_failure is not None:
            recovery = self.on_gate_failure(ctx)
            if recovery is not None:
                return recovery
        return ctx
