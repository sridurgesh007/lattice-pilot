"""Runs one measurement from a recipe: set up, find, focus, zoom, measure, check, and submit only if sure.

Every phase writes a step with its reason, so the console and Claude can see why each thing was done.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from ..store.db import Store
from ..twin.tracked import TrackedSession
from .imaging import box_blur, focus_sweep, set_contrast
from .measure import Result, measure, repeat_size
from .spec import Spec

MAX_MAG = 300000
MIN_REPEATS = 6          # a repeat is trusted only when it shows this many times across the view
MIN_FEATURE_PX = 8       # below this, two magnifications can agree on a wrong number: never sure


@dataclass
class Outcome:
    value: float | None
    confident: bool
    submitted: dict | None
    reason: str


class Runner:
    def __init__(self, session: TrackedSession, store: Store, run: str, spec: Spec, recipe: dict, tolerance: float | None,
                 submit: bool = True):
        self.s, self.store, self.run, self.spec, self.r = session, store, run, spec, recipe
        self.tol = tolerance if tolerance else 0.05
        self.submit_allowed = submit

    def note(self, name: str, reason: str, out=None, status: str = "ok"):
        self.store.add_step(self.run, "code", "phase", name, None, out, status, reason, (self.s.last_readouts or {}).get("t"))

    def go(self, roi_m: tuple[float, float] | None = None, roi_offset_m: tuple[float, float] = (0.0, 0.0)) -> Outcome:
        """roi_m: size [m] of a region of interest in view, its centre roi_offset_m [m] from the middle (what the
        arrival check measured). Then finding is skipped and only that region is measured, at both magnifications."""
        self.roi_m, self.roi_off = roi_m, roi_offset_m
        try:
            if roi_m is None:
                self.prepare()
                self.find()
            else:
                self.note("roi", f"measure only inside the region of interest, {roi_m[0] * 1e6:.3g} × {roi_m[1] * 1e6:.3g} µm, "
                          "already centred and focused", {"size_m": list(roi_m)})
                self.zoom_inside_roi()
            res = self.measure_here()
            if res is None:
                self.note("measure", "nothing measurable in view", status="error")
                return Outcome(None, False, None, "nothing measurable was found")
            value, sure, why = self.check(res)
            if self.spec.radius:
                value /= 2
            self.note("decide", why, {"value": value, "confident": sure}, "ok" if sure else "warn")
            if not sure or not self.submit_allowed:
                return Outcome(value, sure, None, why)
            got = self.s.submit(value=value, _reason="the checks agree")
            return Outcome(value, True, got, got.get("reason", ""))
        except Exception as e:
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
        setup = {k: v for k, v in self.r["setup"].items() if k in ("hv", "spot", "dwell", "detector")}
        self.s.set(**setup, mag=self.r["search"]["survey_mag"], _reason="recipe set-up and survey magnification")
        self.wd = ro["stage"]["wd"]
        set_contrast(self.s)
        f = self.r["focus"]
        self.focus = focus_sweep(self.s, self.wd, f["coarse_step"], f["n"], f["rsize"])
        self.note("prepare", f"coarse focus at {self.focus * 1e3:.3f} mm")

    def find(self):
        """Centre the most structured place and zoom until the repeat of the feature is clear and big enough.

        A repeat is trusted only when it shows at least 6 times across the view and spans at least 6 pixels:
        at low magnification the strongest pattern is often the patterned area itself, not its features.
        """
        mag = float(self.r["search"]["survey_mag"])
        for _ in range(10):
            img, ro = self.s.acquire("survey", _reason=f"look for the {self.spec.feature} at {mag:.0f}x")
            u, v, filled = structured_place(img)
            px, hfw = ro["pixel"], ro["hfw"]
            if filled < 0.9:
                self.s.set(stageX=ro["stage"]["x"] - (u - 512) * px, stageY=ro["stage"]["y"] - (v - 384) * px,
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
            self.focus = focus_sweep(self.s, self.focus, max(f["fine_step"] * 300 / mag * 10, 2e-7), f["n"], f["rsize"])

    def zoom_inside_roi(self):
        """The region says where; the recipe says how closely. Zoom on the region's centre until features are big enough."""
        img, ro = self.s.acquire("roi", _reason="look inside the region to choose the measuring magnification")
        rep = repeat_size(roi_crop(img, ro["pixel"], self.roi_m, self.roi_off), ro["pixel"])
        if not rep or rep / ro["pixel"] < 2:
            self.note("zoom", "no clear repeat inside the region: measuring at this magnification", None, "warn")
            return
        target = self.target_mag(rep)
        if target <= ro["mag"] * 1.25:
            return
        f = self.r["focus"]
        mag, focus = ro["mag"], ro["focus"]
        while mag < target * 0.99:
            mag = min(target, mag * 8)
            self.s.set(mag=mag, _reason=f"zoom on the region's centre: features repeat every {rep / ro['pixel']:.0f} px, too small to measure")
            focus = focus_sweep(self.s, focus, max(f["fine_step"] * 300 / mag * 10, 2e-7), f["n"], f["rsize"])

    def target_mag(self, repeat: float | None) -> float:
        """Big enough that one feature spans px_per_feature pixels, small enough to keep MIN_REPEATS repeats in view."""
        if not repeat:
            return MAX_MAG
        want_px = self.r["measure"]["px_per_feature"]
        by_size = 0.127 * want_px / (1024 * 0.5 * repeat)
        by_count = 0.127 / ((MIN_REPEATS + 0.5) * repeat)
        return float(min(by_size, by_count, MAX_MAG))

    def measure_here(self, label: str = "measure") -> Result | None:
        m = self.r["measure"]
        det = self.r["setup"].get("detector")
        self.s.set(dwell=m["dwell"], _reason="slower scan for a cleaner picture to measure")
        img, ro = self.s.acquire(label, _reason=f"picture to measure the {self.spec.quantity}")
        if getattr(self, "roi_m", None):
            img = roi_crop(img, ro["pixel"], self.roi_m, self.roi_off)
        res = measure(img, ro["pixel"], self.spec.quantity, self.spec.phase)
        out = None if res is None else {"value": res.value, "spread": res.spread, "count": res.count, "method": res.method,
                                        "feature_px": round(res.value / ro["pixel"], 1)}
        if res is not None:
            res.notes = f"{res.value / ro['pixel']:.1f} px"
            res.pixel = ro["pixel"]
        self.note(label, f"{res.count} {self.spec.feature}s measured with {res.method}" if res else "no measurement",
                  out, "ok" if res and res.count >= m["features_min"] else "warn")
        return res

    def check(self, first: Result) -> tuple[float, bool, str]:
        """Measure again at another magnification. Submit only if the two agree."""
        ro = self.s.readouts()
        ratio = self.r["check"]["second_mag_ratio"]
        self.s.set(mag=ro["mag"] * ratio, _reason="second magnification to check the first reading")
        second = self.measure_here("check")
        limit = self.r["check"]["max_disagreement"] * self.tol
        if second is None:
            return first.value, False, "the check picture could not be measured"
        small = min(first.value / first.pixel, second.value / second.pixel)
        if small < MIN_FEATURE_PX:
            return first.value, False, f"features span only {small:.1f} px: too small to trust, zoom in further"
        diff = abs(first.value - second.value) / first.value
        value = (first.value * first.count + second.value * second.count) / (first.count + second.count)
        if diff <= limit:
            return value, True, f"two magnifications agree within {diff:.2%} (limit {limit:.2%})"
        return value, False, f"two magnifications differ by {diff:.2%} (limit {limit:.2%})"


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
