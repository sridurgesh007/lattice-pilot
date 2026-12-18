"""From a region drawn on one picture to the microscope looking at it: centre, zoom, focus, take a picture, and
check by matching that the region really is in the middle. Repeating patterns can match one period away, so an
arrival is reported as confirmed only when the best match clearly beats every other place.
"""
from __future__ import annotations

import cv2
import numpy as np

MAX_MAG, MIN_MAG = 300000, 100
MIN_SOURCE_PX = 24        # a region narrower than this in the source picture cannot be matched reliably
CLEAR_MARGIN = 0.08       # the best match must beat the runner-up (a different place) by this much


def plan_view(bbox_px, src_w: int, src_h: int, src_px: float, src_stage: dict, fill: float, session=None) -> dict:
    """Stage position and magnification that put the region in the middle, filling `fill` of the view."""
    x, y, w, h = bbox_px
    u, v = x + w / 2, y + h / 2
    width_m, height_m = w * src_px, h * src_px
    hfw = max(width_m / fill, height_m / fill * src_w / src_h)
    mag = float(np.clip(0.127 / hfw, MIN_MAG, MAX_MAG))
    from ..pipeline.motion import to_stage
    dx, dy = to_stage(session, u - src_w / 2, v - src_h / 2, src_px)
    return {"stageX": src_stage["x"] + dx, "stageY": src_stage["y"] + dy,
            "mag": mag, "size_m": [width_m, height_m], "centre_px": [u, v]}


def _norm(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, (1, 99))
    return np.clip((a - lo) / max(float(hi - lo), 1e-6), 0, 1).astype(np.float32)   # matchTemplate needs float32


def locate(src: np.ndarray, bbox_px, src_px: float, new: np.ndarray, new_px: float) -> dict:
    """Where the region's centre landed in the new picture, by normalised correlation at the source's pixel size."""
    x, y, w, h = bbox_px
    if min(w, h) < MIN_SOURCE_PX:
        return {"status": "not_confirmed", "why": f"the region was only {min(w, h):.0f} px wide in the source picture",
                "offset_px": None}
    H, W = src.shape
    mx, my = 0.25 * w, 0.25 * h                         # some surroundings make the match more specific
    x0, y0 = int(max(0, x - mx)), int(max(0, y - my))
    x1, y1 = int(min(W, x + w + mx)), int(min(H, y + h + my))
    k = new_px / src_px                                   # < 1 when the new picture is more magnified
    small = cv2.resize(_norm(new), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    tpl = _norm(src)[y0:y1, x0:x1]
    # The new view shows less than the source around the region: trim the template to fit with room to slide.
    th, tw = min(tpl.shape[0], int(small.shape[0] * 0.85)), min(tpl.shape[1], int(small.shape[1] * 0.85))
    cy, cx = int(y + h / 2) - y0, int(x + w / 2) - x0
    ty0, tx0 = int(np.clip(cy - th // 2, 0, tpl.shape[0] - th)), int(np.clip(cx - tw // 2, 0, tpl.shape[1] - tw))
    tpl = tpl[ty0:ty0 + th, tx0:tx0 + tw]
    if tpl.shape[0] < 8 or tpl.shape[1] < 8 or tpl.std() < 1e-3:
        return {"status": "not_confirmed", "why": "too little detail to match", "offset_px": None}
    res = cv2.matchTemplate(small, tpl, cv2.TM_CCOEFF_NORMED)
    _, best, _, at = cv2.minMaxLoc(res)
    blocked = res.copy()
    r = max(3, int(0.3 * min(tw, th)))
    blocked[max(0, at[1] - r):at[1] + r + 1, max(0, at[0] - r):at[0] + r + 1] = -1
    runner_up = float(blocked.max()) if blocked.size else -1.0
    # region centre in the shrunken new picture, then in new pixels
    cu = (at[0] + (int(x + w / 2) - x0 - tx0)) / k
    cv = (at[1] + (int(y + h / 2) - y0 - ty0)) / k
    off = [cu - new.shape[1] / 2, cv - new.shape[0] / 2]
    out = {"offset_px": [round(off[0], 1), round(off[1], 1)], "score": round(float(best), 3), "runner_up": round(runner_up, 3)}
    if best < 0.5:
        return {**out, "status": "not_confirmed", "why": f"weak match ({best:.2f})"}
    if best - runner_up < CLEAR_MARGIN:
        return {**out, "status": "ambiguous", "why": f"another place matches almost as well ({runner_up:.2f} vs {best:.2f}): "
                "the pattern repeats, so the stage reading is trusted for the exact repeat"}
    if runner_up < -0.5:
        return {**out, "status": "confirmed", "why": f"match {best:.2f}; only shifts up to {res.shape[1] // 2 / k:.0f} px "
                "could be tested, so a repeat further away cannot be ruled out"}
    return {**out, "status": "confirmed", "why": f"match {best:.2f}, next best place {runner_up:.2f}"}
