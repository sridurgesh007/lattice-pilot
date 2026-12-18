"""How picture offsets turn into stage moves, measured rather than assumed.

The organisers' formula (stage = stage - offset * pixel) holds only with no stage rotation and no scan rotation.
A scored start may rotate the stage (e.g. 67 deg) or the scan, and then a move "to the left of the picture" goes
somewhere else. calibrate() makes two small known stage moves, measures how the picture shifted (phase correlation),
and keeps the 2x2 map between them. Every conversion from a picture offset to a stage move goes through to_stage().
"""
from __future__ import annotations

import math

import cv2
import numpy as np

DEFAULT = np.eye(2)      # picture shift per stage move, in pixels per pixel-size: content follows the stage (docs)


def model(session) -> np.ndarray:
    """The map from a stage move (in units of the pixel size) to the picture shift (pixels)."""
    return getattr(session, "motion", None) if getattr(session, "motion", None) is not None else DEFAULT


def to_stage(session, du: float, dv: float, pixel: float) -> tuple[float, float]:
    """Stage move [m] that shifts the picture content by (-du, -dv) pixels, i.e. brings the point at offset (du, dv)
    from the centre to the centre."""
    m = model(session)
    d = np.linalg.solve(m, np.array([-du, -dv], float)) * pixel
    return float(d[0]), float(d[1])


def rotated(readouts: dict) -> bool:
    st = readouts.get("stage") or {}
    return abs(float(st.get("rot") or 0.0)) > 0.01


def _shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """How far the content moved from a to b (pixels), with the correlation peak as a confidence."""
    def prep(x):
        x = x.astype(np.float32)
        lo, hi = np.percentile(x, (1, 99))
        x = np.clip((x - lo) / max(float(hi - lo), 1e-6), 0, 1).astype(np.float32)
        return cv2.GaussianBlur(x, (0, 0), 1.5).astype(np.float32)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), peak = cv2.phaseCorrelate(prep(a), prep(b), win)
    return float(dx), float(dy), float(peak)


def calibrate(session, step_px: float = 120.0) -> dict:
    """Two small stage moves (x, then y), each step_px pixels, and the picture shift each causes. Sets session.motion.
    Costs 3 pictures and 3 writes. Returns the measured rotation and whether it is trustworthy."""
    a, ro = session.acquire("motion", _reason="picture before a known stage move (calibrate motion)")
    px, x0, y0 = ro["pixel"], ro["stage"]["x"], ro["stage"]["y"]
    d = step_px * px
    session.set(stageX=x0 + d, _reason="known stage move in x, to see which way the picture shifts")
    b, _ = session.acquire("motion", _reason="picture after the x move")
    session.set(stageX=x0, stageY=y0 + d, _reason="known stage move in y")
    c, _ = session.acquire("motion", _reason="picture after the y move")
    session.set(stageY=y0, _reason="back to the start")
    sx = _shift(a, b)
    sy = _shift(a, c)
    m = np.array([[sx[0], sy[0]], [sx[1], sy[1]]]) / step_px
    ok = min(sx[2], sy[2]) > 0.05 and 0.5 < abs(np.linalg.det(m)) < 2.0
    if ok:
        session.motion = m
    angle = math.degrees(math.atan2(m[1, 0], m[0, 0])) if ok else None
    return {"ok": bool(ok), "map": [[round(v, 3) for v in row] for row in m.tolist()], "rotation_deg": None if angle is None else round(angle, 1),
            "peaks": [round(sx[2], 3), round(sy[2], 3)], "used": "measured" if ok else "the docs' formula (no rotation)"}
