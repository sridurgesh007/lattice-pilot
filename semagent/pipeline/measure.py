"""Measurements on the raw 16-bit picture. Filters may help to find things, never to measure them."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .edges import fit_edge
from .imaging import box_blur


@dataclass
class Result:
    value: float              # metres
    spread: float             # standard deviation of the individual readings
    count: int
    method: str
    notes: str = ""

    @property
    def uncertainty(self) -> float:
        return self.spread / np.sqrt(max(1, self.count))


def line_direction(img: np.ndarray) -> float:
    """Angle of the lines [rad], 0 when they run up and down, from the structure tensor."""
    a = box_blur(img, 1)
    gx, gy = np.gradient(a)[1], np.gradient(a)[0]
    jxx, jyy, jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    return 0.5 * np.arctan2(2 * jxy, jxx - jyy)


def stripes(img: np.ndarray, pixel: float, phase: str) -> Result | None:
    """Widths of bright (or dark) stripes running up and down: edges are fitted to the column average."""
    angle = line_direction(img)
    a = img.astype(np.float64)
    if abs(angle) > np.deg2rad(2):            # straighten tilted lines; small interpolation error, noted
        h, w = a.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), np.rad2deg(angle), 1)
        a = cv2.warpAffine(a, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[h // 6: -h // 6, w // 6: -w // 6]
    prof = a.mean(0)
    if phase == "dark":
        prof = prof.max() + prof.min() - prof
    smooth = np.convolve(prof, np.ones(5) / 5, mode="same")
    lo, hi = np.percentile(smooth[5:-5], (5, 95))
    if hi - lo < 0.05 * 65535:
        return None
    level = (lo + hi) / 2
    above = smooth > level
    flips = np.flatnonzero(above[1:] != above[:-1])
    flips = flips[(flips > 6) & (flips < len(prof) - 7)]
    if len(flips) < 2:
        return None
    gaps = np.diff(flips)
    half = max(3.0, min(gaps.min() / 2.0, 40.0))
    edges = [fit_edge(prof, f + 0.5, half) for f in flips]
    widths = []
    for e1, e2 in zip(edges, edges[1:]):
        if e1 and e2 and e1.rising and not e2.rising:
            widths.append((e2.position_px - e1.position_px) * pixel)
    if len(widths) < 1:
        return None
    w = np.array(widths)
    keep = np.abs(w - np.median(w)) < 0.25 * np.median(w)      # drop a partial stripe at the border
    w = w[keep]
    return Result(float(np.median(w)), float(w.std(ddof=1)) if len(w) > 1 else float("nan"), len(w), "stripe edges",
                  "lines straightened" if abs(angle) > np.deg2rad(2) else "")


def discs(img: np.ndarray, pixel: float, phase: str) -> Result | None:
    """Diameters of round features: radius found along 64 rays from each centre, at the half level."""
    a = img.astype(np.float64)
    if phase == "dark":
        a = a.max() + a.min() - a
    sm = cv2.GaussianBlur(a, (0, 0), 1.5)
    bg, fg = np.percentile(sm, (10, 99))
    mask = (sm > (bg + fg) / 2).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    h, w = a.shape
    diam = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 30 or x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2 or max(bw, bh) > 1.6 * min(bw, bh):
            continue
        cx, cy = cent[i]
        r0 = 0.5 * (bw + bh) / 2
        outside = np.median(sm[max(0, int(cy - 2 * r0)):int(cy + 2 * r0), max(0, int(cx - 2 * r0)):int(cx + 2 * r0)][
            lab[max(0, int(cy - 2 * r0)):int(cy + 2 * r0), max(0, int(cx - 2 * r0)):int(cx + 2 * r0)] == 0])
        inside = sm[int(cy), int(cx)]
        level = (inside + outside) / 2
        radii = []
        for t in np.linspace(0, 2 * np.pi, 64, endpoint=False):
            rs = np.arange(0, 1.8 * r0, 0.25)
            xs, ys = cx + rs * np.cos(t), cy + rs * np.sin(t)
            ok = (xs >= 0) & (xs < w - 1) & (ys >= 0) & (ys < h - 1)
            v = cv2.remap(a.astype(np.float32), xs[ok].astype(np.float32)[None], ys[ok].astype(np.float32)[None], cv2.INTER_LINEAR)[0]
            below = np.flatnonzero(v < level)
            if below.size == 0 or below[0] == 0:
                continue
            j = below[0]
            radii.append(rs[j - 1] + (v[j - 1] - level) / max(v[j - 1] - v[j], 1e-9) * (rs[j] - rs[j - 1]))
        if len(radii) >= 40:
            diam.append(2 * float(np.median(radii)) * pixel)
    if not diam:
        return None
    d = np.array(diam)
    d = d[np.abs(d - np.median(d)) < 0.2 * np.median(d)]
    return Result(float(np.median(d)), float(d.std(ddof=1)) if len(d) > 1 else float("nan"), len(d), "radial half level")


def measure(img: np.ndarray, pixel: float, quantity: str, phase: str) -> Result | None:
    if quantity in ("width", "gap"):
        return stripes(img, pixel, "dark" if quantity == "gap" else phase)
    if quantity == "diameter":
        return discs(img, pixel, phase)
    if quantity == "pitch":
        r = stripes(img, pixel, phase)
        return r                                     # pitch support comes next; flagged by the caller
    raise ValueError(f"cannot measure {quantity} yet")


def repeat_size(img: np.ndarray, pixel: float) -> float | None:
    """Rough size of the repeating structure [m], to choose the magnification for measuring."""
    a = img.astype(np.float64) - img.mean()
    f = np.abs(np.fft.rfft2(a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))))
    f[:3, :3] = 0
    f[-3:, :3] = 0
    iy, ix = np.unravel_index(int(f.argmax()), f.shape)
    fy = iy if iy < a.shape[0] / 2 else iy - a.shape[0]
    k = np.hypot(ix / a.shape[1], fy / a.shape[0])
    return None if k <= 0 else pixel / k
