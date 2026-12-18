"""Parts of a comb-like structure: find the stripes, outline each one, and group them by what they are attached to.

General, not MEMS-only: any set of parallel stripes that reach in from two opposite sides (comb fingers,
interdigitated electrodes, alternating tracks) is split into two groups by the side each stripe is attached to.
Measurements between parts use edge positions on the raw picture; SAM outlines only decide which stripe is which.

Lines are expected to run left to right (straighten the scan first). A stripe is "attached" on a side when its
bright run reaches the edge of the box on that side and continues beyond it; its free end (tip) is inside the box.
"""
from __future__ import annotations

import numpy as np

from .edges import fit_edge
from .measure import half_level_edge


def stripe_rows(img: np.ndarray, box, phase: str = "bright") -> list[dict]:
    """Bright (or dark) stripes running left to right inside box [x, y, w, h], with sub-pixel top and bottom edges."""
    x, y, w, h = (int(round(v)) for v in box)
    H, W = img.shape[:2]
    x0, x1 = max(0, x + int(0.3 * w)), min(W, x + int(0.7 * w))         # the middle of the comb: every finger crosses it
    y0, y1 = max(0, y), min(H, y + h)
    prof = img[y0:y1, x0:x1].astype(np.float64).mean(1)
    if phase == "dark":
        prof = prof.max() + prof.min() - prof
    sm = np.convolve(prof, np.ones(3) / 3, mode="same")
    lo, hi = np.percentile(sm[3:-3], (10, 90))
    if hi - lo <= 0:
        return []
    above = sm > (lo + hi) / 2
    flips = np.flatnonzero(above[1:] != above[:-1])
    flips = flips[(flips > 3) & (flips < len(sm) - 4)]
    if len(flips) < 2:
        return []
    bounds = [3] + list(flips + 1) + [len(sm) - 3]
    edges = []
    for i, f in enumerate(flips):
        half = max(2.0, min(np.diff(flips).min() / 2.0, 20.0))
        e = fit_edge(sm, f + 0.5, half) or half_level_edge(sm, int(f), (bounds[i], bounds[i + 1]), (bounds[i + 1], bounds[i + 2]))
        edges.append(e)
    out = []
    for e1, e2 in zip(edges, edges[1:]):
        if e1 and e2 and e1.rising and not e2.rising:
            top, bot = y0 + e1.position_px, y0 + e2.position_px
            out.append({"top": top, "bottom": bot, "centre": (top + bot) / 2, "width_px": bot - top,
                        "sigma_px": float(np.hypot(e1.sigma_px, e2.sigma_px))})
    return out


def _run_ends(row: np.ndarray, start: int, level: float) -> tuple[int, int]:
    """Left and right ends of the bright run through `start` in a 1D intensity row."""
    on = row > level
    if not on[start]:
        near = np.flatnonzero(on)
        if near.size == 0:
            return start, start
        start = int(near[np.argmin(np.abs(near - start))])
    left = start
    while left > 0 and on[left - 1]:
        left -= 1
    right = start
    while right < len(on) - 1 and on[right + 1]:
        right += 1
    return left, right


def attachment(img: np.ndarray, box, stripes: list[dict], segment=None) -> list[dict]:
    """Which side each stripe is attached to: 'left', 'right', 'both' or 'none'.

    Two readings: the bright run along the stripe's middle row decides, and, when `segment` is given, the extent of a
    SAM outline from one click on the stripe is a cross-check ('agreed' when both say the same).
    segment(x, y) -> (mask as bool array, score) or None.
    """
    x, y, w, h = (int(round(v)) for v in box)
    H, W = img.shape[:2]
    margin = max(3, int(0.04 * w))
    xl, xr = int(x) + margin, int(x + w) - margin
    xm = int(x + w / 2)
    out = []
    k = max(5, int(0.05 * w) | 1)                    # smooth along the stripe: noise averages out, the ends stay
    for n, s in enumerate(stripes):
        r0, r1 = int(np.ceil(s["top"] + 1)), int(np.floor(s["bottom"] - 1))
        if r1 <= r0:
            r0, r1 = int(s["centre"]), int(s["centre"]) + 1
        row = np.convolve(img[r0:r1 + 1].astype(np.float64).mean(0), np.ones(k) / k, mode="same")
        # the gap beside it (between this stripe and the next one, or the previous one at the end)
        g0, g1 = (s["bottom"], stripes[n + 1]["top"]) if n + 1 < len(stripes) else (stripes[n - 1]["bottom"], s["top"])
        g0, g1 = int(np.ceil(g0 + 1)), int(np.floor(g1 - 1))
        gap = np.convolve(img[g0:max(g0 + 1, g1 + 1)].astype(np.float64).mean(0), np.ones(k) / k, mode="same")
        level = (np.median(row[xm - w // 8: xm + w // 8]) + np.median(gap[xm - w // 8: xm + w // 8])) / 2
        a, b = _run_ends(row, xm, level)
        side_p = {(True, False): "left", (False, True): "right", (True, True): "both"}.get((a <= xl, b >= xr), "none")
        item = {**s, "run_px": [a, b], "by_profile": side_p}
        if segment is not None:
            got = segment(xm, s["centre"])
            if got is not None:
                m, score = got
                cols = np.flatnonzero(m[int(s["centre"])])
                if cols.size:
                    sa, sb = int(cols.min()), int(cols.max())
                    side_s = {(True, False): "left", (False, True): "right", (True, True): "both"}.get((sa <= xl, sb >= xr), "none")
                    item.update(by_sam=side_s, sam_score=round(float(score), 3), sam_run_px=[sa, sb])
        # The profile decides; SAM is a cross-check. Only a confident SAM outline on the opposite single side makes the
        # label unsure (an outline spilling over both sides says nothing: thin noisy parts often do that).
        sam, score = item.get("by_sam"), item.get("sam_score", 0.0)
        opposite = {item["by_profile"], sam} == {"left", "right"}
        item["side"] = "unsure" if (opposite and score >= 0.8) else item["by_profile"]
        item["agreed"] = sam == item["by_profile"]
        out.append(item)
    return out


def perforation(img: np.ndarray, box, side: str) -> float:
    """How strongly the body just outside the box on one side shows a regular grid (a perforated moving plate does):
    the strongest non-central peak of its 2D spectrum, relative to the spectrum's median. Higher = more regular."""
    x, y, w, h = (int(round(v)) for v in box)
    H, W = img.shape[:2]
    band = int(0.8 * w)
    xs = (max(0, x - band), max(0, x - 2)) if side == "left" else (min(W, x + w + 2), min(W, x + w + band))
    if xs[1] - xs[0] < 24:
        return 0.0
    a = img[max(0, y):min(H, y + h), xs[0]:xs[1]].astype(np.float64)
    a = (a - a.mean()) * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    f = np.abs(np.fft.fftshift(np.fft.fft2(a)))
    cy, cx = f.shape[0] // 2, f.shape[1] // 2
    f[cy - 2:cy + 3, :] = 0                                    # stripes and gradients are not a grid
    f[:, cx - 2:cx + 3] = 0
    return round(float(f.max() / max(np.median(f), 1e-9)), 1)


def group_measure(labelled: list[dict], group: str, quantity: str, pixel: float) -> dict | None:
    """pitch: centre to centre between neighbouring members of `group` (one other stripe between them).
    gap: for each member, the narrower of its two gaps to the neighbouring stripes. width: member widths.
    Returns value [m], spread [m], count, and the stripes used."""
    seq = labelled
    idx = [i for i, s in enumerate(seq) if s["side"] == group]
    other = {"left": "right", "right": "left"}[group]
    vals = []
    if quantity == "pitch":
        for i, j in zip(idx, idx[1:]):
            if j - i == 2 and seq[i + 1]["side"] == other:           # skip exactly one finger of the other side
                vals.append((seq[j]["centre"] - seq[i]["centre"]) * pixel)
    elif quantity == "gap":
        for i in idx:
            # the neighbours of a member are the other set's fingers, whether their anchor is seen ("left"/"right")
            # or they run past both edges of the view ("both")
            if 0 < i < len(seq) - 1 and seq[i - 1]["side"] not in (group, "none") and seq[i + 1]["side"] not in (group, "none"):
                vals.append(min(seq[i]["top"] - seq[i - 1]["bottom"], seq[i + 1]["top"] - seq[i]["bottom"]) * pixel)
    elif quantity == "width":
        vals = [seq[i]["width_px"] * pixel for i in idx]
    if not vals:
        return None
    v = np.array(vals)
    keep = np.abs(v - np.median(v)) < 0.15 * np.median(v)
    v = v[keep]
    if v.size == 0:
        return None
    return {"value": float(np.median(v)), "spread": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
            "count": int(v.size), "group": group, "stripes": len(seq), "members": len(idx)}
