"""Measurements on the raw 16-bit picture. Filters may help to find things, never to measure them."""
from __future__ import annotations

from dataclasses import dataclass
import math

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
    """Angle of the lines [rad], 0 when they run up and down, from the structure tensor.

    Uses a Gaussian pre-smoothing (sigma=4 px) so row-to-row SEM scan-line noise on noisy BSE
    frames does not dominate gy and falsely report ±90 deg on vertical stripes.
    """
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 3:
        a = a.mean(axis=2)
    a = cv2.GaussianBlur(a, (0, 0), 4.0)
    gx, gy = np.gradient(a)[1], np.gradient(a)[0]
    jxx, jyy, jxy = float((gx * gx).mean()), float((gy * gy).mean()), float((gx * gy).mean())
    return float(0.5 * np.arctan2(2 * jxy, jxx - jyy))


def half_level_edge(prof: np.ndarray, flip: int, before: tuple[int, int], after: tuple[int, int]):
    """Edge where the profile crosses halfway between the plateau on each side.

    Real SEM edges often have a bright rim and a dark shadow, which a clean blurred-step fit rejects. The plateaus are
    the medians of the middle half of the neighbouring segments, so rims and shadows at the ends do not move them.
    """
    def plateau(a, b):
        n = b - a
        if n < 4:
            return None
        return float(np.median(prof[a + n // 4: b - n // 4]))
    p1, p2 = plateau(*before), plateau(*after)
    if p1 is None or p2 is None or abs(p2 - p1) < 1e-9:
        return None
    level = (p1 + p2) / 2
    lo, hi = max(before[0], flip - 12), min(after[1] - 1, flip + 12)
    seg = prof[lo:hi + 1] - level
    sign = np.sign(seg)
    cross = np.flatnonzero(sign[:-1] * sign[1:] < 0)
    if cross.size == 0:
        return None
    j = cross[np.argmin(np.abs(lo + cross - flip))]
    x = lo + j + seg[j] / (seg[j] - seg[j + 1])
    noise = float(np.std(np.diff(prof[before[0]:before[1]]))) / np.sqrt(2) if before[1] - before[0] > 3 else 0.0
    slope = abs(seg[j + 1] - seg[j])
    from .edges import EDGE_FLOOR_PX, Edge
    return Edge(float(x), float(np.hypot(noise / max(slope, 1e-9), EDGE_FLOOR_PX)), float("nan"), bool(p2 > p1))


def stripes(img: np.ndarray, pixel: float, phase: str, return_list: bool = False):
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
    bounds = [6] + list(flips + 1) + [len(prof) - 6]
    fallback = 0
    for i, f in enumerate(flips):
        if edges[i] is None:                  # rim and shadow at the edge: use the half-level crossing instead
            edges[i] = half_level_edge(smooth, int(f), (bounds[i], bounds[i + 1]), (bounds[i + 1], bounds[i + 2]))
            fallback += edges[i] is not None
    widths, centres = [], []
    for e1, e2 in zip(edges, edges[1:]):
        if e1 and e2 and e1.rising and not e2.rising:
            widths.append((e2.position_px - e1.position_px) * pixel)
            centres.append((e1.position_px + e2.position_px) / 2)
    if return_list:
        return list(zip(centres, widths))
    if len(widths) < 1:
        return None
    w = np.array(widths)
    keep = np.abs(w - np.median(w)) < 0.25 * np.median(w)      # drop a partial stripe at the border
    w = w[keep]
    if w.size == 0:
        return None
    notes = ["lines straightened"] if abs(angle) > np.deg2rad(2) else []
    if fallback:
        notes.append(f"{fallback} of {len(edges)} edges by half-level crossing (rim or shadow at the edge)")
    return Result(float(np.median(w)), float(w.std(ddof=1)) if len(w) > 1 else float("nan"), len(w), "stripe edges",
                  "; ".join(notes))


def pattern_region(img: np.ndarray, win: int = 160, step: int = 64):
    """Where a fine repeating pattern of lines is (x, y, w, h), or None. Windows across the picture are each read
    for a period (both orientations); windows with a clear swing whose period agrees with the strongest ones are
    joined into one area."""
    a = img.astype(np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    a = a - np.median(a, axis=1, keepdims=True)
    lo, hi = np.percentile(a, (1, 99))
    rng_ = max(hi - lo, 1e-9)
    H, W = a.shape
    hits = []
    for y in range(0, max(H - win, 0) + 1, step):
        for x in range(0, max(W - win, 0) + 1, step):
            c = a[y:y + win, x:x + win]
            for axis in (0, 1):                      # 0: profile along x (vertical lines), 1: along y
                prof = c.mean(axis)
                got = pattern_period(prof)
                if got is None or got[2] < 4:
                    continue
                per = got[0]
                ph = (np.arange(len(prof)) % per) / per
                b = np.clip((ph * 8).astype(int), 0, 7)
                sw = np.ptp([prof[b == q].mean() for q in range(8) if np.any(b == q)]) / rng_
                if sw >= 0.02:
                    hits.append((sw, per, axis, x, y))
    if not hits:
        return None
    hits.sort(reverse=True)
    top = hits[: max(3, len(hits) // 4)]
    per0, ax0 = float(np.median([h[1] for h in top])), top[0][2]
    keep = [h for h in hits if h[2] == ax0 and abs(h[1] - per0) < 0.05 * per0]
    if len(keep) < 2:
        return None
    xs = [h[3] for h in keep]
    ys = [h[4] for h in keep]
    x0, y0 = min(xs), min(ys)
    return x0, y0, max(xs) + win - x0, max(ys) + win - y0


def stripe_pitch(img: np.ndarray, pixel: float, phase: str) -> Result | None:
    """Pitch of the whole picture; if that finds no regular pattern, of the area where a fine pattern is."""
    first = _stripe_pitch(img, pixel, phase)
    if first is not None and first.count >= 5:
        return first
    # the line direction can be decided by a few long edges (a block's outline) instead of the faint teeth:
    # read straight across both axes and keep a real, regular pattern
    a2 = img.astype(np.float64)
    if a2.ndim == 3:
        a2 = a2.mean(2)
    best = None
    for vertical in (True, False):
        b = a2 - np.median(a2, axis=1, keepdims=True) + np.median(a2) if vertical else a2
        t = b.T if vertical else b
        got = pattern_period(t.mean(1))
        if got is not None and got[2] >= 4 and real_pattern(t, got[0]):
            if best is None or got[2] > best[2]:
                best = got
    if best is not None:
        per, sd, n = best
        return Result(float(per * pixel), float(sd * pixel), n, "pattern period", f"{n} periods, read straight across")
    first = None                                # two or three "stripes" are a block, not a grating
    reg = pattern_region(img)
    if reg is None:
        return first
    x, y, w, h = reg
    inner = _stripe_pitch(img[y:y + h, x:x + w], pixel, phase)
    if inner is not None:
        inner.notes = (inner.notes + "; " if inner.notes else "") + f"read inside the patterned area {list(reg)}"
        return inner
    return first


def _stripe_pitch(img: np.ndarray, pixel: float, phase: str) -> Result | None:
    """Centre-to-centre spacing of adjacent stripes (e.g. grating teeth). Each centre is the midpoint of its two fitted
    edges, so a fixed edge offset cancels. Lines are straightened first, like stripes()."""
    from .parts import stripe_rows
    angle = line_direction(img)                 # 0 when lines run up and down
    a = img.astype(np.float64)
    h, w = a.shape
    vertical = abs(angle) < np.deg2rad(45)
    resid = angle if vertical else angle - np.sign(angle) * np.pi / 2   # the small leftover tilt only
    if abs(resid) > np.deg2rad(1):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), np.rad2deg(resid), 1)
        a = cv2.warpAffine(a, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[h // 8: -h // 8, w // 8: -w // 8]
    if vertical:                                # stripe_rows reads stripes that run left to right
        # scan lines run left to right: removing each line's own brightness offset (charging streaks) cannot move
        # vertical teeth sideways, so it is safe here (never for horizontal stripes)
        a = a - np.median(a, axis=1, keepdims=True) + np.median(a)
        a = a.T
    whole = pattern_period(a.mean(1))           # the period of the whole pattern: works when single teeth are too thin
    def by_pattern():
        if whole is None or whole[2] < 3:
            return None
        per, sd, n = whole
        if not real_pattern(a, per):
            return None
        return Result(float(per * pixel), float(sd * pixel), n, "pattern period", f"{n} periods, autocorrelation")
    st = stripe_rows(a, [0, 0, a.shape[1], a.shape[0]], phase)
    if len(st) < 3:
        return by_pattern()
    c = np.array([x["centre"] for x in st])
    d = np.diff(c)
    if np.std(d) > 0.3 * np.mean(d):                # irregular single stripes (teeth too thin, noise): whole pattern
        return by_pattern()
    keep = np.abs(d - np.median(d)) < 0.2 * np.median(d)          # a missing or split stripe would make a double gap
    d = d[keep]
    if d.size < 2:
        return by_pattern()
    # mean, not median: the spacing of a regular grating is best estimated over all teeth (pixel rounding averages out)
    return Result(float(np.mean(d) * pixel), float(np.std(d, ddof=1) * pixel), int(d.size), "stripe centres",
                  f"{len(st)} stripes, centre to centre")


def real_pattern(a: np.ndarray, period: float) -> bool:
    """A period found in noise is not a grating. Require (1) the same period (within 3%) in both halves of the picture,
    along the stripes, and (2) a clear modulation: the profile folded at the period swings by >= 1% of the picture's
    brightness range (measured: real teeth 2.7-15%, noise 0.2%)."""
    h = a.shape[1] // 2
    halves = [pattern_period(a[:, :h].mean(1)), pattern_period(a[:, h:].mean(1))]
    if any(x is None for x in halves) or any(abs(x[0] - period) > 0.03 * period for x in halves):
        return False
    prof = a.mean(1)
    n = int(len(prof) // period)
    if n < 4:
        return False
    phase = (np.arange(len(prof)) % period) / period
    bins = np.clip((phase * 8).astype(int), 0, 7)
    means = np.array([prof[bins == b].mean() for b in range(8)])
    lo, hi = np.percentile(a, (1, 99))
    return (means.max() - means.min()) >= 0.01 * max(hi - lo, 1e-9)   # teeth swing >= 2.7% of the range, noise ~0.2%


def pattern_period(profile: np.ndarray):
    """Period (pixels) of a repeating profile from its autocorrelation: the first peak gives a guess, then the peaks at
    1, 2, 3 ... periods are refined to sub-pixel and fitted with a line through the origin, so many periods average out.
    Returns (period, uncertainty, number of periods used) or None when the profile is not clearly periodic."""
    p = np.asarray(profile, float)
    n = len(p)
    if n < 32:
        return None
    x = np.arange(n)
    p = p - np.polyval(np.polyfit(x, p, 2), x)          # remove slow brightness changes
    from scipy.ndimage import median_filter
    p = p - median_filter(p, size=min(61, n // 3 * 2 + 1), mode="nearest")   # steps (a block's edge) are not a pattern
    lo_, hi_ = np.percentile(p, (2, 98))
    p = np.clip(p, lo_, hi_)                            # one huge edge spike must not dominate
    p = p * np.hanning(n)
    ac = np.correlate(p, p, "full")[n - 1:]
    ac = ac / max(ac[0], 1e-12)
    # first clear peak after the central one
    lag = None
    for i in range(5, n // 5):                  # a period under 5 px is pixel noise; at least 5 periods must fit
        if ac[i] > ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > 0.3:
            lag = i
            break
    if lag is None:
        return None
    peaks = []
    for k in range(1, n // lag - 1):
        c = int(round(k * lag if not peaks else k * (peaks[-1][1] / peaks[-1][0])))
        lo, hi = max(1, c - lag // 3), min(n - 2, c + lag // 3)
        if hi <= lo:
            break
        j = lo + int(np.argmax(ac[lo:hi + 1]))
        if ac[j] < 0.1:
            break
        d = ac[j - 1] - 2 * ac[j] + ac[j + 1]
        off = 0.5 * (ac[j - 1] - ac[j + 1]) / d if d < 0 else 0.0
        peaks.append((k, j + off))
        if len(peaks) >= 12:
            break
    if len(peaks) < 4:
        return None
    k = np.array([q[0] for q in peaks], float)
    pos = np.array([q[1] for q in peaks])
    per = float((k @ pos) / (k @ k))                    # line through the origin
    resid = pos - per * k
    sd = float(np.sqrt(np.sum(resid ** 2) / max(len(k) - 1, 1)) / np.sqrt(k @ k))
    return per, sd, len(peaks)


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


def measure(img: np.ndarray, pixel: float, quantity: str, phase: str, method: str | None = None,
            band: int | None = None, outer: bool | None = None) -> Result | None:
    if method in (None, "default"):
        method = None
    if method == "band" and band:
        from .shapes import measure_in_band
        return measure_in_band(img, pixel, int(band), "dark" if quantity == "gap" else phase)
    if method == "envelope":
        from .shapes import envelope_diameter
        return envelope_diameter(img, pixel, phase)
    if method == "square":
        from .shapes import square_side
        return square_side(img, pixel, phase, outer=bool(outer) if outer is not None else True)
    if method == "lattice":
        return lattice_period(img, pixel)
    if method == "gap_families":
        return gap_families(img, pixel)
    if method == "tilt_width":
        from .shapes import tilt_profile_bands
        tb = tilt_profile_bands(img, pixel, phase=phase)
        if tb is None:
            return None
        r = Result(tb["total_width_m"], tb["spread_m"], tb["count"], "tilt total width (top + sidewall)",
                   f"top {tb['top_width_m']*1e9:.1f} nm, sidewall {tb['sidewall_band_m']*1e9:.1f} nm ({tb['sidewall_side']})")
        r.feature_m = tb["total_width_m"]
        r.feature_px = tb["total_width_m"] / pixel
        return r
    if quantity in ("width", "gap"):
        return stripes(img, pixel, "dark" if quantity == "gap" else phase)
    if quantity == "diameter":
        return discs(img, pixel, phase)
    if quantity == "pitch":
        lat = lattice_period(img, pixel)
        got = stripe_pitch(img, pixel, phase)
        # If 2-D lattice spectrum is decisive (high SNR & strong autocorrelation), prefer it over a noisy 1-D pattern_period
        if lat is not None and (got is None or ("pattern period" in got.method and lat.count >= 6)):
            return lat
        if got is not None:
            return got
        if lat is not None:
            return lat
        ps = profile_stripes(img, pixel, phase)
        if ps and ps["n"] >= 6:
            got = Result(ps["period_m"], ps["period_m"] * 0.01, ps["n"], "averaged profile period")
            got.feature_m = ps["period_m"]
            got.feature_px = ps["period_m"] / pixel
        return got
    if quantity == "duty":
        return duty(img, pixel, phase)
    raise ValueError(f"cannot measure {quantity} yet")


def duty(img: np.ndarray, pixel: float, phase: str = "bright") -> Result | None:
    """Duty cycle of a line grating: the width of one tooth (the `phase` stripes, edge to edge at half level) over the
    centre-to-centre pitch, both from the same picture. Dimensionless; `feature_m` keeps the tooth width so the
    pixel-size checks still see the real feature."""
    a = img.astype(np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    if abs(line_direction(a)) < np.deg2rad(45):          # teeth run up and down: scan-line (charging) offsets
        a = a - np.median(a, axis=1, keepdims=True) + np.median(a)   # cannot move them sideways, so remove them
    got = stripes(a, pixel, phase, return_list=True)
    if not got or len(got) < 4:
        return None
    got = sorted(got)
    c = np.array([x[0] for x in got])
    w = np.array([x[1] for x in got])
    d = np.diff(c)
    med = np.median(d)
    ok = np.abs(d - med) < 0.2 * med                     # a missing or split tooth would make a double spacing
    if ok.sum() < 3:
        return None
    period = float(np.mean(d[ok]) * pixel)
    wk = w[np.abs(w - np.median(w)) < 0.25 * np.median(w)]
    if wk.size < 3 or period <= 0:
        return None
    ratio = wk / period
    r = Result(float(np.median(ratio)), float(ratio.std(ddof=1)), int(wk.size), "duty (tooth width / pitch)",
               f"tooth {np.median(wk) * 1e9:.1f} nm over pitch {period * 1e9:.1f} nm")
    r.feature_m = float(np.median(wk))
    return r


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


def stripe_edge_variants(img: np.ndarray, pixel: float, phase: str) -> dict | None:
    """Stripe width under four edge definitions (ISO 21466 style top/middle/bottom thinking):
    rim = bright edge peak, maxgrad = steepest slope, half = half-level crossing (the default), groove = dark minimum
    just outside. Each edge is found near the default edge, so all four use the same stripes."""
    a = img.astype(np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    if np.var(a.mean(1)) > np.var(a.mean(0)):        # stripes run left to right: read across rows
        a = a.T
    prof = a.mean(0)
    if phase == "dark":
        prof = prof.max() + prof.min() - prof
    smooth = np.convolve(prof, np.ones(3) / 3, mode="same")
    grad = np.gradient(smooth)
    lo, hi = np.percentile(smooth[5:-5], (5, 95))
    above = smooth > (lo + hi) / 2
    flips = np.flatnonzero(above[1:] != above[:-1])
    flips = flips[(flips > 8) & (flips < len(prof) - 9)]
    if len(flips) < 2:
        return None
    k = int(max(3, min(np.diff(flips).min() * 0.35, 25)))

    def sub(y, j):
        if 0 < j < len(y) - 1:
            d = y[j - 1] - 2 * y[j] + y[j + 1]
            if d != 0:
                return j + 0.5 * (y[j - 1] - y[j + 1]) / d
        return float(j)

    bounds = [6] + list(flips + 1) + [len(prof) - 6]
    marks = []
    for i, f in enumerate(flips):
        rising = smooth[min(f + 2, len(prof) - 1)] > smooth[max(f - 1, 0)]
        half = half_level_edge(smooth, int(f), (bounds[i], bounds[i + 1]), (bounds[i + 1], bounds[i + 2]))
        if half is None:
            marks.append(None)
            continue
        x = half.position_px
        lo_i, hi_i = max(1, int(x) - k), min(len(prof) - 2, int(x) + k)
        bright_side = np.arange(int(x), hi_i + 1) if rising else np.arange(lo_i, int(x) + 1)
        dark_side = np.arange(lo_i, int(x) + 1) if rising else np.arange(int(x), hi_i + 1)
        rim = sub(smooth, int(bright_side[np.argmax(smooth[bright_side])]))
        groove = sub(smooth, int(dark_side[np.argmin(smooth[dark_side])]))
        a0, a1 = sorted((int(round(rim)), int(round(groove))))
        g = np.abs(grad[a0:a1 + 1])
        mg = sub(np.abs(grad), a0 + int(np.argmax(g))) if g.size else x
        marks.append({"rising": rising, "rim": rim, "maxgrad": mg, "half": x, "groove": groove})
    out = {}
    for key in ("rim", "maxgrad", "half", "groove"):
        w = [(m2[key] - m1[key]) * pixel for m1, m2 in zip(marks, marks[1:])
             if m1 and m2 and m1["rising"] and not m2["rising"]]
        w = np.array(w)
        if w.size:
            w = w[np.abs(w - np.median(w)) < 0.25 * np.median(w)]
        out[key] = {"value": float(np.median(w)) if w.size else None, "count": int(w.size),
                    "spread": float(w.std(ddof=1)) if w.size > 1 else None}
    return out


def centred_gap(img: np.ndarray, pixel: float, expect: float | None = None) -> Result | None:
    """The dark gap nearest the middle of the view (the close view is centred on it), averaged along its whole
    length. With an expected width, gaps far from it (a neighbouring wide gap) are ignored."""
    got = stripes(img, pixel, "dark", return_list=True)
    if not got:
        return None
    a = img.astype(np.float64)
    vertical = abs(line_direction(a)) < np.deg2rad(45)
    mid = (a.shape[1] if vertical else a.shape[0]) / 2
    cands = [(abs(c - mid), w) for c, w in got if expect is None or 0.5 * expect <= w <= 1.6 * expect]
    if not cands:
        return None
    d, w = min(cands)
    others = [x for _, x in cands]
    r = Result(float(w), float(np.std(others, ddof=1)) if len(others) > 1 else float("nan"), max(1, len(others)),
               "gap nearest the centre", f"{len(cands)} gap(s) of the expected size in view")
    return r


def gap_families(img: np.ndarray, pixel: float) -> Result | None:
    """Gaps between interleaved lines alternate narrow, wide, narrow... Read every dark gap in order across the lines,
    split the two alternating families and report the narrow one: in an interleaved comb each finger has one gap of each
    family beside it, so this is the narrower gap beside any finger, whichever side it belongs to."""
    got = stripes(img, pixel, "dark", return_list=True)
    if not got or len(got) < 3:
        return None
    got = sorted(got)
    w = np.array([x[1] for x in got])
    med = np.median(w)
    if np.any(w > 3 * med):                            # a gap far wider than the rest: open space, not a comb gap
        w = w[w <= 3 * med]
    a, b = w[0::2], w[1::2]
    if len(a) >= 1 and len(b) >= 1 and abs(a.mean() - b.mean()) > 0.08 * min(a.mean(), b.mean()):
        narrow = a if a.mean() < b.mean() else b
        how = f"{len(w)} gaps, alternating {np.mean(a) * 1e6:.3f}/{np.mean(b) * 1e6:.3f} um: the narrow family"
    else:
        narrow = w
        how = f"{len(w)} gaps, all alike"
    if narrow.size < 2:
        return None
    return Result(float(np.median(narrow)), float(narrow.std(ddof=1)), int(narrow.size), "narrow gap family", how)


def _autocorr_1d(sig: np.ndarray) -> np.ndarray:
    """Normalized 1-D autocorrelation R[lag] for lag >= 0, mean-subtracted."""
    x = np.asarray(sig, dtype=np.float64)
    x = x - np.mean(x)
    n = len(x)
    if n < 8:
        return np.zeros(max(n, 1), dtype=np.float64)
    # Unbiased-ish overlap normalization so longer lags (2P, 3P) are not penalized by window taper
    ac = np.correlate(x, x, mode="full")[n - 1:]
    denom = ac[0]
    if denom <= 1e-12:
        return np.zeros(n, dtype=np.float64)
    counts = np.arange(n, 0, -1, dtype=np.float64)
    return (ac / counts) / (denom / n)


def _promote_fundamental_1d(prof: np.ndarray, period_px: float, max_mult: int = 4) -> tuple[float, list[dict]]:
    """Check if `period_px` is a harmonic (1/2, 1/3, 1/4) of a longer true fundamental using 1-D autocorrelation."""
    ac = _autocorr_1d(prof)
    n = len(ac)
    def _ac_at(p: float) -> float:
        i = int(round(p))
        if i < 2 or i >= n - 2:
            return -1.0
        lo, hi = max(1, i - 2), min(n - 1, i + 3)
        return float(np.max(ac[lo:hi]))

    base_ac = _ac_at(period_px)
    cands = [{"multiple": 1, "period_px": round(period_px, 3), "ac": round(base_ac, 3)}]
    best_p, best_ac = period_px, base_ac
    for m in range(2, max_mult + 1):
        pc = period_px * m
        if pc > n / 2.8:
            break
        v = _ac_at(pc)
        cands.append({"multiple": m, "period_px": round(pc, 3), "ac": round(v, 3)})
        if v > best_ac + 0.05 and v > 0.15:
            best_p, best_ac = pc, v
    return best_p, cands


def profile_stripes(img: np.ndarray, pixel: float, phase: str = "bright", period_m: float | None = None,
                    expected_min: float | None = None, expected_max: float | None = None):
    """Widths and period of stripes from ONE averaged profile across them: every line along the stripes is averaged
    first, so very noisy pictures still give clean edges. Returns dict(width_m, gap_m, period_m, duty, n) or None."""
    a = img.astype(np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    ang = line_direction(a)
    if abs(ang) < np.deg2rad(45):                 # stripes run up and down: average each column
        a = a - np.median(a, axis=1, keepdims=True)
        prof = a.mean(axis=0)
    else:                                          # stripes run left-right: average each row
        a = a - np.median(a, axis=0, keepdims=True)
        prof = a.mean(axis=1)
    n0 = len(prof)
    if n0 < 40:
        return None
    from scipy.ndimage import uniform_filter1d, gaussian_filter1d
    x = prof - uniform_filter1d(prof, max(n0 // 3, 9), mode="nearest")
    f = np.abs(np.fft.rfft(x * np.hanning(n0)))
    f[:4] = 0                                       # A8-2: allow >= 4 periods in view (e.g. spiral turns)
    kk = np.arange(len(f))
    if period_m:                                    # only look near the expected period (noise has its own peaks)
        want = n0 * pixel / period_m
        f = np.where((kk > want / 1.4) & (kk < want * 1.4), f, 0)
    elif expected_min and expected_max:
        k_lo = max(4.0, n0 * pixel / expected_max)
        k_hi = min(len(f) - 1, n0 * pixel / expected_min)
        if k_hi > k_lo:
            f = np.where((kk >= k_lo) & (kk <= k_hi), f, 0)
    k = int(np.argmax(f))
    if k < 4 or f[k] <= 0:
        return None
    period_px = n0 / k
    if k + 1 < len(f):                              # parabolic refinement of the peak
        y0, y1, y2 = f[k - 1], f[k], f[k + 1]
        den = y0 - 2 * y1 + y2
        if den != 0:
            period_px = n0 / (k + 0.5 * (y0 - y2) / den)
    if not period_m and not (expected_min and expected_max):
        period_px, _ = _promote_fundamental_1d(x, period_px, max_mult=4)
    if period_px < 6:
        return None
    s = gaussian_filter1d(x, max(period_px / 12, 0.6))
    up = 10
    xs = np.interp(np.arange(0, n0 - 1, 1 / up), np.arange(n0), s)
    if phase != "bright":
        xs = -xs
    P = int(round(period_px * up))
    fr, widths = [], []
    for i0 in range(0, len(xs) - P, P):
        seg = xs[i0:i0 + P]
        lo, hi = np.percentile(seg, 10), np.percentile(seg, 90)
        if hi - lo <= 0:
            continue
        fr.append(float(np.mean(seg > (lo + hi) / 2)))
    if len(fr) < 3:
        return None
    fr = np.array(fr)
    med = float(np.median(fr))
    good = fr[np.abs(fr - med) < 0.15]
    duty = float(np.mean(good)) if len(good) >= 3 else med
    per = period_px * pixel
    return {"duty": duty, "width_m": duty * per, "gap_m": (1 - duty) * per, "period_m": per,
            "n": int(len(good)), "spread": float(np.std(good)) if len(good) > 1 else 0.0}


def lattice_candidates(img: np.ndarray, pixel: float, period_m: float | None = None,
                       expected_min: float | None = None, expected_max: float | None = None) -> tuple[Result | None, list[dict]]:
    """Find the 2-D periodic fundamental and return (best_result, candidate_list).

    A8-2 harmonic fix:
    - Lowers minimum frequency cutoff from 12 to 4 periods in view so coarse patterns (e.g. spiral turns) are not zeroed out.
    - Evaluates multiples m = 1, 2, 3, 4 (P, 2P, 3P, 4P) using both 2-D spectral SNR at k/m and 1-D autocorrelation
      along the wavevector direction, promoting the true fundamental when FFT locked onto a harmonic.
    - Returns all candidates so `analyze` can show P, 2P, 3P, 4P with their scores.
    """
    a = img.astype(np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    H, W = a.shape
    n = min(H, W)
    a = a[(H - n) // 2:(H - n) // 2 + n, (W - n) // 2:(W - n) // 2 + n]
    # Remove slow illumination ramp / large block shading so low-k (k=4..10) DC leakage cannot fake a period
    a = a - cv2.GaussianBlur(a, (0, 0), max(8.0, n / 12.0))
    a = a - a.mean()
    win = np.outer(np.hanning(n), np.hanning(n))
    P_raw = np.abs(np.fft.fftshift(np.fft.fft2(a * win))) ** 2
    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(yy - c, xx - c)
    lo, hi = 4.0, n / 5.0                           # A8-2: >= 4 periods in view, >= 5 px per period
    if period_m:
        want = n * pixel / period_m
        lo, hi = max(lo, want / 1.4), min(hi, want * 1.4)
    elif expected_min and expected_max:
        lo = max(lo, n * pixel / expected_max)
        hi = min(hi, n * pixel / expected_min)
    P_mask = np.where((r >= lo) & (r <= hi), P_raw, 0.0)
    if P_mask.max() <= 0:
        return None, []

    def _refine_peak(P_arr: np.ndarray, cy_p: int, cx_p: int) -> tuple[float, float, float]:
        y0, x0 = max(cy_p - 1, 0), max(cx_p - 1, 0)
        blk = P_arr[y0:cy_p + 2, x0:cx_p + 2]
        s_blk = float(blk.sum())
        if s_blk <= 0:
            return float(cy_p), float(cx_p), 0.0
        gy, gx = np.mgrid[y0:y0 + blk.shape[0], x0:x0 + blk.shape[1]]
        py, px_ = float((blk * gy).sum() / s_blk), float((blk * gx).sum() / s_blk)
        k_val = float(np.hypot(py - c, px_ - c))
        ring = P_raw[(r >= max(2.0, k_val - 3.0)) & (r <= k_val + 3.0)]
        med_ring = float(np.median(ring[ring > 0])) if np.any(ring > 0) else 0.0
        snr_val = float(P_arr[cy_p, cx_p] / (med_ring + 1e-12)) if med_ring > 0 else 0.0
        return py, px_, snr_val

    iy, ix = np.unravel_index(int(np.argmax(P_mask)), P_mask.shape)
    py1, px1, snr1 = _refine_peak(P_mask, iy, ix)
    k1 = float(np.hypot(py1 - c, px1 - c))
    if k1 <= 0 or snr1 < 6.0:
        return None, []

    # Square-lattice de-diagonalization: if argmax picked the (1,1) diagonal peak at |k| = sqrt(2) * k_axis,
    # the two orthogonal principal-axis peaks sit at ±45° and radius k1 / sqrt(2):
    #   a = ((kx1 - ky1)/2, (kx1 + ky1)/2),  b = ((kx1 + ky1)/2, (ky1 - kx1)/2).
    # Promote to the stronger principal axis whenever the axis peak(s) are clearly present.
    ky1, kx1 = py1 - c, px1 - c
    k_axis_exp = k1 / math.sqrt(2.0)
    if k_axis_exp >= 3.0:
        axis_hits = []
        for a_ky, a_kx in (((kx1 + ky1) / 2.0, (kx1 - ky1) / 2.0),
                           ((ky1 - kx1) / 2.0, (kx1 + ky1) / 2.0)):
            ty, tx = int(round(c + a_ky)), int(round(c + a_kx))
            if not (2 <= ty < n - 2 and 2 <= tx < n - 2):
                continue
            sub = P_raw[ty - 2:ty + 3, tx - 2:tx + 3]
            ly, lx = np.unravel_index(int(np.argmax(sub)), sub.shape)
            py_a, px_a, snr_a = _refine_peak(P_raw, ty - 2 + ly, tx - 2 + lx)
            k_a = float(np.hypot(py_a - c, px_a - c))
            if abs(k_a - k_axis_exp) <= 0.08 * k_axis_exp:
                axis_hits.append((snr_a, py_a, px_a, k_a))
        if axis_hits:
            axis_hits.sort(reverse=True)
            best_snr_a, py_a, px_a, k_a = axis_hits[0]
            both_present = (len(axis_hits) == 2 and axis_hits[1][0] >= 6.0 and best_snr_a >= max(8.0, 0.05 * snr1))
            single_strong = (best_snr_a >= max(12.0, 0.15 * snr1) and abs(k_a - k_axis_exp) <= 0.05 * k_axis_exp)
            if both_present or single_strong:
                py1, px1, snr1, k1 = py_a, px_a, best_snr_a, k_a

    # Build 1-D profile perpendicular to the grating/lattice wavevector for autocorrelation verification
    ang_deg = float(np.rad2deg(np.arctan2(py1 - c, px1 - c)))
    if abs(ang_deg) > 1.0:
        rot_m = cv2.getRotationMatrix2D((n / 2.0, n / 2.0), ang_deg, 1.0)
        aligned = cv2.warpAffine(a, rot_m, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        m_crop = n // 8
        prof_1d = aligned[m_crop:-m_crop, m_crop:-m_crop].mean(axis=0)
    else:
        prof_1d = a.mean(axis=0)
    ac = _autocorr_1d(prof_1d)

    def _ac_score(p_px: float) -> float:
        idx = int(round(p_px))
        if idx < 2 or idx >= len(ac) - 2:
            return -1.0
        return float(np.max(ac[max(1, idx - 2):min(len(ac) - 1, idx + 3)]))

    ky1, kx1 = py1 - c, px1 - c
    p1_px = n / k1
    candidates: list[dict] = []
    for m in (1, 2, 3, 4):
        k_m = k1 / m
        p_m_px = p1_px * m
        if k_m < 3.0 or p_m_px > len(ac) / 2.5:
            continue
        # Search small 3x3 window around expected sub-harmonic (c + ky1/m, c + kx1/m) in P_raw
        ty, tx = int(round(c + ky1 / m)), int(round(c + kx1 / m))
        w0y, w1y = max(0, ty - 2), min(n, ty + 3)
        w0x, w1x = max(0, tx - 2), min(n, tx + 3)
        sub = P_raw[w0y:w1y, w0x:w1x]
        if sub.size == 0:
            continue
        ly, lx = np.unravel_index(int(np.argmax(sub)), sub.shape)
        cy_m, cx_m = w0y + ly, w0x + lx
        py_m, px_m, snr_m = _refine_peak(P_raw, cy_m, cx_m)
        k_ref = float(np.hypot(py_m - c, px_m - c))
        if k_ref <= 0:
            continue
        per_px_ref = n / k_ref
        if m > 1 and abs(per_px_ref - m * p1_px) > 0.08 * (m * p1_px):
            continue
        per_m_ref = per_px_ref * pixel
        ac_m = _ac_score(per_px_ref)
        in_band = True
        if expected_min and expected_max:
            in_band = (expected_min <= per_m_ref <= expected_max)
        candidates.append({
            "multiple": m,
            "period_m": per_m_ref,
            "period_nm": round(per_m_ref * 1e9, 2),
            "period_px": round(per_px_ref, 2),
            "k": round(k_ref, 2),
            "spec_snr": round(snr_m, 1),
            "ac_score": round(ac_m, 3),
            "in_band": in_band,
            "chosen": False,
        })

    if not candidates:
        return None, []

    # Choose best fundamental: require positive autocorrelation (ac >= 0.15) to reject ramps/edges
    valid = [c for c in candidates if c["ac_score"] >= 0.15 and c["spec_snr"] >= 3.0]
    if not valid:
        return None, candidates
    best = valid[0]
    for cand in valid[1:]:
        min_sub_snr = max(6.0, 0.08 * snr1)
        if cand["spec_snr"] >= min_sub_snr and cand["ac_score"] > best["ac_score"] + 0.12:
            best = cand
        elif (expected_min and expected_max) and (not best["in_band"]) and cand["in_band"] and cand["spec_snr"] >= 4.0:
            best = cand

    if best["multiple"] == 1 and best["spec_snr"] < 8.0:
        return None, candidates

    best["chosen"] = True
    per = best["period_m"]
    note_extra = f", promoted {best['multiple']}x fundamental" if best["multiple"] > 1 else ""
    res = Result(per, per * 0.005, int(round(best["k"])),
                 f"2-D lattice spectrum (peak {best['spec_snr']:.0f}x bg, ac {best['ac_score']:.2f}{note_extra})")
    res.feature_m = per
    res.feature_px = per / pixel
    return res, candidates


def lattice_period(img: np.ndarray, pixel: float, period_m: float | None = None,
                   expected_min: float | None = None, expected_max: float | None = None):
    """Period of a 2-D lattice or periodic grating along its principal axis, with harmonic rejection."""
    res, _ = lattice_candidates(img, pixel, period_m=period_m, expected_min=expected_min, expected_max=expected_max)
    return res


def pillar_diameter_folded(img: np.ndarray, pixel: float, phase: str = "bright",
                           period_m: float | None = None) -> Result | None:
    """Fold a 2-D periodic pillar lattice onto one super-clean unit cell template (~sqrt(N) SNR boost),
    then measure the pillar top diameter along 64 rays at half level."""
    lat = lattice_period(img, pixel, period_m)
    if lat is None:
        return None
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    if phase == "dark":
        a = a.max() + a.min() - a
    a = a - np.median(a, axis=1, keepdims=True)
    H, W = a.shape
    per_px = lat.value / pixel
    if per_px < 8:
        return None
    n = min(H, W)
    sq = a[(H - n) // 2:(H - n) // 2 + n, (W - n) // 2:(W - n) // 2 + n]
    sq = sq - sq.mean()
    P = np.abs(np.fft.fftshift(np.fft.fft2(sq * np.outer(np.hanning(n), np.hanning(n))))) ** 2
    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(yy - c, xx - c)
    k_est = n / per_px
    mask = (r >= max(6.0, k_est * 0.8)) & (r <= k_est * 1.2)
    if not mask.any():
        return None
    iy, ix = np.unravel_index(int(np.argmax(np.where(mask, P, 0))), P.shape)
    ang = float(np.arctan2(iy - c, ix - c))
    deg = float(np.rad2deg(ang))
    if abs(deg % 90.0) > 1.0 and abs((deg % 90.0) - 90.0) > 1.0:
        m = cv2.getRotationMatrix2D((W / 2, H / 2), deg, 1.0)
        work = cv2.warpAffine(a, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[H // 8:-H // 8, W // 8:-W // 8]
    else:
        work = a
    wh, ww = work.shape
    cell = int(max(12, round(per_px)))
    ny = int(wh // per_px)
    nx = int(ww // per_px)
    if nx < 3 or ny < 3:
        return None
    acc = np.zeros((cell, cell), dtype=np.float64)
    cnt = 0
    gx, gy = np.meshgrid(np.linspace(0, per_px, cell, endpoint=False),
                         np.linspace(0, per_px, cell, endpoint=False))
    for iy_c in range(ny):
        for ix_c in range(nx):
            mx = (ix_c * per_px + gx).astype(np.float32)
            my = (iy_c * per_px + gy).astype(np.float32)
            if mx.max() < ww - 1 and my.max() < wh - 1:
                acc += cv2.remap(work.astype(np.float32), mx, my, cv2.INTER_LINEAR)
                cnt += 1
    if cnt < 4:
        return None
    tpl = acc / cnt
    outside = float(np.percentile(tpl, 15))
    inside = float(np.percentile(tpl, 98))
    if inside - outside <= 1e-6:
        return None
    level = (inside + outside) / 2.0
    # Roll approximate pillar peak to cell center, then refine with exact above-half-level centroid
    sm_tpl = cv2.GaussianBlur(tpl, (0, 0), max(1.0, cell / 12.0))
    py, px_c = np.unravel_index(int(np.argmax(sm_tpl)), tpl.shape)
    tpl = np.roll(np.roll(tpl, cell // 2 - py, axis=0), cell // 2 - px_c, axis=1)
    mask_hi = tpl > level
    if mask_hi.sum() < 4:
        return None
    gy_c, gx_c = np.mgrid[0:cell, 0:cell]
    w_hi = np.maximum(tpl - level, 0.0) * mask_hi
    cx_loc = float((gx_c * w_hi).sum() / max(w_hi.sum(), 1e-12))
    cy_loc = float((gy_c * w_hi).sum() / max(w_hi.sum(), 1e-12))
    tiled = np.tile(tpl, (3, 3))
    cx, cy = cell + cx_loc, cell + cy_loc
    radii = []
    for t in np.linspace(0, 2 * np.pi, 64, endpoint=False):
        rs = np.arange(0, 0.55 * cell, 0.2)
        xs = (cx + rs * np.cos(t)).astype(np.float32)[None]
        ys = (cy + rs * np.sin(t)).astype(np.float32)[None]
        v = cv2.remap(tiled.astype(np.float32), xs, ys, cv2.INTER_LINEAR)[0]
        below = np.flatnonzero(v < level)
        if below.size == 0 or below[0] == 0:
            continue
        j = int(below[0])
        r_hit = rs[j - 1] + (v[j - 1] - level) / max(v[j - 1] - v[j], 1e-9) * (rs[j] - rs[j - 1])
        radii.append(float(r_hit))
    if len(radii) < 40:
        return None
    rad = np.array(radii)
    scale = per_px / cell
    d_m = 2.0 * float(np.median(rad)) * scale * pixel
    sd_m = 2.0 * float(np.std(rad, ddof=1)) * scale * pixel
    res = Result(d_m, sd_m, cnt, f"folded unit-cell pillar ({cnt} cells)")
    res.feature_m = d_m
    res.feature_px = d_m / pixel
    return res


def structure_snr(img: np.ndarray, pixel: float, period_m: float | None = None) -> float:
    """How strongly a repeating structure (lines, teeth, tracks, a dot grid) stands out of the noise: the strongest
    2-D spectral peak (near the expected period if given) over the median of its ring. ~1-3 = noise only, >= 8 clear."""
    a = img.astype(np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    H, W = a.shape
    n = min(H, W)
    a = a[(H - n) // 2:(H - n) // 2 + n, (W - n) // 2:(W - n) // 2 + n]
    a = a - a.mean()
    P = np.abs(np.fft.fftshift(np.fft.fft2(a * np.outer(np.hanning(n), np.hanning(n))))) ** 2
    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(yy - c, xx - c)
    lo, hi = 6, n / 4
    if period_m:
        want = n * pixel / period_m
        lo, hi = max(lo, want / 1.4), min(hi, want * 1.4)
    m = (r >= lo) & (r <= hi)
    if not m.any():
        return 0.0
    Pm = np.where(m, P, 0)
    iy, ix = np.unravel_index(int(np.argmax(Pm)), P.shape)
    k = r[iy, ix]
    ring = P[(r >= k - 3) & (r <= k + 3)]
    return float(P[iy, ix] / (np.median(ring) + 1e-12))


def edge_blur_nm(img: np.ndarray, pixel: float) -> dict | None:
    """Estimate physical beam blur (equivalent 10%-90% step-edge width in nm) from strong vertical and horizontal edges.

    Uses 16-line strip medians (suppressing shot noise and single-line charging streaks) and 20%-80% crossings
    scaled by 2.5631 / 1.6832 (= 1.5227, exact for a Gaussian PSF) to stay immune to ETD edge rims and noisy tails.
    Returns dict(blur_nm, blur_px, blur_x_nm, blur_y_nm, anisotropy, edges) or None if no strong step edge is present.
    """
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    H, W = a.shape
    if H < 64 or W < 64:
        return None
    p5, p95 = np.percentile(a, (5, 95))
    img_span = float(p95 - p5)
    if img_span < 0.02 * 65535:
        return None

    from scipy.ndimage import gaussian_filter1d
    SCALE_20_80_TO_10_90 = 2.5631 / 1.6832

    def _interp(p: np.ndarray, i: int, lvl: float) -> float:
        i = max(0, min(len(p) - 2, i))
        d = p[i + 1] - p[i]
        if abs(d) < 1e-9:
            return float(i)
        return float(i + (lvl - p[i]) / d)

    def _axis_blur(arr: np.ndarray) -> list[float]:
        # arr has edges running along axis 0 (measuring transition width along axis 1)
        h_, w_ = arr.shape
        strip = 16
        widths_px = []
        for y0 in range(strip, h_ - strip, strip):
            prof = np.median(arr[y0:y0 + strip, :], axis=0)
            sm = gaussian_filter1d(prof, 1.0)
            g = np.gradient(sm)
            # Stay clear of borders
            margin = 36
            if w_ <= 2 * margin + 4:
                continue
            idx = margin + int(np.argmax(np.abs(g[margin:-margin])))
            rising = g[idx] > 0
            # Local plateaus well outside the transition (and outside any narrow ETD rim)
            l_val = float(np.median(prof[idx - 34:idx - 12]))
            r_val = float(np.median(prof[idx + 12:idx + 34]))
            step = (r_val - l_val) if rising else (l_val - r_val)
            if step < 0.20 * img_span:
                continue
            lo_v = l_val if rising else r_val
            lvl20 = lo_v + 0.20 * step
            lvl80 = lo_v + 0.80 * step
            # Walk outward from idx on lightly smoothed profile (sigma=0.5) to bracket 20% and 80%
            p_m = gaussian_filter1d(prof, 0.5)
            if rising:
                k1 = idx
                while k1 > idx - 24 and p_m[k1] > lvl20:
                    k1 -= 1
                k2 = idx
                while k2 < idx + 24 and p_m[k2] < lvl80:
                    k2 += 1
                if p_m[k1] > lvl20 or p_m[k2] < lvl80:
                    continue
                x20 = _interp(p_m, k1, lvl20)
                x80 = _interp(p_m, k2 - 1, lvl80)
                w2080 = x80 - x20
            else:
                k1 = idx
                while k1 > idx - 24 and p_m[k1] < lvl80:
                    k1 -= 1
                k2 = idx
                while k2 < idx + 24 and p_m[k2] > lvl20:
                    k2 += 1
                if p_m[k1] < lvl80 or p_m[k2] > lvl20:
                    continue
                x80 = _interp(p_m, k1, lvl80)
                x20 = _interp(p_m, k2 - 1, lvl20)
                w2080 = x20 - x80
            if 0.3 <= w2080 <= 40.0:
                widths_px.append(w2080 * SCALE_20_80_TO_10_90)
        return widths_px

    wx = _axis_blur(a)
    wy = _axis_blur(a.T)
    all_w = wx + wy
    if len(all_w) < 2:
        return None
    bx = float(np.median(wx)) * pixel * 1e9 if len(wx) >= 2 else None
    by = float(np.median(wy)) * pixel * 1e9 if len(wy) >= 2 else None
    med_px = float(np.median(all_w))
    med_nm = med_px * pixel * 1e9
    aniso = (max(bx, by) / max(min(bx, by), 1e-6)) if (bx and by) else None
    return {
        "blur_nm": round(med_nm, 1),
        "blur_px": round(med_px, 2),
        "blur_x_nm": round(bx, 1) if bx is not None else None,
        "blur_y_nm": round(by, 1) if by is not None else None,
        "anisotropy": round(aniso, 2) if aniso is not None else None,
        "edges": int(len(all_w)),
    }
