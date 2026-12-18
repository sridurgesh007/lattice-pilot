"""Shape operations for tasks a single stripe or disc measurement cannot express: ordered bands, the outer envelope
of a patterned field, a square outline, how visible a repeating structure is, and heights from tilting.
All measure raw pixels; the smoothing here only finds where things are."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .measure import Result, stripes, line_direction


# ---- ordered regions ----
def bands(img: np.ndarray, min_frac: float = 0.04) -> list[tuple[int, int]]:
    """Large regions side by side, left to right (e.g. the steps of a stepped window): boundaries are the strongest
    steps in a heavily smoothed column profile. Returns [(x0, x1)] in picture columns."""
    a = img.astype(np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    prof = np.median(a, axis=0)
    w = len(prof)
    from scipy.ndimage import median_filter
    # tracks inside a band are narrow and repeat: a median wider than their spacing keeps only the band levels
    sm = median_filter(prof, size=max(15, int(w * 0.07) | 1), mode="nearest")
    sm = cv2.GaussianBlur(sm.reshape(1, -1), (max(5, int(w * 0.01) | 1), 1), 0).ravel()
    g = np.abs(np.gradient(sm))
    thr = np.percentile(g, 90)
    peaks = [i for i in range(1, w - 1) if g[i] >= thr and g[i] >= g[i - 1] and g[i] >= g[i + 1]]
    d = max(3, int(w * 0.03))
    step = lambda i: abs(np.median(sm[min(w - 1, i + 2): min(w, i + d)]) - np.median(sm[max(0, i - d): max(1, i - 2)]))
    big = max((step(p) for p in peaks), default=0)
    cuts = []
    for p in sorted(peaks, key=lambda i: -step(i)):
        if step(p) >= 0.3 * big and all(abs(p - c) > min_frac * w for c in cuts):
            cuts.append(p)
    cuts = sorted(cuts)
    edges = [0] + cuts + [w]
    out = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] - edges[i] > min_frac * w]
    return out


def select_clean_strips(img: np.ndarray, n_strips: int = 6, min_keep: int = 2) -> tuple[np.ndarray, dict]:
    """Drop horizontal strips corrupted by vias/cross-layer checkerboards before measuring vertical tracks.

    Each strip is scored by 1D-to-2D variance ratio R^2 = var(col_mean) / var(strip): clean parallel tracks
    have high R^2 (invariant along y), whereas checkerboard/via blocks have large 2D cross-variation (low R^2).
    Handles horizontal stripes transparently by checking dominant orientation first.
    """
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    vertical = abs(line_direction(a)) < math.radians(45)
    work = a if vertical else a.T
    h, w = work.shape
    if h < n_strips * 16:
        return img, {"kept": n_strips, "total": n_strips, "r2": []}
    step = h // n_strips
    scores = []
    strips_list = []
    for i in range(n_strips):
        s = work[i * step:(i + 1) * step, :]
        # Remove per-row median (charging offsets) when stripes are vertical
        if vertical:
            s_eval = s - np.median(s, axis=1, keepdims=True)
        else:
            s_eval = s
        tot_var = float(np.var(s_eval))
        col_var = float(np.var(s_eval.mean(axis=0)))
        r2 = col_var / max(tot_var, 1e-12)
        scores.append(r2)
        strips_list.append(s)
    best = max(scores)
    thr = 0.72 * best
    idx = [i for i, r2 in enumerate(scores) if r2 >= thr]
    if len(idx) < min_keep:
        idx = sorted(range(n_strips), key=lambda i: -scores[i])[:min_keep]
        idx.sort()
    clean = np.vstack([strips_list[i] for i in idx])
    if not vertical:
        clean = clean.T
    return clean.astype(img.dtype if np.issubdtype(img.dtype, np.floating) else np.float64), {
        "kept": len(idx), "total": n_strips, "indices": idx, "r2": [round(x, 3) for x in scores],
    }


def measure_in_band(img: np.ndarray, pixel: float, n: int, phase: str = "bright", inset: float = 0.1) -> Result | None:
    """Width of the stripes inside the n-th band from the left (1-based), away from the band's own borders."""
    bs = bands(img)
    if n < 1 or n > len(bs):
        return None
    x0, x1 = bs[n - 1]
    pad = int((x1 - x0) * inset)
    crop = img[:, x0 + pad: x1 - pad]
    clean, info = select_clean_strips(crop)
    r = stripes(clean, pixel, phase)
    if r is not None:
        r.notes = (r.notes + "; " if r.notes else "") + f"band {n} of {len(bs)} (x {x0}-{x1}, strips {info['kept']}/{info['total']})"
    return r


# ---- outer envelope of a patterned field (e.g. a metalens of pillars) ----
def _fit_circle_ransac(pts: np.ndarray, iters: int = 300) -> tuple[float, float, float, float, float] | None:
    """Robust circle fit (RANSAC + inlier refit) that rejects a merged square/bulge on one side of a disc.

    Returns (cx, cy, r, median_inlier_resid, inlier_frac) or None.
    """
    n = len(pts)
    if n < 24:
        return None
    rng = np.random.default_rng(0)
    # Initial rough scale from bounding box
    span = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
    r_min, r_max = max(8.0, 0.15 * span), 0.75 * span
    tol = max(2.5, 0.015 * span)

    best_inliers = None
    best_cnt = 0
    for _ in range(iters):
        idx = rng.choice(n, size=3, replace=False)
        p1, p2, p3 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        # Circumcircle of 3 points
        d = 2.0 * (p1[0] * (p2[1] - p3[1]) + p2[0] * (p3[1] - p1[1]) + p3[0] * (p1[1] - p2[1]))
        if abs(d) < 1e-6:
            continue
        p1s, p2s, p3s = float(p1 @ p1), float(p2 @ p2), float(p3 @ p3)
        cx = (p1s * (p2[1] - p3[1]) + p2s * (p3[1] - p1[1]) + p3s * (p1[1] - p2[1])) / d
        cy = (p1s * (p3[0] - p2[0]) + p2s * (p1[0] - p3[0]) + p3s * (p2[0] - p1[0])) / d
        r = math.hypot(p1[0] - cx, p1[1] - cy)
        if not (r_min <= r <= r_max):
            continue
        err = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        inl = err <= tol
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = inl

    if best_inliers is None or best_cnt < max(18, int(0.45 * n)):
        return None

    # Refit algebraic circle strictly on inliers (2 trimming rounds)
    inl = best_inliers
    cx = cy = r = 0.0
    for _ in range(2):
        sub = pts[inl]
        if len(sub) < 12:
            return None
        A = np.c_[2.0 * sub, np.ones(len(sub))]
        sol, *_ = np.linalg.lstsq(A, (sub ** 2).sum(1), rcond=None)
        cx, cy = float(sol[0]), float(sol[1])
        r = math.sqrt(max(float(sol[2]) + cx * cx + cy * cy, 0.0))
        err = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        inl = err <= max(2.0, 0.012 * r)

    sub = pts[inl]
    if len(sub) < 12 or r <= 0:
        return None
    # Require >= 200 deg angular coverage so a circle cannot fit a small arc of a distractor
    angs = np.sort(np.arctan2(sub[:, 1] - cy, sub[:, 0] - cx))
    gaps = np.diff(np.r_[angs, angs[0] + 2.0 * math.pi])
    max_gap_deg = float(np.rad2deg(np.max(gaps)))
    if max_gap_deg > 160.0:
        return None
    resid = float(np.median(np.abs(np.hypot(sub[:, 0] - cx, sub[:, 1] - cy) - r)))
    return cx, cy, r, resid, float(len(sub) / n)


def _refine_radial_envelope(field: np.ndarray, cx: float, cy: float, r0: float) -> tuple[float, float] | None:
    """Refine outer radius along 64 rays at half-level on an un-bloated field; median rejects rays hitting a nearby square."""
    h, w = field.shape
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(xx - cx, yy - cy)
    in_mask = (dist >= 0.3 * r0) & (dist <= 0.8 * r0)
    out_mask = (dist >= 1.18 * r0) & (dist <= 1.45 * r0)
    if in_mask.sum() < 50 or out_mask.sum() < 50:
        return None
    inside = float(np.median(field[in_mask]))
    outside = float(np.median(field[out_mask]))
    if inside - outside <= 1e-6:
        return None
    level = (inside + outside) / 2.0
    radii = []
    rs = np.arange(max(1.0, 0.80 * r0), 1.18 * r0, 0.25)
    f32 = field.astype(np.float32)
    for t in np.linspace(0, 2 * math.pi, 64, endpoint=False):
        xs = cx + rs * math.cos(t)
        ys = cy + rs * math.sin(t)
        ok = (xs >= 0) & (xs < w - 1) & (ys >= 0) & (ys < h - 1)
        if ok.sum() < 10:
            continue
        rs_ok = rs[ok]
        v = cv2.remap(f32, xs[ok].astype(np.float32)[None], ys[ok].astype(np.float32)[None], cv2.INTER_LINEAR)[0]
        # Walk outward from inside-the-disc to the first crossing below half-level
        below = np.flatnonzero(v < level)
        if below.size == 0 or below[0] == 0:
            continue
        j = int(below[0])
        r_hit = rs_ok[j - 1] + (v[j - 1] - level) / max(float(v[j - 1] - v[j]), 1e-9) * (rs_ok[j] - rs_ok[j - 1])
        if abs(r_hit - r0) <= 0.12 * r0:
            radii.append(float(r_hit))
    if len(radii) < 32:
        return None
    arr = np.array(radii)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return med, mad


def envelope_diameter(img: np.ndarray, pixel: float, phase: str = "bright") -> Result | None:
    """Outside diameter of a round field made of small features: RANSAC circle fit rejects any merged nearby
    square/distractor, followed by 64-ray half-level radial refinement to remove morphological dilation bias."""
    a = img.astype(np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    if phase == "dark":
        a = a.max() + a.min() - a
    sm = cv2.GaussianBlur(a, (0, 0), 2)
    v = cv2.normalize(sm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, m = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # texture energy also marks a field of tiny features whose mean brightness hardly differs from the background
    hp = np.abs(a - cv2.GaussianBlur(a, (0, 0), 4))
    tex = cv2.GaussianBlur(hp, (0, 0), 3)          # tighter blur than 8 px so boundary is not bloated
    tv = cv2.normalize(tex, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mt = cv2.threshold(tv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    best = None
    for idx_m, (mask, field) in enumerate(((m, sm), (mt, tex))):
        k = max(5, min(a.shape) // 60)             # tighter closing so nearby ~60 um square stays separate
        mm = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        mm = cv2.morphologyEx(mm, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            area = cv2.contourArea(c)
            if area < 0.02 * a.size:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if x <= 1 or y <= 1 or x + w >= a.shape[1] - 1 or y + h >= a.shape[0] - 1:
                continue                                  # cut by the picture edge: cannot give the full diameter
            pts = c[:, 0, :].astype(np.float64)
            fit = _fit_circle_ransac(pts)
            if fit is None:
                continue
            cx, cy, r_fit, res_px, inl_frac = fit
            # Refine radius on the un-dilated intensity/texture field via 64-ray half-level median
            ref = _refine_radial_envelope(field, cx, cy, r_fit)
            if ref is not None:
                r_use, rad_mad = ref
                res_px = min(res_px, rad_mad)
            else:
                r_use = r_fit
            # Score prefers high circular inlier fraction and intensity mask over texture mask (less blur bias)
            score = inl_frac * math.sqrt(area) * (1.15 if idx_m == 0 else 1.0)
            cand = (score, 2.0 * r_use, res_px, inl_frac)
            if best is None or cand[0] > best[0]:
                best = cand
    if best is None:
        return None
    _, d_px, res_px, inl = best
    r = Result(float(d_px * pixel), float(res_px * pixel), 1, "outer envelope RANSAC circle fit",
               f"inliers {inl:.2f}, boundary scatter {res_px:.1f} px")
    r.feature_m = float(d_px * pixel)
    return r


# ---- square outline (e.g. a bond pad, including metal under a thin layer) ----
def square_side(img: np.ndarray, pixel: float, phase: str = "bright", outer: bool = True) -> Result | None:
    """Side length of the largest square-like region. With outer, the outermost closed boundary is used, so a faint
    edge of metal under a layer counts (gradient-based); otherwise the brightest plateau's edge."""
    a = img.astype(np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    if phase == "dark":
        a = a.max() + a.min() - a
    sm = cv2.GaussianBlur(a, (0, 0), 1.5)
    if outer:
        sm2 = cv2.GaussianBlur(a, (0, 0), 3)
        g = cv2.magnitude(cv2.Sobel(sm2, cv2.CV_64F, 1, 0), cv2.Sobel(sm2, cv2.CV_64F, 0, 1))
        med = np.median(g)
        mad = np.median(np.abs(g - med)) + 1e-9
        e = (g > med + 8 * mad).astype(np.uint8) * 255          # every edge well above the noise, faint ones too
        e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        filled = e.copy()
        cs0, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(filled, cs0, -1, 255, -1)
        # place the outer edge at half level between the background and the faint outer layer (not at the blurred
        # gradient, which sits a few pixels outside)
        inside = filled > 0
        v8 = cv2.normalize(sm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, bright = cv2.threshold(v8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bright = cv2.dilate(bright, np.ones((9, 9), np.uint8)).astype(bool)
        faint_px = inside & ~bright & cv2.erode(filled, np.ones((9, 9), np.uint8)).astype(bool)
        bg = np.median(sm[~cv2.dilate(filled, np.ones((21, 21), np.uint8)).astype(bool)])
        faint = np.median(sm[faint_px]) if faint_px.sum() > 50 else np.median(sm[inside])
        lvl = (bg + faint) / 2
        e = (((sm - lvl) * np.sign(faint - bg)) > 0).astype(np.uint8) * 255
        e = cv2.morphologyEx(e, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cs, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    else:
        v = cv2.normalize(sm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, m = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best = None
    for c in cs:
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        if min(w, h) < 20 or max(w, h) > 1.25 * min(w, h):
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if x <= 1 or y <= 1 or x + bw >= a.shape[1] - 1 or y + bh >= a.shape[0] - 1:
            continue
        fill = cv2.contourArea(cv2.convexHull(c)) / max(w * h, 1e-9)
        if fill < 0.85:
            continue
        if best is None or w * h > best[0] * best[1]:
            best = (w, h, ang, fill, cx, cy)
    if best is None:
        return None
    w, h, ang, fill, cx, cy = best

    # Upgrade: 1-D sub-pixel half-level edge fitting on all 4 straight sides of the raw un-eroded picture
    # (eliminates MORPH_OPEN/CLOSE shrinkage of the faint outer metal rim).
    rot_ang = ang + 90.0 if ang < -45.0 else (ang - 90.0 if ang > 45.0 else ang)
    if abs(ang) > 45.0:
        w, h = h, w
    H_img, W_img = a.shape
    if abs(rot_ang) > 0.3:
        m_rot = cv2.getRotationMatrix2D((cx, cy), rot_ang, 1.0)
        raw_rot = cv2.warpAffine(a, m_rot, (W_img, H_img), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    else:
        raw_rot = a

    def _fit_axis_pair(prof: np.ndarray, c_pos: float, span_est: float) -> tuple[float, float] | None:
        n = len(prof)
        from scipy.ndimage import gaussian_filter1d
        sm = gaussian_filter1d(prof, 1.2)
        in_lo = max(0, int(round(c_pos - 0.30 * span_est)))
        in_hi = min(n, int(round(c_pos + 0.30 * span_est)))
        if in_hi <= in_lo + 4:
            return None
        fg_in = float(np.percentile(sm[in_lo:in_hi], 80))
        out_mask = np.ones(n, dtype=bool)
        out_mask[max(0, int(round(c_pos - 0.62 * span_est))):min(n, int(round(c_pos + 0.62 * span_est)))] = False
        if out_mask.sum() < 12:
            return None
        bg = float(np.percentile(sm[out_mask], 25))
        span = fg_in - bg
        if span < 0.03 * 65535:
            return None

        if outer:
            # Walk outward from inside the bright core until dropping onto dark substrate (< bg + 0.08 * span),
            # capturing the full faint outer metal-under-passivation border!
            sub_cut = bg + 0.08 * span
            k_l = max(1, int(round(c_pos - 0.42 * span_est)))
            while k_l > 4 and sm[k_l] > sub_cut:
                k_l -= 1
            k_r = min(n - 2, int(round(c_pos + 0.42 * span_est)))
            while k_r < n - 5 and sm[k_r] > sub_cut:
                k_r += 1
            if sm[k_l] > sub_cut or sm[k_r] > sub_cut:
                return None
            bg_l = float(np.median(sm[max(0, k_l - 25):max(1, k_l - 3)]))
            bg_r = float(np.median(sm[min(n - 1, k_r + 3):min(n, k_r + 25)]))
            rim_l = float(np.median(sm[k_l + 4:min(n, k_l + 15)]))
            rim_r = float(np.median(sm[max(0, k_r - 15):k_r - 4]))
            lvl_l = (bg_l + rim_l) / 2.0
            lvl_r = (bg_r + rim_r) / 2.0
            j = k_l
            while j < int(round(c_pos)) and sm[j] < lvl_l:
                j += 1
            if j <= 0 or j >= n:
                return None
            v0, v1 = float(sm[j - 1] - lvl_l), float(sm[j] - lvl_l)
            xl = float((j - 1) + abs(v0) / max(abs(v0 - v1), 1e-9))
            j = k_r
            while j > int(round(c_pos)) and sm[j] < lvl_r:
                j -= 1
            if j < 0 or j >= n - 1:
                return None
            v0, v1 = float(sm[j] - lvl_r), float(sm[j + 1] - lvl_r)
            xr = float(j + abs(v0) / max(abs(v0 - v1), 1e-9))
            return (xl, xr) if xr > xl else None

        # Inner opening (outer=False): half-level between bg and inner bright core
        lvl = (bg + fg_in) / 2.0
        j = int(round(c_pos))
        while j > 4 and sm[j] > lvl:
            j -= 1
        v0, v1 = float(sm[j] - lvl), float(sm[j + 1] - lvl)
        xl = float(j + abs(v0) / max(abs(v0 - v1), 1e-9))
        j = int(round(c_pos))
        while j < n - 5 and sm[j] > lvl:
            j += 1
        v0, v1 = float(sm[j - 1] - lvl), float(sm[j] - lvl)
        xr = float((j - 1) + abs(v0) / max(abs(v0 - v1), 1e-9))
        return (xl, xr) if xr > xl else None

    # Average middle 50% along each orthogonal axis (avoids corners)
    y_m0, y_m1 = max(0, int(round(cy - 0.25 * h))), min(H_img, int(round(cy + 0.25 * h)))
    x_m0, x_m1 = max(0, int(round(cx - 0.25 * w))), min(W_img, int(round(cx + 0.25 * w)))
    fit_x = _fit_axis_pair(raw_rot[y_m0:y_m1, :].mean(axis=0), cx, w) if y_m1 > y_m0 + 4 else None
    fit_y = _fit_axis_pair(raw_rot[:, x_m0:x_m1].mean(axis=1), cy, h) if x_m1 > x_m0 + 4 else None
    if fit_x and fit_y:
        w_fit = fit_x[1] - fit_x[0]
        h_fit = fit_y[1] - fit_y[0]
        if 0.85 * w <= w_fit <= 1.25 * w and 0.85 * h <= h_fit <= 1.25 * h:
            side = (w_fit + h_fit) / 2.0
            r = Result(float(side * pixel), float(abs(w_fit - h_fit) / 2.0 * pixel), 4,
                       "square 4-side 1-D half-level fit",
                       f"sides {w_fit:.2f} x {h_fit:.2f} px (rect {w:.1f} x {h:.1f}), angle {ang:.1f} deg")
            r.feature_m = float(side * pixel)
            return r

    side = (w + h) / 2
    r = Result(float(side * pixel), float(abs(w - h) / 2 * pixel), 2, "square outline (min-area rectangle)",
               f"sides {w:.1f} x {h:.1f} px, angle {ang:.1f} deg, fill {fill:.2f}")
    r.feature_m = float(side * pixel)
    return r


# ---- how visible is a repeating structure (for finding, never for measuring) ----
def period_visibility(img: np.ndarray, period_px: float | None = None) -> dict:
    """Signal-to-noise of a repeating pattern: the strongest spectral peak of the averaged profile (across the lines)
    against the median background of the spectrum. With an expected period, only peaks within 25% of it count.
    About 3 or less: not visible; above 8: clearly visible."""
    a = img.astype(np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    out = {}
    for name, prof in (("x", a.mean(0)), ("y", a.mean(1))):
        p = prof - np.polyval(np.polyfit(np.arange(len(prof)), prof, 2), np.arange(len(prof)))
        p *= np.hanning(len(p))
        spec = np.abs(np.fft.rfft(p)) ** 2
        f = np.fft.rfftfreq(len(p))
        lo = 1.0 / max(len(p) / 4, 2)
        sel = (f > lo) & (f < 0.45)
        if period_px:
            sel &= (f > 1 / (1.25 * period_px)) & (f < 1 / (0.75 * period_px))
        if not sel.any():
            continue
        i = np.flatnonzero(sel)[np.argmax(spec[sel])]
        bg = np.median(spec[(f > lo) & (f < 0.45)]) + 1e-12
        out[name] = {"snr": float(spec[i] / bg), "period_px": float(1 / f[i])}
    if not out:
        return {"snr": 0.0, "axis": None, "period_px": None}
    axis = max(out, key=lambda k: out[k]["snr"])
    return {"snr": round(out[axis]["snr"], 1), "axis": axis, "period_px": round(out[axis]["period_px"], 2)}


def enhance_for_eye(img: np.ndarray, period_px: float | None = None) -> np.ndarray:
    """A view that makes faint repeating structure visible: scan-line offsets removed, denoised, local contrast, and
    with a period, a band-pass around it. For looking and finding only."""
    a = img.astype(np.float32)
    if a.ndim == 3:
        a = a.mean(2)
    a = a - np.median(a, axis=1, keepdims=True)
    if period_px:
        s1, s2 = max(0.5, period_px / 6), max(1.0, period_px * 1.5)
        a = cv2.GaussianBlur(a, (0, 0), s1) - cv2.GaussianBlur(a, (0, 0), s2)
    v = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    v = cv2.fastNlMeansDenoising(v, None, 10, 7, 21)
    return cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(v)


# ---- heights from tilting ----
def tilt_profile_bands(img: np.ndarray, pixel: float, tilt_rad: float | None = None,
                       phase: str = "bright") -> dict | None:
    """Measure a tilted raised stripe whose 1-D profile has 3 levels: dark floor, grey projected sidewall,
    and bright top. Tuned on real SEM tilted frames (0/20/35 deg BSE):
    - Uses 5th/85th percentiles (shadow groove vs flat top plateau) and 72% bright-top threshold so
      brighter sidewalls (35 deg) do not merge into the top and edge rims do not skew the top.
    - Walks outward to the dark shadow groove at the base of the sidewall (14% above 5th pct),
      catching even faint 20 deg sidewalls.
    - Filters out neighbor-occluded fingers on alternating comb drives (keeping the unoccluded upper
      family when bimodal by >12%).

    Returns dict(total_width_m, top_width_m, sidewall_band_m, direct_height_m, count, spread_m, sidewall_side)
    where total_width_m = top + sidewall (= w cos t + h sin t) and direct_height_m = sidewall_band_m / sin(t).
    """
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    if np.var(a.mean(1)) > np.var(a.mean(0)):
        prof = a.mean(axis=1)
    else:
        a = a - np.median(a, axis=1, keepdims=True) + np.median(a)
        prof = a.mean(axis=0)
    if phase == "dark":
        prof = prof.max() + prof.min() - prof
    n = len(prof)
    if n < 60:
        return None
    from scipy.ndimage import gaussian_filter1d
    sm = gaussian_filter1d(prof, 1.2)
    bg_lo = float(np.percentile(sm[6:-6], 5))
    fg = float(np.percentile(sm[6:-6], 85))
    span = fg - bg_lo
    if span < 0.02 * 65535:
        return None

    hi_lvl = bg_lo + 0.72 * span
    above_hi = sm > hi_lvl
    flips_hi = np.flatnonzero(above_hi[1:] != above_hi[:-1])
    flips_hi = flips_hi[(flips_hi > 6) & (flips_hi < n - 7)]
    if len(flips_hi) < 2:
        return None

    top_segs = []
    for f1, f2 in zip(flips_hi, flips_hi[1:]):
        if sm[(f1 + f2) // 2] > hi_lvl and (f2 - f1) >= 6:
            top_segs.append((int(f1), int(f2)))
    if not top_segs:
        return None

    def _interp_cross(p: np.ndarray, idx: int, lvl: float) -> float:
        idx = max(0, min(len(p) - 2, idx))
        d = p[idx + 1] - p[idx]
        if abs(d) < 1e-9:
            return float(idx)
        return float(idx + (lvl - p[idx]) / d)

    groove_cut = bg_lo + 0.14 * span
    records = []
    for idx_s, (f1, f2) in enumerate(top_segs):
        mid = (f1 + f2) // 2
        top_med = float(np.median(sm[f1 + max(1, (f2 - f1) // 4):f2 - max(1, (f2 - f1) // 4)]))
        left_lim = top_segs[idx_s - 1][1] if idx_s > 0 else 4
        right_lim = top_segs[idx_s + 1][0] if idx_s + 1 < len(top_segs) else n - 5

        l_fl = f1
        while l_fl > left_lim and sm[l_fl] > groove_cut:
            l_fl -= 1
        r_fl = f2
        while r_fl < right_lim and sm[r_fl] > groove_cut:
            r_fl += 1
        l_ok = sm[l_fl] <= groove_cut
        r_ok = sm[r_fl] <= groove_cut
        if not (l_ok or r_ok):
            continue
        if not l_ok:
            l_fl = left_lim + int(np.argmin(sm[left_lim:f1 + 1]))
            if sm[l_fl] > bg_lo + 0.50 * span:
                continue
        if not r_ok:
            r_fl = f2 + int(np.argmin(sm[f2:right_lim + 1]))
            if sm[r_fl] > bg_lo + 0.50 * span:
                continue

        left_shelf = f1 - l_fl
        right_shelf = r_fl - f2
        l_bg = float(np.min(sm[max(left_lim, l_fl - 6):l_fl + 1]))
        r_bg = float(np.min(sm[r_fl:min(right_lim, r_fl + 6) + 1]))

        if left_shelf > right_shelf + 4 and left_shelf >= 6 and l_ok:
            sw_side = "left"
            sw_med = float(np.median(sm[l_fl + max(1, left_shelf // 4):f1 - max(1, left_shelf // 4)]))
            sw_lvl = (l_bg + sw_med) / 2.0
            top_sw_lvl = (sw_med + top_med) / 2.0
            top_clean_lvl = (r_bg + top_med) / 2.0
            k = l_fl
            while k < mid and sm[k] < sw_lvl:
                k += 1
            x_outer_l = _interp_cross(sm, k - 1, sw_lvl)
            k = mid
            while k > l_fl and sm[k] > top_sw_lvl:
                k -= 1
            x_top_l = _interp_cross(sm, k, top_sw_lvl)
            k = mid
            while k < r_fl and sm[k] > top_clean_lvl:
                k += 1
            x_outer_r = x_top_r = _interp_cross(sm, k - 1, top_clean_lvl)
            sw_px = max(0.0, x_top_l - x_outer_l)
        elif right_shelf > left_shelf + 4 and right_shelf >= 6 and r_ok:
            sw_side = "right"
            sw_med = float(np.median(sm[f2 + max(1, right_shelf // 4):r_fl - max(1, right_shelf // 4)]))
            sw_lvl = (r_bg + sw_med) / 2.0
            top_sw_lvl = (sw_med + top_med) / 2.0
            top_clean_lvl = (l_bg + top_med) / 2.0
            k = mid
            while k > l_fl and sm[k] > top_clean_lvl:
                k -= 1
            x_outer_l = x_top_l = _interp_cross(sm, k, top_clean_lvl)
            k = mid
            while k < r_fl and sm[k] > top_sw_lvl:
                k += 1
            x_top_r = _interp_cross(sm, k - 1, top_sw_lvl)
            k = r_fl
            while k > mid and sm[k] < sw_lvl:
                k -= 1
            x_outer_r = _interp_cross(sm, k, sw_lvl)
            sw_px = max(0.0, x_outer_r - x_top_r)
        else:
            sw_side = "none"
            lvl_l = (l_bg + top_med) / 2.0
            lvl_r = (r_bg + top_med) / 2.0
            k = mid
            while k > l_fl and sm[k] > lvl_l:
                k -= 1
            x_outer_l = x_top_l = _interp_cross(sm, k, lvl_l)
            k = mid
            while k < r_fl and sm[k] > lvl_r:
                k += 1
            x_outer_r = x_top_r = _interp_cross(sm, k - 1, lvl_r)
            sw_px = 0.0

        tot_px = x_outer_r - x_outer_l
        top_px = x_top_r - x_top_l
        if tot_px > 4 and top_px > 2:
            records.append((tot_px * pixel, top_px * pixel, sw_px * pixel, sw_side))

    if not records:
        return None
    t_arr = np.array([r[0] for r in records])
    if len(t_arr) >= 2 and t_arr.max() > 1.12 * t_arr.min():
        keep = t_arr >= 0.90 * t_arr.max()
    else:
        keep = np.abs(t_arr - np.median(t_arr)) < 0.25 * np.median(t_arr)
    t_arr = t_arr[keep]
    top_arr = np.array([r[1] for r in records])[keep]
    sw_arr = np.array([r[2] for r in records])[keep]
    sides = [r[3] for r, k in zip(records, keep) if k]
    tot_m = float(np.median(t_arr))
    top_m = float(np.median(top_arr))
    sw_m = float(np.median(sw_arr))
    direct_h = (sw_m / math.sin(abs(tilt_rad))) if (tilt_rad is not None and abs(tilt_rad) > math.radians(5)) else None
    dom_side = max(set(sides), key=sides.count) if sides else "none"
    return {
        "total_width_m": tot_m,
        "top_width_m": top_m,
        "sidewall_band_m": sw_m,
        "direct_height_m": direct_h,
        "count": int(len(t_arr)),
        "spread_m": float(t_arr.std(ddof=1)) if len(t_arr) > 1 else 0.0,
        "sidewall_side": dom_side,
    }


def height_from_tilt(widths_m: list[float], tilts_rad: list[float]) -> dict:
    """A raised line seen with the tilt axis along its length shows its top (foreshortened by cos t) plus one sidewall
    (projected by sin t): W(t) = w cos t + h sin t. A least-squares fit over two or more tilts gives the true top
    width w and height h. Tilts must differ by at least ~10 degrees."""
    t = np.asarray(tilts_rad, float)
    W = np.asarray(widths_m, float)
    if len(t) < 2 or np.ptp(t) < math.radians(8):
        raise ValueError("need two or more tilts at least ~10 degrees apart")
    A = np.c_[np.cos(t), np.sin(t)]
    (w, h), res, *_ = np.linalg.lstsq(A, W, rcond=None)
    fit = A @ np.array([w, h])
    return {"height_m": float(h), "top_width_m": float(w), "max_residual_m": float(np.max(np.abs(fit - W))),
            "tilts_deg": [round(math.degrees(x), 2) for x in t]}
