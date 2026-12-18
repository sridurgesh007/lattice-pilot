"""Find a taught example (a reference) in a new picture, at any pixel size.

A reference is a crop of a past picture around the thing to measure, for example the comb of MEMS electrodes,
with the pixel size it was taken at. To search a new picture we scale the crop to the new pixel size, try a few
sizes around that (specimens vary by seed), and match by normalised cross-correlation on a smoothed 8-bit view.
Matching only says where to go. Measuring always uses the raw picture.
"""
from __future__ import annotations

import cv2
import numpy as np

SCALES = (0.8, 0.9, 1.0, 1.12, 1.25)
MIN_SIDE = 14        # a template smaller than this has no shape left to match
WORK_SIDE = 160      # templates are matched at about this size, for speed
FOUND = 0.40         # score above which a match is accepted (every match is confirmed again close up)
MARGIN = 0.03        # a second, separate place scoring within this of the best makes the match ambiguous (not wrong)


def view(img: np.ndarray) -> np.ndarray:
    """8-bit, percentile-stretched float view for matching. Never used for measuring."""
    a = img.astype(np.float32)
    if a.ndim == 3:
        a = a.mean(axis=2)
    lo, hi = np.percentile(a, (1, 99))
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def crop(img: np.ndarray, box) -> np.ndarray:
    x, y, w, h = (int(round(v)) for v in box)
    H, W = img.shape[:2]
    x, y = max(0, x), max(0, y)
    return img[y:min(H, y + h), x:min(W, x + w)]


def rotate(a: np.ndarray, deg: float) -> np.ndarray:
    """Rotate a template about its centre, keeping its size; the corners are filled with its median."""
    if abs(deg) < 1e-3:
        return a
    h, w = a.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(a, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=float(np.median(a)))


def match(img: np.ndarray, pixel: float, ref_img: np.ndarray, ref_pixel: float, angles=(0.0,)) -> dict:
    """Best place of the reference in `img`.

    Returns status found / ambiguous / not_found / out_of_range, the centre (u, v) and box [x, y, w, h] in img pixels,
    the score, the runner-up score and the scale that fitted best.
    """
    H, W = img.shape[:2]
    base = ref_pixel / pixel                      # reference pixels -> new pixels
    th, tw = ref_img.shape[:2]
    best = None
    tried = 0
    src = view(img)
    ref0 = view(ref_img)
    for ang in angles:
        ref = rotate(ref0, ang)
        for s in SCALES:
            k = base * s
            w, h = tw * k, th * k
            if min(w, h) < MIN_SIDE or w > W * 0.95 or h > H * 0.95:
                continue
            tried += 1
            d = max(1.0, max(w, h) / WORK_SIDE)        # shrink both sides together so the template stays ~WORK_SIDE
            sw, sh = int(round(W / d)), int(round(H / d))
            t = cv2.resize(ref, (max(MIN_SIDE, int(round(w / d))), max(MIN_SIDE, int(round(h / d)))), interpolation=cv2.INTER_AREA)
            g = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA) if d > 1 else src
            g = cv2.GaussianBlur(g, (0, 0), 0.8)
            t = cv2.GaussianBlur(t, (0, 0), 0.8)
            if t.shape[0] >= g.shape[0] or t.shape[1] >= g.shape[1] or float(t.std()) < 1e-3:
                continue
            r = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
            _, top, _, (px, py) = cv2.minMaxLoc(r)
            # runner-up: best score at least one template size away from the top
            r2 = r.copy()
            cv2.rectangle(r2, (px - t.shape[1], py - t.shape[0]), (px + t.shape[1], py + t.shape[0]), -1.0, -1)
            second = float(r2.max()) if r2.size else -1.0
            if best is None or top > best["score"]:
                best = {"score": float(top), "second": second, "scale": s, "angle": ang,
                        "box": [px * d, py * d, t.shape[1] * d, t.shape[0] * d]}
    if best is None:
        return {"status": "out_of_range", "why": "the reference is too small or too big at this magnification",
                "tried_scales": tried}
    x, y, w, h = best["box"]
    best.update(u=x + w / 2, v=y + h / 2, box=[round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
                score=round(best["score"], 3), second=round(best["second"], 3))
    if best["score"] < FOUND:
        best.update(status="not_found", why=f"best match {best['score']:.2f} is below {FOUND}")
    elif best["score"] - best["second"] < MARGIN:
        best.update(status="ambiguous", why=f"two places match almost equally ({best['score']:.2f} and {best['second']:.2f}); "
                                            "either is the taught structure")
    else:
        best.update(status="found", why=f"match {best['score']:.2f}, next place {best['second']:.2f}")
    return best
