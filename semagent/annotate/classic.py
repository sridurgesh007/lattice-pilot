"""A mask without SAM: split the box into bright and dark by Otsu's threshold, keep the part the prompts point at.

Always available, needs no GPU, and gives the agent and the tests a segmenter that behaves predictably.
"""
from __future__ import annotations

import cv2
import numpy as np

NAME = "classical-otsu"


def segment(img: np.ndarray, box: list[float] | None, pts: list[list[float]] | None) -> tuple[np.ndarray, float] | None:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape[:2]
    pts = pts or []
    if box is None:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        r = 48
        box = [max(0, min(xs) - r), max(0, min(ys) - r), min(w, max(xs) + r) - max(0, min(xs) - r), min(h, max(ys) + r) - max(0, min(ys) - r)]
    x0, y0 = int(box[0]), int(box[1])
    x1, y1 = int(np.ceil(box[0] + box[2])), int(np.ceil(box[1] + box[3]))
    crop = cv2.GaussianBlur(img[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.2)
    lo, hi = np.percentile(crop, (1, 99))
    if hi - lo < 1e-6:
        return None
    v = np.clip((crop - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    t, bright = cv2.threshold(v, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inside = [(int(p[0]) - x0, int(p[1]) - y0) for p in pts if p[2] == 1]
    outside = [(int(p[0]) - x0, int(p[1]) - y0) for p in pts if p[2] == 0]
    seeds = inside or [((x1 - x0) // 2, (y1 - y0) // 2)]
    best = None
    for phase in (bright, 1 - bright):
        n, lab = cv2.connectedComponents(phase.astype(np.uint8), connectivity=8)
        ids = {int(lab[y, x]) for x, y in seeds if 0 <= y < lab.shape[0] and 0 <= x < lab.shape[1] and lab[y, x] > 0}
        if not ids:
            continue
        m = np.isin(lab, list(ids))
        if any(0 <= y < m.shape[0] and 0 <= x < m.shape[1] and m[y, x] for x, y in outside):
            continue
        if best is None or m.sum() < best.sum():        # prefer the tighter of two fits: the feature, not the background
            best = m
    if best is None:
        return None
    full = np.zeros((h, w), bool)
    full[y0:y1, x0:x1] = best
    a, b = v[best], v[~best]
    sep = abs(float(a.mean()) - float(b.mean())) / 255 if b.size and a.size else 0.0
    return full, round(sep, 3)
