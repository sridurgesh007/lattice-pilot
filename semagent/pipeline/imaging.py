"""Setting the microscope up by hand: contrast and brightness, focus. The automatic buttons are locked
in scored runs, so these follow the organisers' worked examples (reduced-area frames and a parabola)."""
from __future__ import annotations

import numpy as np


def box_blur(a: np.ndarray, r: int) -> np.ndarray:
    k = 2 * r + 1
    p = np.pad(np.asarray(a, np.float64), r, mode="edge")
    c = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def sharpness(img: np.ndarray, rsize: int) -> float:
    """Mean squared gradient in the scanned box, after a light blur so noise does not count as detail."""
    h, w = img.shape
    bw, bh = w * rsize // 100, h * rsize // 100
    a = box_blur(img[(h - bh) // 2 + 4:(h + bh) // 2 - 4, (w - bw) // 2 + 4:(w + bw) // 2 - 4], 2)
    return float(((a[:, 2:] - a[:, :-2]) ** 2).mean() + ((a[2:] - a[:-2]) ** 2).mean())


def clipped(img: np.ndarray) -> tuple[float, float]:
    return float((img >= 65535).mean()), float((img <= 0).mean())


def set_contrast(s, tries: int = 4) -> dict:
    """Put the picture into the detector's range without clipping, using fast frames."""
    c = s.get()
    contrast, brightness = float(c.get("contrast", 50)), float(c.get("brightness", 0))
    s.set(reduced=True, rsize=50, _reason="fast frames to judge the brightness")
    for _ in range(tries):
        img, _ = s.acquire("contrast")
        h = img[img.shape[0] // 4: 3 * img.shape[0] // 4, img.shape[1] // 4: 3 * img.shape[1] // 4]
        hi_clip, lo_clip = clipped(h)
        lo, hi = np.percentile(h, (1, 99))
        mid, span = (lo + hi) / 2 / 65535, (hi - lo) / 65535
        if hi_clip < 0.002 and lo_clip < 0.002 and 0.35 < span < 0.85 and 0.3 < mid < 0.7:
            break
        if hi_clip > 0.002 or lo_clip > 0.002 or span > 0.85:
            contrast -= 6
        elif span < 0.35:
            contrast += 6
        brightness += float(np.clip((0.5 - mid) * 60, -25, 25))
        s.set(contrast=contrast, brightness=brightness, _reason=f"histogram span {span:.2f}, middle {mid:.2f}")
    s.set(reduced=False, _reason="back to full frames")
    return {"contrast": contrast, "brightness": brightness}


def focus_sweep(s, centre: float, step: float, n: int = 7, rsize: int = 25) -> float:
    """Sweep focus around `centre`, judge each value on a small frame, and fit a parabola to the best three."""
    s.set(reduced=True, rsize=rsize, _reason="small frames make the sweep fast")
    dt = max(0.05, 1.2 * s.readouts()["frameTime"])
    best = centre
    for _ in range(3):
        fs = centre + step * (np.arange(n) - n // 2)
        q = []
        for f in fs:
            s.set(focus=float(f))
            s.wait(dt)
            q.append(sharpness(s.image(), rsize))
        i = int(np.argmax(q))
        best = float(fs[i])
        if 0 < i < n - 1:
            bend = q[i - 1] - 2 * q[i] + q[i + 1]
            if bend < 0:
                best += 0.5 * step * (q[i - 1] - q[i + 1]) / bend
            break
        centre = best                       # the peak was at an end: sweep again around it
    s.set(focus=best, reduced=False, _reason="sharpest focus found")
    return best
