"""Setting the microscope up by hand: contrast and brightness, focus. The automatic buttons are locked
in scored runs, so these follow the organisers' worked examples (reduced-area frames and a parabola)."""
from __future__ import annotations

import cv2
import numpy as np


def box_blur(a: np.ndarray, r: int) -> np.ndarray:
    k = 2 * r + 1
    p = np.pad(np.asarray(a, np.float64), r, mode="edge")
    c = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def is_full_resolution(img: np.ndarray) -> bool:
    """True when the frame is genuine 1024x768 rather than 2x2 pixel-doubled 512x384 (or coarser)."""
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    if a.shape[0] < 4 or a.shape[1] < 4:
        return False
    dx = float(np.mean(np.abs(a[:, 0::2] - a[:, 1::2])))
    dy = float(np.mean(np.abs(a[0::2, :] - a[1::2, :])))
    return dx > 1.0 and dy > 1.0


def register_and_average(frames: list[np.ndarray], max_shift_px: float = 20.0) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Sub-pixel phase-correlation registration of a frame stack before averaging, preventing drift blur."""
    if not frames:
        raise ValueError("frames must be non-empty")
    if len(frames) == 1:
        return frames[0].astype(np.float64), [(0.0, 0.0)]
    ref = frames[0].astype(np.float64)
    h, w = ref.shape[:2]

    def _prep(x: np.ndarray) -> np.ndarray:
        xf = x.astype(np.float32)
        if xf.ndim == 3:
            xf = xf.mean(2)
        xf = xf - np.median(xf, axis=1, keepdims=True)
        lo, hi = np.percentile(xf, (1, 99))
        xf = np.clip((xf - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
        return cv2.GaussianBlur(xf, (0, 0), 1.5).astype(np.float32)

    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    ref_p = _prep(ref)
    acc = ref.copy()
    shifts: list[tuple[float, float]] = [(0.0, 0.0)]
    for f in frames[1:]:
        arr = f.astype(np.float64)
        (dx, dy), peak = cv2.phaseCorrelate(ref_p, _prep(arr), win)
        if peak >= 0.05 and np.hypot(dx, dy) <= max_shift_px:
            m = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
            aligned = cv2.warpAffine(arr, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            acc += aligned
            shifts.append((float(dx), float(dy)))
        else:
            acc += arr
            shifts.append((0.0, 0.0))
    return acc / len(frames), shifts


def sharpness(img: np.ndarray, rsize: int) -> float:
    """Noise-floor-subtracted, row-median-subtracted gradient energy in the central box.

    Removing per-row medians prevents horizontal charging streaks from inflating sharpness; subtracting
    the estimated shot-noise gradient floor stops focus/stig sweeps from chasing pure noise.
    """
    h, w = img.shape[:2]
    bw, bh = w * rsize // 100, h * rsize // 100
    patch = np.asarray(img[(h - bh) // 2 + 4:(h + bh) // 2 - 4, (w - bw) // 2 + 4:(w + bw) // 2 - 4], np.float64)
    if patch.ndim == 3:
        patch = patch.mean(2)
    if patch.shape[0] < 8 or patch.shape[1] < 8:
        return 0.0
    patch = patch - np.median(patch, axis=1, keepdims=True)
    # Robust single-pixel noise std from horizontal first differences (0.6745 * sqrt(2) = 0.954)
    sigma_n = float(np.median(np.abs(np.diff(patch, axis=1)))) / 0.954
    a = box_blur(patch, 2)
    grad_e = float(((a[:, 2:] - a[:, :-2]) ** 2).mean() + ((a[2:] - a[:-2]) ** 2).mean())
    # For a 5x5 box blur (r=2), independent pixel noise variance scales by 1/25, and (a[+1]-a[-1])^2 by 2 per axis.
    noise_floor = 4.0 * (sigma_n ** 2) / 25.0
    return float(max(grad_e - noise_floor, 0.0))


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


FRAME = {"mode": "small"}       # "small" = 256x192 full FOV (never burns reduced-area boxes on insulators)


def _set(s, reason: str, **values):
    if hasattr(s, "store"):
        return s.set(_reason=reason, **values)
    return s.set(**values)


def sweep_frames(s, rsize: int, why: str, mode: str | None = None) -> int:
    """Switch to the sweep's frame type and return the box size (%) to judge sharpness in."""
    m = mode or FRAME["mode"]
    if m == "small":
        _set(s, why + " (whole field at low resolution, no burn box)", res="256x192", reduced=False)
        return 60
    _set(s, why, reduced=True, rsize=rsize)
    return rsize


def end_sweep(s, why: str, mode: str | None = None, **values):
    m = mode or FRAME["mode"]
    if m == "small":
        _set(s, why, res="1024x768", reduced=False, **values)
    else:
        _set(s, why, reduced=False, **values)


def focus_sweep(s, centre: float, step: float, n: int = 5, rsize: int = 25,
                max_offset: float | None = None, mode: str | None = None) -> float:
    """Sweep focus around `centre`, judge each value on a fast frame, and fit a parabola to the best three.

    `max_offset`: optional clamp [m] around the initial `centre` so noisy frames can never wander far from WD.
    """
    rsize = sweep_frames(s, rsize, "fast frames for focus sweep", mode=mode)
    dt = max(0.05, 1.2 * s.readouts()["frameTime"])
    anchor = float(centre)
    best = anchor
    for _ in range(2):
        fs = centre + step * (np.arange(n) - n // 2)
        if max_offset is not None:
            fs = np.clip(fs, anchor - max_offset, anchor + max_offset)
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
        if max_offset is not None and (abs(best - anchor) >= max_offset - 1e-9):
            break
        centre = best                       # the peak was at an end: sweep again around it
    if max_offset is not None:
        best = float(np.clip(best, anchor - max_offset, anchor + max_offset))
    end_sweep(s, "sharpest focus found", mode=mode, focus=best)
    return best
