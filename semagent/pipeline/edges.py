"""Sub-pixel edge position from a 1D intensity profile."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import erf


# A fit assumes independent noise, but specimen grain is correlated, so fit errors alone are
# too small. This floor was set so stated errors match true errors on synthetic images.
# It must be re-checked against repeated exposures on a real instrument.
EDGE_FLOOR_PX = 0.08


@dataclass(frozen=True)
class Edge:
    position_px: float
    sigma_px: float   # one-sigma uncertainty of the position
    blur_px: float
    rising: bool      # dark to bright along the profile


def _model(x, x0, blur, low, high):
    return low + (high - low) * 0.5 * (1 + erf((x - x0) / (np.sqrt(2) * blur)))


def fit_edge(profile: np.ndarray, guess: float, half_window: float) -> Edge | None:
    """Fit a blurred step near `guess`. Returns None when the data does not support one."""
    lo, hi = int(np.floor(guess - half_window)), int(np.ceil(guess + half_window)) + 1
    if lo < 0 or hi > len(profile) or hi - lo < 6:
        return None
    x, y = np.arange(lo, hi, dtype=float), np.asarray(profile[lo:hi], float)
    k = max(1, len(y) // 5)
    a, b = y[:k].mean(), y[-k:].mean()
    span = np.ptp(y)
    if span <= 0 or abs(b - a) < 0.3 * span:
        return None
    try:
        p, cov = curve_fit(_model, x, y, p0=(guess, max(0.8, half_window / 6), a, b),
                           bounds=([lo, 0.15, y.min() - span, y.min() - span],
                                   [hi - 1, half_window * 1.5, y.max() + span, y.max() + span]), maxfev=4000)
    except (RuntimeError, ValueError):
        return None
    sigma = float(np.sqrt(cov[0, 0])) if np.isfinite(cov[0, 0]) else float("inf")
    residual = np.std(y - _model(x, *p)) / abs(p[3] - p[2])
    if abs(p[0] - guess) > 0.8 * half_window or sigma > 0.25 * half_window or residual > 0.15:
        return None
    return Edge(float(p[0]), float(np.hypot(sigma, EDGE_FLOOR_PX)), float(p[1]), bool(p[3] > p[2]))
