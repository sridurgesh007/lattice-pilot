"""0-write mid-run state & image verification gate (Agreed A2).

Reads only already-acquired frames, readouts, and controls — costs zero instrument writes and zero scan time.
Every scored measurement passes through verify_state() before trusting or submitting a value.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .actions import CHARGING_STREAKS, streaks
from .imaging import clipped, is_full_resolution
from .measure import line_direction, structure_snr
from .shapes import bands


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def verify_state(
    img: np.ndarray,
    readouts: dict[str, Any],
    controls: dict[str, Any] | None = None,
    *,
    require_full_res: bool = True,
    expect_flat: bool = True,
    expect_unrotated: bool = True,
    focus_offset_m: float = 90e-6,
    max_focus_dev_m: float = 200e-6,
    min_gun: float = 0.95,
    max_clip: float = 0.02,
    max_streaks: float = CHARGING_STREAKS,
    min_span: float = 0.08,
    expect_vertical: bool = False,
    expect_period_m: float | None = None,
    min_structure_snr: float | None = None,
    expect_bands: int | None = None,
) -> dict[str, Any]:
    """Check instrument state and picture health at 0 write cost.

    Returns dict(ok, flags, checks, summary).
    """
    ctrl = controls or {}
    stage = readouts.get("stage") or {}
    flags: list[str] = []
    checks: dict[str, Any] = {}

    # 1. Gun transmission
    gun = readouts.get("gunTransmission")
    if gun is not None:
        gun = float(gun)
        checks["gunTransmission"] = round(gun, 4)
        if gun < min_gun:
            flags.append(f"gun_low:{gun:.3f}<{min_gun}")

    # 2. Charging & touch alarm
    chg = bool(readouts.get("charging", False))
    alarm = bool(readouts.get("touchAlarm", False))
    checks["charging"] = chg
    checks["touchAlarm"] = alarm
    if chg:
        flags.append("charging")
    if alarm:
        flags.append("touch_alarm")

    # 3. Full resolution (control + pixel-doubling check)
    res_ctl = ctrl.get("res")
    full_px = is_full_resolution(img)
    checks["res"] = res_ctl
    checks["full_resolution_pixels"] = full_px
    if require_full_res:
        if res_ctl is not None and res_ctl != "1024x768":
            flags.append(f"res_not_full:{res_ctl}")
        if not full_px:
            flags.append("pixel_doubled")

    # 4. Focus near WD - focus_offset_m
    foc = readouts.get("focus")
    wd = stage.get("wd")
    if foc is not None and wd is not None:
        dev = float(foc) - (float(wd) - focus_offset_m)
        checks["focus_dev_um"] = round(dev * 1e6, 1)
        if abs(dev) > max_focus_dev_m:
            flags.append(f"focus_off_wd:{dev * 1e6:+.0f}um")

    # 5. Stage tilt & rotation
    tilt = float(stage.get("tilt") or 0.0)
    checks["tilt_deg"] = round(math.degrees(tilt), 2)
    if expect_flat and abs(tilt) > 0.015:
        flags.append(f"tilted:{math.degrees(tilt):.1f}deg")

    rot = float(stage.get("rot") or 0.0)
    srot = float(ctrl.get("srot") or 0.0)
    net_rot = _wrap_pi(rot + srot)
    checks["rot_deg"] = round(math.degrees(_wrap_pi(rot)), 2)
    checks["srot_deg"] = round(math.degrees(_wrap_pi(srot)), 2)
    if expect_unrotated:
        # Either rot==0 (preferred) or rot+srot==0 (cancelled) or rot==0 with intentional 90-deg fast-axis srot
        if abs(_wrap_pi(rot)) > 0.02 and abs(net_rot) > 0.03:
            flags.append(f"rotated:rot={math.degrees(_wrap_pi(rot)):.1f}deg,srot={math.degrees(_wrap_pi(srot)):.1f}deg")

    # 6. Picture quality (clipping, dynamic range, streaks)
    hi_c, lo_c = clipped(img)
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    p1, p99 = np.percentile(a, (1, 99))
    span = float((p99 - p1) / 65535.0)
    stk = float(streaks(a))
    checks["clipped_high"] = round(hi_c, 4)
    checks["clipped_low"] = round(lo_c, 4)
    checks["contrast_span"] = round(span, 3)
    checks["streaks"] = round(stk, 3)
    lo_limit = max(max_clip, 0.08) if str(readouts.get("detector", "")).lower() == "bse" else max_clip
    if hi_c > max_clip:
        flags.append(f"clipped_high:{hi_c:.3f}")
    if lo_c > lo_limit:
        flags.append(f"clipped_low:{lo_c:.3f}")
    if span < min_span:
        flags.append(f"low_contrast:{span:.3f}")
    if stk > max_streaks:
        flags.append(f"streaks:{stk:.3f}")

    # 7. Orientation & target structure checks
    if expect_vertical:
        ang_deg = math.degrees(line_direction(a))
        checks["line_dir_deg"] = round(ang_deg, 2)
        if abs(ang_deg) > 15.0:
            flags.append(f"not_vertical:{ang_deg:.1f}deg")

    px = readouts.get("pixel")
    if min_structure_snr is not None and px:
        ssnr = float(structure_snr(a, float(px), expect_period_m))
        checks["structure_snr"] = round(ssnr, 1)
        if ssnr < min_structure_snr:
            flags.append(f"weak_structure:{ssnr:.1f}<{min_structure_snr}")

    if expect_bands is not None:
        n_b = len(bands(a))
        checks["bands_found"] = n_b
        if n_b < expect_bands:
            flags.append(f"bands_missing:{n_b}<{expect_bands}")

    ok = len(flags) == 0
    summary = "OK" if ok else "FAIL: " + ", ".join(flags)
    return {"ok": ok, "flags": flags, "checks": checks, "summary": summary}
