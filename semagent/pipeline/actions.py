"""General actions: each corrects or checks one thing on any specimen and reports numbers, never a plan.

The pipeline runs the ones the recipe switches on; the agent can call any of them on its own and decide from what
they report. None of them uses the automatic procedures, which scored runs lock.
"""
from __future__ import annotations

import math

import numpy as np

from .imaging import box_blur, sharpness

GUN = ("gtX", "gtY", "gsX", "gsY")


# ---- looking ----
CHARGING_STREAKS = 0.11      # clean pictures score 0.02-0.08, charged ones 0.14+


def streaks(img: np.ndarray) -> float:
    """Scan-line streaking, a sign of charging: how much each line's brightness jumps against its neighbours,
    relative to the picture's range."""
    a = img.astype(np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    lo, hi = np.percentile(a, (1, 99))
    r = np.median(a, axis=1)
    sm = np.convolve(r, np.ones(15) / 15, mode="same")
    return float(np.std((r - sm)[10:-10]) / max(hi - lo, 1))


def assess(img: np.ndarray, pixel: float | None = None) -> dict:
    """What a picture is like: sharpness, contrast, noise, clipping, and the direction and strength of its lines."""
    a = img.astype(np.float64)
    lo, hi = np.percentile(a, (1, 99))
    span = (hi - lo) / 65535
    noise = float(np.median(np.abs(np.diff(a[:, ::2], axis=1)))) / 0.954 / max(hi - lo, 1)   # robust, relative to the range
    sm = box_blur(a, 1)
    gy, gx = np.gradient(sm)
    jxx, jyy, jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    coherence = math.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / max(jxx + jyy, 1e-12)
    # direction the lines run in (degrees, 0 = left to right), from the dominant gradient direction
    grad_dir = 0.5 * math.atan2(2 * jxy, jxx - jyy)
    line_deg = math.degrees(grad_dir) + 90
    line_deg = (line_deg + 90) % 180 - 90
    off_axis = min(abs(line_deg), abs(abs(line_deg) - 90))
    return {"sharpness": round(sharpness(img, 60), 1), "contrast_span": round(float(span), 3), "noise": round(noise, 3),
            "clipped_high": round(float((img >= 65535).mean()), 4), "clipped_low": round(float((img <= 0).mean()), 4),
            "line_deg": round(line_deg, 2), "line_strength": round(coherence, 3), "off_axis_deg": round(off_axis, 2),
            "pixel_m": pixel, "streaks": round(streaks(img), 3), "charging": streaks(img) > CHARGING_STREAKS}


# ---- correcting ----
def align_gun(s, target: float = 0.95, rounds: int = 2) -> dict:
    """Maximise gun transmission in <=9 writes per round using separable log-parabola fits + one joint apply.

    Because gun transmission is separable across (gtX, gtY, gsX, gsY), probing each axis around the same baseline
    and applying all four optimal values together takes 9 writes instead of 16.
    """
    start = float(s.readouts().get("gunTransmission", 1.0))
    if start >= target:
        return {"before": round(start, 3), "after": round(start, 3), "changed": False}
    values = s.get()
    cur = {k: float(values.get(k, 0.0)) for k in GUN}
    best = start
    step = 0.3

    for _ in range(rounds):
        base_vals = dict(cur)
        base_t = best
        opt = dict(cur)
        prev_k = None
        for k in GUN:
            x0 = base_vals[k]
            lo_x = float(np.clip(x0 - step, -1.0, 1.0))
            hi_x = float(np.clip(x0 + step, -1.0, 1.0))
            # Reset previous axis back to baseline in the same write as probing this axis's low point
            req = {k: lo_x}
            if prev_k is not None:
                req[prev_k] = base_vals[prev_k]
            s.set(**req, _reason=f"align gun: probe {k}={lo_x:.3f}")
            y_lo = float(s.readouts().get("gunTransmission", 0.0))
            s.set(**{k: hi_x}, _reason=f"align gun: probe {k}={hi_x:.3f}")
            y_hi = float(s.readouts().get("gunTransmission", 0.0))
            ls = [math.log(max(y, 1e-6)) for y in (y_lo, base_t, y_hi)]
            bend = ls[0] - 2 * ls[1] + ls[2]
            if bend < -1e-9:
                x_opt = x0 + 0.5 * step * (ls[0] - ls[2]) / bend
            else:
                x_opt = [lo_x, x0, hi_x][int(np.argmax([y_lo, base_t, y_hi]))]
            opt[k] = float(np.clip(x_opt, max(-1.0, x0 - 2 * step), min(1.0, x0 + 2 * step)))
            prev_k = k
        # Apply all 4 optimal values in one joint write
        s.set(**opt, _reason="align gun: apply optimal gtX/gtY/gsX/gsY together")
        best = float(s.readouts().get("gunTransmission", 0.0))
        cur = dict(opt)
        if best >= target:
            break
        step /= 2.0
    return {"before": round(start, 3), "after": round(best, 3), "changed": True, "gun": {k: round(v, 4) for k, v in cur.items()}}


def level_stage(s) -> dict:
    """Stage tilt to zero, so lengths in the picture are not foreshortened."""
    t = float(s.readouts()["stage"].get("tilt", 0.0))
    if abs(t) < 1e-4:
        return {"tilt_before_deg": 0.0, "changed": False}
    s.set(tilt=0.0, _reason=f"level the stage (tilt was {math.degrees(t):.1f}°)")
    return {"tilt_before_deg": round(math.degrees(t), 2), "changed": True}


def reset_beam_shift(s) -> dict:
    """A beam shift moves the picture away from where the stage says it is, so stage moves miss. Reset it to 0:
    the button if the run allows it, else the two controls. One write."""
    v = s.get()
    bx, by = float(v.get("bsX", 0.0) or 0.0), float(v.get("bsY", 0.0) or 0.0)
    if abs(bx) < 1e-8 and abs(by) < 1e-8:
        return {"changed": False}
    try:
        s.act("beamShiftReset", _reason=f"beam shift ({bx * 1e6:.1f}, {by * 1e6:.1f}) um offsets the picture from the stage")
        how = "button"
    except Exception:
        s.set(bsX=0.0, bsY=0.0, _reason=f"beam shift ({bx * 1e6:.1f}, {by * 1e6:.1f}) um offsets the picture from the stage")
        how = "controls"
    return {"changed": True, "before_um": [round(bx * 1e6, 2), round(by * 1e6, 2)], "how": how}


def unrotate(s) -> dict:
    """Cancel a stage rotation with the scan rotation (srot = -rot): one write, no stage movement. The picture then shows
    the sample as at rot 0, references match as taught, and the documented pixel-to-stage formula holds again."""
    ro = s.readouts()
    rot = float((ro.get("stage") or {}).get("rot") or 0.0)
    rot = (rot + math.pi) % (2 * math.pi) - math.pi            # the same angle, between -180 and 180 deg
    srot = float(s.get().get("srot", 0.0))
    if abs(rot) < 0.005:                       # no stage rotation: a scan rotation alone is left to straighten
        return {"changed": False, "stage_rot_deg": 0.0, "srot_deg": round(math.degrees(srot), 2)}
    target = float(np.clip(-rot, -math.pi, math.pi))
    s.set(srot=target, _reason=f"cancel the stage rotation ({math.degrees(rot):.1f} deg) with the scan rotation")
    return {"changed": True, "stage_rot_deg": round(math.degrees(rot), 2), "srot_before_deg": round(math.degrees(srot), 2),
            "srot_deg": round(math.degrees(target), 2)}


def straighten(s, min_strength: float = 0.25, tolerance_deg: float = 0.5) -> dict:
    """Turn the scan so the main lines run along the picture's axes. Only when the picture has clear lines."""
    img, ro = s.acquire("rotation", _reason="picture to judge the scan rotation")
    a = assess(img, ro.get("pixel"))
    if a["line_strength"] < min_strength:
        return {"changed": False, "why": f"no clear lines (strength {a['line_strength']})", **a}
    if a["off_axis_deg"] <= tolerance_deg:
        return {"changed": False, "why": f"already within {tolerance_deg}°", **a}
    deg = a["line_deg"]
    nearest = min((0, 90, -90), key=lambda t: abs(deg - t))
    turn = deg - nearest
    srot0 = float(s.get().get("srot", 0.0))
    for sign in (1, -1):
        s.set(srot=float(np.clip(srot0 + sign * math.radians(turn), -math.pi, math.pi)),
              _reason=f"turn the scan by {sign * turn:.2f}° to straighten the lines")
        img, ro = s.acquire("rotation", _reason="check the rotation")
        b = assess(img, ro.get("pixel"))
        if b["off_axis_deg"] < a["off_axis_deg"]:
            return {"changed": True, "turned_deg": round(sign * turn, 2), "off_axis_before": a["off_axis_deg"],
                    "off_axis_after": b["off_axis_deg"]}
    s.set(srot=srot0, _reason="neither direction helped: rotation put back")
    return {"changed": False, "why": "turning did not straighten the lines", **a}


def stigmate(s, step: float = 0.025, n: int = 5, rsize: int = 30, mode: str | None = None) -> dict:
    """Sweep each stigmator with a fine step (0.025, matching real ±0.03 misalignments) and keep the sharpest value.

    Uses full-FOV low-res frames by default (`mode='small'`) so insulators never suffer reduced-area burn scars.
    """
    v = s.get()
    from .imaging import end_sweep, sweep_frames
    rsize = sweep_frames(s, rsize, "fast frames for stigmator sweep", mode=mode)
    dt = max(0.05, 1.2 * s.readouts()["frameTime"])
    out = {}
    for k in ("stigX", "stigY"):
        c = float(v.get(k, 0.0))
        xs = np.clip(c + step * (np.arange(n) - n // 2), -1, 1)
        q = []
        for x in xs:
            s.set(**{k: float(x)})
            s.wait(dt)
            q.append(sharpness(s.image(), rsize))
        xs, q = list(xs), list(q)
        for _ in range(3):                    # best at the end of the sweep: the optimum lies further out, keep going
            i = int(np.argmax(q))
            if 0 < i < len(xs) - 1:
                break
            nxt = xs[i] + (step if i == len(xs) - 1 else -step)
            if abs(nxt) > 1:
                break
            s.set(**{k: float(nxt)})
            s.wait(dt)
            val = sharpness(s.image(), rsize)
            if i == len(xs) - 1:
                xs.append(nxt); q.append(val)
            else:
                xs.insert(0, nxt); q.insert(0, val)
        xs, q = np.array(xs), np.array(q)
        n_ = len(xs)
        i = int(np.argmax(q))
        best = float(xs[i])
        if 0 < i < n_ - 1:
            bend = q[i - 1] - 2 * q[i] + q[i + 1]
            if bend < 0:
                best += 0.5 * step * (q[i - 1] - q[i + 1]) / bend
        s.set(**{k: float(np.clip(best, -1, 1))}, _reason=f"sharpest {k}")
        out[k] = round(best, 4)
        out[k + "_gain"] = round(float(max(q)) / max(float(q[list(xs).index(min(xs, key=lambda x: abs(x - c)))]), 1e-9), 3)
        out[k + "_at_edge"] = bool(i in (0, n_ - 1))
    end_sweep(s, "back to full frames", mode=mode)
    return out


# ---- searching ----
def spiral_offsets(rings: int):
    """Field-of-view steps around the start: ring 1 has 8 places, ring 2 has 16, ..."""
    yield 0, 0
    for r in range(1, rings + 1):
        for i in range(-r, r + 1):
            for j in range(-r, r + 1):
                if max(abs(i), abs(j)) == r:
                    yield i, j
