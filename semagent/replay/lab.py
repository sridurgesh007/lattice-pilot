"""Offline replay: re-measure stored pictures of earlier trials with a chosen method, in seconds, without the
microscope. Use it to test a measurement change on every past trial of a task before spending sandbox time."""
from __future__ import annotations

import cv2
import numpy as np

from ..pipeline import measure as M

METHODS = {
    "auto": "the spec's quantity with the default method (measure())",
    "stripes": "widths of bright (or dark) stripes, edge fits",
    "stripe_pitch": "centre-to-centre spacing, with the whole-pattern fallback",
    "pattern_period": "period of the whole pattern only",
    "centred_gap": "the dark gap nearest the middle of the view",
    "gap_families": "alternating narrow/wide gaps: the narrow family",
    "edge_variants": "width under four edge definitions (rim, max slope, half level, groove)",
}


def _pictures(store, run: str, roles=("measure", "check", "check3")) -> list[dict]:
    return store.rows("SELECT s.seq, s.reason, i.id image, i.path, i.pixel, i.role FROM steps s JOIN images i ON i.id=s.image "
                      "WHERE s.run=? AND s.name='acquire' AND i.role IN (%s) ORDER BY s.seq" % ",".join("?" * len(roles)),
                      run, *roles)


def _one(img, pixel, method, quantity, phase, expect):
    a = img.astype(np.float64)
    if a.ndim == 3:
        a = a.mean(2)
    if method == "auto":
        r = M.measure(a, pixel, quantity, phase)
    elif method == "stripes":
        r = M.stripes(a, pixel, phase)
    elif method == "stripe_pitch":
        r = M.stripe_pitch(a, pixel, phase)
    elif method == "pattern_period":
        p = M.pattern_period(a.mean(0))
        return None if p is None else {"value": p[0] * pixel, "count": p[2], "method": "pattern period"}
    elif method == "centred_gap":
        r = M.centred_gap(a, pixel, expect)
    elif method == "gap_families":
        r = M.gap_families(a, pixel)
    elif method == "edge_variants":
        v = M.stripe_edge_variants(a, pixel, phase)
        return None if v is None else {"value": (v.get("half") or {}).get("value"), "variants":
                                       {k: x["value"] for k, x in v.items()}, "method": "edge variants"}
    else:
        raise ValueError(f"unknown method {method}: one of {sorted(METHODS)}")
    return None if r is None else {"value": r.value, "count": r.count, "method": r.method}


def replay(store, runs: list[str], method: str = "auto", quantity: str = "width", phase: str = "bright",
           expect: float | None = None, roles=("measure", "check", "check3"), crop: list[float] | None = None) -> dict:
    """crop: [x0, y0, x1, y1] as fractions of the picture, to replay a region only."""
    out = []
    for run in runs:
        vals = []
        for p in _pictures(store, run, roles):
            img = cv2.imread(p["path"], -1)
            if img is None:
                continue
            if crop:
                h, w = img.shape[:2]
                img = img[int(crop[1] * h):int(crop[3] * h), int(crop[0] * w):int(crop[2] * w)]
            got = _one(img, p["pixel"], method, quantity, phase, expect)
            vals.append({"image": p["image"], "role": p["role"], "pixel_nm": round(p["pixel"] * 1e9, 2),
                         **({"value": got["value"], "count": got.get("count"), "method": got["method"],
                             **({"variants": got["variants"]} if "variants" in got else {})} if got else {"value": None})})
        good = [v["value"] for v in vals if v.get("value")]
        spread = (max(good) - min(good)) / np.mean(good) if len(good) > 1 else None
        out.append({"run": run, "pictures": vals, "agree": round(float(spread), 4) if spread is not None else None})
    return {"method": method, "runs": out}
