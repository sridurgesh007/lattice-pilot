"""A4 Edge-Physics & Fast/Slow-Axis Calibration Sweep (soimems & asic, 1024x768).

Usage (live sandbox, with SEMTWIN_URL and SEMTWIN_KEY set in terminal):
    python scripts/calibrate_edges.py --specimen soimems --seed 74 --mag 2000
    python scripts/calibrate_edges.py --specimen asic --seed 1221 --mag 3000 --band 4

Usage (offline mock smoke test):
    python scripts/calibrate_edges.py --mock --specimen mems --seed 101 --mag 1600
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semagent.pipeline.imaging import is_full_resolution, register_and_average
from semagent.pipeline.measure import stripe_edge_variants, stripes
from semagent.pipeline.shapes import select_clean_strips
from semagent.twin.mock import MockClient
from semagent.twin.remote import connect


def run_sweep(specimen: str, seed: int, mag: float, use_mock: bool = False, frames: int = 2) -> dict:
    client = MockClient() if use_mock else connect()
    if client is None:
        raise RuntimeError("Set SEMTWIN_URL and SEMTWIN_KEY in your terminal (or pass --mock).")

    sess = client.session(specimen=specimen, seed=seed)
    try:
        ctrl = sess.get()
        ro = sess.readouts()
        wd = float((ro.get("stage") or {}).get("wd", 0.01))
        init = {"res": "1024x768", "mag": mag, "reduced": False, "tvScan": False, "tilt": 0.0,
                "rot": 0.0, "srot": 0.0, "bsX": 0.0, "bsY": 0.0, "focus": wd - 90e-6, "dwell": 1e-6}
        sess.set(**{k: v for k, v in init.items() if k in ctrl})
        # Use sandbox autoFocus / autoStig so optics are ground-truth sharp
        for act_name in ("autoSource", "autoFocus", "autoStig", "autoCB"):
            try:
                sess.act(act_name)
                sess.wait(0.8)
            except Exception:
                pass

        combos = [
            ("bse", 5000, 3, 0.0),
            ("bse", 7500, 3, 0.0),
            ("etd", 2000, 3, 0.0),
            ("etd", 5000, 3, 0.0),
            ("inlens", 2000, 3, 0.0),
            ("inlens", 5000, 1, 0.0),
            ("bse", 5000, 3, math.pi / 2.0),   # fast vs slow axis test!
        ]
        results = []
        print(f"\n=== A4 Calibration Sweep: {specimen} seed={seed} mag={mag:.0f}x (1024x768) ===")
        print(f"{'det':7s} {'hv':6s} {'sp':2s} {'srot':5s} | {'full':4s} | {'half_um':8s} {'maxg_um':8s} {'rim_um':8s} {'grv_um':8s} {'n':3s}")
        print("-" * 76)
        for det, hv, spot, srot in combos:
            req = {"detector": det, "hv": hv, "spot": spot, "srot": srot, "res": "1024x768", "dwell": 1e-6}
            sess.set(**{k: v for k, v in req.items() if k in ctrl})
            try:
                sess.act("autoSource")
                sess.wait(0.3)
            except Exception:
                pass
            stack = []
            last_ro = None
            for _ in range(frames):
                im, last_ro = sess.acquire()
                stack.append(im)
            avg, _ = register_and_average(stack)
            full_ok = is_full_resolution(stack[0])
            clean, _ = select_clean_strips(avg)
            px = float(last_ro["pixel"])
            ev = stripe_edge_variants(clean, px, "bright") or {}
            fmt = lambda k: f"{ev[k]['value']*1e6:8.4f}" if (k in ev and ev[k]["value"]) else "    None"
            cnt = ev.get("half", {}).get("count", 0)
            print(f"{det:7s} {hv:6d} {spot:2d} {math.degrees(srot):5.0f} | {str(full_ok):4s} | {fmt('half')} {fmt('maxgrad')} {fmt('rim')} {fmt('groove')} {cnt:3d}")
            results.append({"detector": det, "hv": hv, "spot": spot, "srot_deg": round(math.degrees(srot), 1),
                            "full_res": full_ok, "variants": ev})

        # Compare srot=0 vs srot=90 on BSE 5kV spot 3
        w0 = results[0]["variants"].get("half", {}).get("value")
        w90 = results[-1]["variants"].get("half", {}).get("value")
        if w0 and w90:
            diff_pct = abs(w0 - w90) / w0 * 100.0
            rec = "ROTATE (srot=pi/2 in-place)" if diff_pct > 0.3 else "KEEP srot=0 (drift < 0.3%)"
            print(f"\nFast vs slow axis delta (BSE 5kV): {diff_pct:.3f}% -> {rec}")
        return {"specimen": specimen, "seed": seed, "mag": mag, "results": results}
    finally:
        try:
            sess.close()
        except Exception:
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--specimen", default="soimems")
    ap.add_argument("--seed", type=int, default=74)
    ap.add_argument("--mag", type=float, default=2000.0)
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    run_sweep(args.specimen, args.seed, args.mag, use_mock=args.mock, frames=args.frames)
