"""Recipes: tested ways to do one kind of measurement, with a record of how each version performed.

A recipe uses only controls the API reference lists (hv, spot, dwell, detector, contrast, brightness, mag,
focus, stigX/Y, reduced/rsize, res, tvScan) and our own pipeline settings. Which recipe to use is decided by
evidence, not by age:

* utility = (lower confidence bound of success) x (expected time factor e^(-t/t_ref))
* scored runs count 3 times as much as sandbox runs, and old results fade (half-life HALF_LIFE_DAYS)
* a version is retired only when it is clearly beaten: its upper bound is below the best version's lower
  bound after at least MIN_TRIALS tries. The last version that ever succeeded is never retired.
* identical bodies are stored once (same fingerprint), so the book cannot fill up with copies.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time

from ..store.db import Store, _json
from ..store.ids import new_id

HALF_LIFE_DAYS = 3.0
MIN_TRIALS = 2
KEEP_ACTIVE = 3
WEIGHT = {"scored": 3.0, "sandbox": 1.0, "offline": 0.5}

ALLOWED_SETUP = {"hv", "spot", "dwell", "detector", "contrast", "brightness", "res", "tvScan"}

DEFAULT = {
    "setup": {"hv": 5000, "spot": 3, "dwell": 1e-6, "detector": "bse"},   # BSE: material contrast without edge glow. Check in the sandbox.
    "search": {"survey_mag": 100, "survey_detector": "bse", "rows": 3, "finder": "classical", "text": None, "spiral_rings": 1,
               "after_reference": "handoff", "mode": "auto"},   # mode agent: after the corrections, the agent chooses the region
    # frame: how sweep pictures are taken. "reduced" = a reduced-area box of the full scan (the default);
    # "small" = the whole field at a low scan resolution (256x192). An experiment, switched per recipe.
    "focus": {"method": "sweep", "rsize": 25, "n": 5, "coarse_step": 6e-5, "fine_step": 2e-5, "frame": "small",
              "fine_n": 5},
    "stig": {"method": "none"},
    # General corrections, each switched on or off by the recipe (the agent decides per task):
    "prepare": {"align_gun": True, "beam_shift": True, "unrotate": True, "level": True, "straighten": True, "stigmate": True,
                "calibrate_motion": False, "contrast": True},
    # Interleaved parts (comb fingers): how much of the view the structure fills, and which set to measure.
    "parts": {"fill": 0.8, "group": "moving", "fast_axis": False, "gap_close": True, "gap_px": 50},
    "measure": {"method": "auto", "px_per_feature": 120, "frames": 2, "dwell": 2e-6, "features_min": 3,
                "min_mag": None},
    "check": {"second_mag_ratio": 0.8, "max_disagreement": 0.3, "fresh_patch": False},
}


def key_of(quantity: str, feature: str) -> str:
    return f"{quantity.strip().lower()}:{feature.strip().lower()}"


def fingerprint(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:20]


def validate(body: dict) -> dict:
    """Refuse anything the instrument does not have or that would be unsafe."""
    out = copy.deepcopy(DEFAULT)
    body = {k: v for k, v in body.items() if k != "specimen"}   # a label set by the book, not a setting
    for part, values in body.items():
        if part not in out and part != "notes":
            raise ValueError(f"unknown recipe part {part}")
        if part == "notes":
            out["notes"] = str(values)[:500]
            continue
        unknown = set(values) - set(out[part]) - ({"stage_wd"} if part == "setup" else set())
        if unknown:
            raise ValueError(f"unknown settings in {part}: {sorted(unknown)}")
        out[part].update(values)
    s = out["setup"]
    if set(s) - ALLOWED_SETUP - {"stage_wd"}:
        raise ValueError("setup may only use instrument controls")
    if not 1000 <= s["hv"] <= 30000 or not 1 <= s["spot"] <= 7 or not 1e-7 <= s["dwell"] <= 1e-4:
        raise ValueError("setup is outside the instrument's range")
    if s["detector"] not in ("etd", "bse", "inlens", "lvd"):
        raise ValueError("unknown detector")
    if "stage_wd" in s:
        raise ValueError("recipes may not move the stage height: that risks a touch alarm")
    if out["search"]["finder"] not in ("classical", "sam2", "sam3"):
        raise ValueError("unknown finder")
    return out


def _bounds(successes: float, trials: float, z: float = 1.64) -> tuple[float, float]:
    """Wilson interval: honest about how little a few tries prove."""
    if trials <= 0:
        return 0.0, 1.0
    p = successes / trials
    d = 1 + z * z / trials
    c = (p + z * z / (2 * trials)) / d
    h = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / d
    return max(0.0, c - h), min(1.0, c + h)


class RecipeBook:
    def __init__(self, store: Store, t_ref: float = 300.0):
        self.store, self.t_ref = store, t_ref

    def propose(self, quantity: str, feature: str, body: dict, origin: str, specimen: str | None = None,
                parent: str | None = None) -> str:
        body = validate(body)
        body["specimen"] = specimen
        key, fp = key_of(quantity, feature), fingerprint(body)
        same = self.store.one("SELECT id FROM recipes WHERE key=? AND fingerprint=?", key, fp)
        if same:
            return same["id"]
        rid = new_id("rec")
        with self.store.tx() as db:
            v = db.execute("SELECT COALESCE(MAX(version),0)+1 FROM recipes WHERE key=?", (key,)).fetchone()[0]
            db.execute("INSERT INTO recipes VALUES(?,?,?,?,?,?,?,?,?)", (rid, key, v, parent, _json(body), fp, "active", origin, time.time()))
        return rid

    def body(self, recipe: str) -> dict:
        return json.loads(self.store.one("SELECT body FROM recipes WHERE id=?", recipe)["body"])

    def record(self, recipe: str, run: str, success: bool, q: float | None, time_used: float | None, kind: str) -> None:
        with self.store.tx() as db:
            db.execute("INSERT OR REPLACE INTO recipe_outcomes VALUES(?,?,?,?,?,?,?)",
                       (recipe, run, int(success), q, time_used, kind, time.time()))
        self._tidy(self.store.one("SELECT key FROM recipes WHERE id=?", recipe)["key"])

    def stats(self, recipe: str) -> dict:
        now, s, n, times = time.time(), 0.0, 0.0, []
        for o in self.store.rows("SELECT * FROM recipe_outcomes WHERE recipe=?", recipe):
            w = WEIGHT.get(o["kind"], 1.0) * 0.5 ** ((now - o["created"]) / 86400 / HALF_LIFE_DAYS)
            n += w
            s += w * o["success"]
            if o["success"] and o["time_used"] is not None:
                times.append(o["time_used"])
        lo, hi = _bounds(s, n)
        t = sum(times) / len(times) if times else self.t_ref / 2
        tries = len(self.store.rows("SELECT 1 FROM recipe_outcomes WHERE recipe=?", recipe))
        return {"tries": tries, "weight": round(n, 2), "success_low": round(lo, 3), "success_high": round(hi, 3),
                "mean_time": round(t, 1), "utility": round(lo * math.exp(-t / self.t_ref), 4),
                "optimistic": round(hi * math.exp(-t / self.t_ref), 4), "ever_succeeded": bool(times)}

    def choose(self, quantity: str, feature: str, specimen: str | None, explore: bool = False) -> tuple[str | None, str]:
        """The recipe to start from, and why. Exact specimen first, then any specimen for the same task."""
        key = key_of(quantity, feature)
        for scope, rows in (("this specimen", self._active(key, specimen)), ("this task on other specimens", self._active(key, None))):
            if rows:
                pick = max(rows, key=lambda r: self.stats(r["id"])["optimistic" if explore else "utility"])
                st = self.stats(pick["id"])
                why = (f"version {pick['version']} for {scope}: {st['tries']} tries, success at least "
                       f"{st['success_low']:.0%}, about {st['mean_time']:.0f} s")
                return pick["id"], why
        return None, "no recipe yet for this task: starting from the general default"

    def _active(self, key: str, specimen: str | None) -> list[dict]:
        rows = self.store.rows("SELECT * FROM recipes WHERE key=? AND status='active' ORDER BY version", key)
        if specimen is None:
            return rows
        return [r for r in rows if json.loads(r["body"]).get("specimen") == specimen]

    def _tidy(self, key: str) -> None:
        rows = self._active(key, None)
        groups: dict = {}
        for r in rows:
            groups.setdefault(json.loads(r["body"]).get("specimen"), []).append(r)
        retire = []
        for members in groups.values():
            st = {r["id"]: self.stats(r["id"]) for r in members}
            best = max(st, key=lambda i: st[i]["utility"])
            for r in members:
                s = st[r["id"]]
                beaten = r["id"] != best and s["tries"] >= MIN_TRIALS and s["optimistic"] < st[best]["utility"]
                if beaten and not (s["ever_succeeded"] and not st[best]["ever_succeeded"]):
                    retire.append(r["id"])
            alive = [r for r in members if r["id"] not in retire]
            if len(alive) > KEEP_ACTIVE:   # too many: keep the best few, plus any never tried yet
                ranked = sorted(alive, key=lambda r: (st[r["id"]]["tries"] == 0, st[r["id"]]["utility"]), reverse=True)
                retire += [r["id"] for r in ranked[KEEP_ACTIVE:] if st[r["id"]]["tries"] > 0]
        if retire:
            with self.store.tx() as db:
                db.executemany("UPDATE recipes SET status='retired' WHERE id=?", [(i,) for i in retire])
