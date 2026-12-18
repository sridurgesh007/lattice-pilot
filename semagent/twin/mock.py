"""A stand-in for the Virtual SEM server, so the whole system can be built and tested offline.

It copies the official client's method names and reply shapes (semtwin.Client and semtwin.Session),
the budgets, the locked automatic procedures and the default scoring formula of the API reference.
It is NOT the organisers' simulator: its specimens and physics are our own simple models. Never tune
a method only on this stand-in; check it in the real sandbox.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.special import erf

W, H = 1024, 768
AUTO = ["autoFocus", "autoStig", "autoContrast", "autoBrightness", "autoCB", "autoLens", "autoStigCentre", "autoSource"]
ACTIONS = ["vent", "pump", "beamOn", "beamOff", "freeze", "resume", "zeroStig", "photo", "home", "beamShiftReset", *AUTO]
RES = {"1024x768": 1, "512x384": 2, "256x192": 4, "128x96": 8, "64x48": 16}
SPOT_SIGMA = {1: 1.2e-9, 2: 1.8e-9, 3: 2.6e-9, 4: 4e-9, 5: 6e-9, 6: 9e-9, 7: 14e-9}   # probe size [m]
SPOT_CURRENT = {k: 2 ** (k - 3) for k in SPOT_SIGMA}                                      # relative current


class MockError(RuntimeError):
    """Same fields as semtwin.TwinError, so callers handle both alike."""

    def __init__(self, status, code, detail="", retry_after=None):
        super().__init__(f"{status} {code}: {detail}")
        self.status, self.code, self.detail, self.retry_after = status, code, detail, retry_after


# ---- specimens ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Specimen:
    kind: str                   # "mems" (electrodes) or "optics" (pillars)
    seed: int
    centre: tuple[float, float]  # where the structure is, on the stage [m]
    size: float                 # true width or diameter [m]
    pitch: float                # [m]
    extent: float               # half-width of the patterned area [m]
    surface_wd: float           # height of the surface [m], the focus to aim for
    stig: tuple[float, float]   # hidden astigmatism [stig units]

    @staticmethod
    def make(kind: str, seed: int) -> "Specimen":
        r = np.random.default_rng(seed)
        centre = (float(r.uniform(-3e-4, 3e-4)), float(r.uniform(-3e-4, 3e-4)))
        stig = (float(r.uniform(-0.25, 0.25)), float(r.uniform(-0.25, 0.25)))
        wd = float(0.0100 - r.uniform(40e-6, 120e-6))
        if kind == "mems":
            w = float(r.uniform(2.0e-6, 6.0e-6))
            return Specimen(kind, seed, centre, w, w + float(r.uniform(2.5e-6, 6e-6)), 90e-6, wd, stig)
        if kind == "optics":
            d = float(r.uniform(250e-9, 700e-9))
            return Specimen(kind, seed, centre, d, d + float(r.uniform(300e-9, 900e-9)), 60e-6, wd, stig)
        raise ValueError(f"unknown specimen {kind}")

    def signal(self, x: np.ndarray, y: np.ndarray, sx: float, sy: float, detector: str) -> np.ndarray:
        """Detector signal 0..1 at specimen points, blurred by sx, sy [m] across x and y edges."""
        dx, dy = x - self.centre[0], y - self.centre[1]
        area = 0.5 * (1 + erf((self.extent - np.maximum(abs(dx), abs(dy))) / (math.sqrt(2) * max(sx, 1e-7))))
        if self.kind == "mems":
            u = (dx + self.pitch / 2) % self.pitch - self.pitch / 2
            inside, s = self.size / 2 - abs(u), sx
        else:
            u = (dx + self.pitch / 2) % self.pitch - self.pitch / 2
            v = (dy + self.pitch / 2) % self.pitch - self.pitch / 2
            inside, s = self.size / 2 - np.hypot(u, v), 0.5 * (sx + sy)
        part = 0.5 * (1 + erf(inside / (math.sqrt(2) * s))) * area
        edge = np.exp(-0.5 * (inside / (2.5 * s + 15e-9)) ** 2) * area          # secondary-electron edge glow
        texture = 0.04 * np.sin(x * 2.1e5 + 1.3) * np.sin(y * 1.7e5 + 0.4)       # something to focus on anywhere
        if detector == "bse":
            return 0.30 + 0.45 * part + texture
        return 0.25 + 0.30 * part + (0.35 if detector != "inlens" else 0.15) * edge + texture


@dataclass
class Challenge:
    id: str
    title: str
    brief: str
    specimen: str
    seed: int
    answer: str = "measure"
    tolerance: float = 0.03
    budget: dict = field(default_factory=lambda: {"time": 600.0, "dose": None, "actions": 2000, "attempts": None})
    t_ref: float = 300.0
    locked: tuple = tuple(AUTO) + ("misalign",)
    timing: str = "simulated"           # the real server defaults to wall; simulated makes tests repeatable

    def entry(self, status="available", score=0.0, session=None) -> dict:
        return {"id": self.id, "title": self.title, "brief": self.brief, "specimen": self.specimen, "budget": dict(self.budget),
                "answer": self.answer, "clock": {"mode": "simulated", "scale": 1.0}, "status": status,
                "attempts_left": self.budget["attempts"], "score": score, "session": session}

    def description(self) -> dict:
        unit = "m"
        return {**self.entry(), "timing": self.timing, "locked": sorted(self.locked),
                "answer_format": {"type": "measure", "fields": [{"name": "value", "unit": unit, "description": "the measured value"}],
                                  "tolerance": self.tolerance, "tolerance_unit": "relative",
                                  "accepted_when": "the relative error is within the tolerance"},
                "scoring": {"formula": "base * q * exp(-t / t_ref) - alarm_penalty * alarms - attempt_penalty * (attempt - 1)",
                            "custom": False, "base": 1000.0, "t_ref": self.t_ref, "dose_ref": None,
                            "alarm_penalty": 50.0, "attempt_penalty": 100.0, "notes": "never below 0"},
                "start": {"controls": {"mag": 300, "dwell": 1e-6, "detector": "etd"}}}


DEFAULT_TRACK = [
    Challenge("mems-electrode-width", "MEMS electrode width",
              "Measure the width of the electrodes of the comb drive on the MEMS die.", "mems", 101),
    Challenge("metalens-pillar-diameter", "Metalens pillar diameter",
              "Measure the diameter of the pillars of the metalens.", "optics", 202),
]


# ---- one instrument -----------------------------------------------------------------------------------------
CONTROLS = [  # key, kind, unit, min, max, start
    ("hv", "number", "V", 1000, 30000, 15000), ("mag", "number", "", 100, 500000, 300),
    ("focus", "number", "m", 0.0015, 0.04, 0.0112), ("spot", "int", "", 1, 7, 3),
    ("dwell", "number", "s", 1e-7, 1e-4, 1e-6), ("contrast", "number", "%", 0, 100, 50),
    ("brightness", "number", "%", -100, 100, 0), ("stigX", "number", "", -1, 1, 0), ("stigY", "number", "", -1, 1, 0),
    ("stageX", "number", "m", -6e-4, 6e-4, 0.0), ("stageY", "number", "m", -6e-4, 6e-4, 0.0),
    ("wd", "number", "m", 0.002, 0.03, 0.01), ("detector", "select", "", None, None, "etd"),
    ("reduced", "bool", "", None, None, False), ("rsize", "int", "%", 5, 100, 25),
    ("res", "select", "", None, None, "1024x768"), ("tvScan", "bool", "", None, None, False),
    # Listed like the real server's, so actions can set them; the stand-in does not draw their effect.
    ("srot", "number", "rad", -3.141592653589793, 3.141592653589793, 0.0), ("tilt", "number", "rad", 0.0, 0.7853981633974483, 0.0),
]
OPTIONS = {"detector": ["etd", "bse", "inlens", "lvd"], "res": list(RES)}
WD_MIN = 0.003


class MockSession:
    def __init__(self, specimen: Specimen, challenge: Challenge | None = None, start: dict | None = None, rng_seed: int = 0):
        self.sp, self.ch = specimen, challenge
        self.challenge = challenge.entry(status="open") if challenge else None
        self.id = f"mock-{specimen.kind}-{specimen.seed}"
        self.clock = {"mode": "simulated", "scale": 1.0}
        self.c = {k: v for k, _, _, _, _, v in CONTROLS}
        self.c.update((start or {}))
        self.t, self.frame_no, self.alarms, self.actions, self.attempts = 0.0, 0, 0, 0, 0
        self.status, self.score, self.wall0 = "open", 0.0, time.monotonic()
        self._img = np.zeros((H, W), np.uint16)
        self._rng = np.random.default_rng(rng_seed + specimen.seed)
        self.calls: list[str] = []

    # ---- the official Session methods ----
    def schema(self) -> dict:
        locked = set(self.ch.locked) if self.ch else set()
        ctl = []
        for k, kind, unit, lo, hi, _ in CONTROLS:
            d = {"key": k, "label": k, "value": self.c[k], "kind": kind, "unit": unit}
            if lo is not None:
                d.update(min=lo, max=hi)
            if k in OPTIONS:
                d["options"] = OPTIONS[k]
            ctl.append(d)
        return {"version": 1, "controls": ctl, "actions": [a for a in ACTIONS if a not in locked]}

    def get(self) -> dict:
        return dict(self.c)

    def set(self, **values) -> dict:
        self._write()
        known = {k for k, *_ in CONTROLS}
        bad = [k for k in values if k not in known]
        if bad:
            raise MockError(422, "unknown_control", f"unknown control {bad[0]}")
        applied, errors = {}, {}
        for k, v in values.items():
            spec = next(c for c in CONTROLS if c[0] == k)
            if k in OPTIONS and v not in OPTIONS[k]:
                errors[k] = "not an option"
                continue
            if spec[3] is not None:
                v = type(spec[5])(min(max(v, spec[3]), spec[4])) if not isinstance(spec[5], bool) else bool(v)
            self.c[k] = v
            applied[k] = v
        if self.c["wd"] < WD_MIN:
            self.alarms += 1
        return {"ok": not errors, "applied": applied, "errors": errors}

    def act(self, name: str) -> dict:
        self._write()
        if name not in self.schema()["actions"]:
            raise MockError(422, "unknown_action", "unknown action")
        if name == "autoFocus":
            self.c["focus"] = self.sp.surface_wd
        elif name == "autoStig":
            self.c["stigX"], self.c["stigY"] = self.sp.stig
        elif name in ("autoCB", "autoContrast", "autoBrightness"):
            self.c["contrast"], self.c["brightness"] = 62, -10
        elif name == "zeroStig":
            self.c["stigX"] = self.c["stigY"] = 0.0
        return {"ok": True}

    def readouts(self) -> dict:
        hfw = 0.127 / self.c["mag"]
        return {"t": round(self.t, 4), "vacuum": "vac", "beam": True, "sampleLoaded": True, "mag": self.c["mag"], "hfw": hfw,
                "pixel": hfw / W, "focus": self.c["focus"], "frameTime": self._frame_time(), "detector": self.c["detector"],
                "spot": self.c["spot"], "dwell": self.c["dwell"], "hv": self.c["hv"],
                "stage": {"x": self.c["stageX"], "y": self.c["stageY"], "wd": self.c["wd"], "tilt": 0.0, "rot": 0.0},
                "wdMin": WD_MIN, "touchAlarm": self.c["wd"] < WD_MIN, "charging": False,
                "scan": {"frame": self.frame_no, "progress": 0.0, "tv": self.c["tvScan"], "frozen": False}, "panel": {}}

    def state(self) -> dict:
        out = {"readouts": self.readouts(), "controls": self.get()}
        if self.ch:
            out["run"] = self._run_usage()
        return out

    def wait(self, seconds: float) -> dict:
        if not 0.001 <= seconds <= 60:
            raise MockError(422, "invalid", "seconds must be 0.001 to 60")
        self._check_open()
        frames = 0
        left = seconds
        while left >= self._frame_time() - 1e-9:
            left -= self._frame_time()
            self._scan()
            frames += 1
        self.t += seconds
        self._check_budget()
        return {"ok": True, "t": self.t, "frames": frames, **self.state()}

    def acquire(self, margin: float = 0.05):
        dt = min(self.readouts()["frameTime"] + margin, 60.0)
        ro = self.wait(dt)["readouts"]        # scan first, then read: as semtwin.Session.acquire does
        return self.image(), ro

    def image(self) -> np.ndarray:
        return self._img.copy()

    def submit(self, **answer) -> dict:
        self._write()
        if not self.ch:
            raise MockError(409, "not_a_run", "a sandbox has no answers")
        if set(answer) != {"value"} or not math.isfinite(answer["value"]):
            raise MockError(422, "bad_answer", "a measure answer has exactly one finite field: value")
        self.attempts += 1
        err = abs(answer["value"] - self.sp.size) / self.sp.size
        if err > self.ch.tolerance:
            return {"correct": False, "reason": "value out of tolerance", "score": 0.0, "attempts_left": None, "status": "open"}
        q = 1 - 0.5 * err / self.ch.tolerance
        t = self.t if self.ch.timing == "simulated" else time.monotonic() - self.wall0
        self.score = round(max(0.0, 1000 * q * math.exp(-t / self.ch.t_ref) - 50 * self.alarms - 100 * (self.attempts - 1)), 2)
        self.status = "solved"
        return {"correct": True, "reason": "correct", "score": self.score, "attempts_left": None, "status": "solved"}

    def give_up(self) -> dict:
        self.status = "abandoned"
        return {"status": "abandoned"}

    def close(self) -> None:
        self.status = "closed"

    # ---- physics, kept simple ----
    def _frame_time(self) -> float:
        step = RES[self.c["res"]] if not self.c["tvScan"] else 8
        n = (W // step) * (H // step)
        if self.c["reduced"]:
            n *= (self.c["rsize"] / 100) ** 2
        return float(n * self.c["dwell"] + 0.02)

    def _scan(self) -> None:
        c, sp = self.c, self.sp
        step = 8 if c["tvScan"] else RES[c["res"]]
        hfw = 0.127 / c["mag"]
        px = hfw / W
        x0, x1, y0, y1 = 0, W, 0, H
        if c["reduced"]:
            bw, bh = int(W * c["rsize"] / 100), int(H * c["rsize"] / 100)
            x0, y0 = (W - bw) // 2, (H - bh) // 2
            x1, y1 = x0 + bw, y0 + bh
        cols = np.arange(x0, x1, step) + step / 2
        rows = np.arange(y0, y1, step) + step / 2
        # Increasing stageX moves the content right, increasing stageY moves it down (API reference).
        X = (cols[None, :] - W / 2) * px - c["stageX"]
        Y = (rows[:, None] - H / 2) * px - c["stageY"]
        defocus = abs(c["focus"] - sp.surface_wd)
        ax, ay = c["stigX"] - sp.stig[0], c["stigY"] - sp.stig[1]
        probe = SPOT_SIGMA[int(c["spot"])] * (1 + 3000 / c["hv"])
        sx = probe + 0.004 * defocus + 40e-9 * abs(ax + ay) + 0.4 * px
        sy = probe + 0.004 * defocus + 40e-9 * abs(ax - ay) + 0.4 * px
        s = sp.signal(np.broadcast_to(X, (len(rows), len(cols))), np.broadcast_to(Y, (len(rows), len(cols))), sx, sy, c["detector"])
        electrons = s * 60 * (c["dwell"] / 1e-6) * SPOT_CURRENT[int(c["spot"])] * step * step / (1 if not c["tvScan"] else 4)
        s = self._rng.poisson(np.maximum(electrons, 0)) / np.maximum(electrons / np.maximum(s, 1e-6), 1e-6)
        gain = 10 ** ((c["contrast"] - 50) / 40)
        v = ((s - 0.5) * gain + 0.5 + c["brightness"] / 200) * 65535
        block = np.clip(v, 0, 65535).astype(np.uint16)
        block = np.repeat(np.repeat(block, step, 0), step, 1)[: y1 - y0, : x1 - x0]
        self._img[y0:y0 + block.shape[0], x0:x0 + block.shape[1]] = block
        self.frame_no += 1

    # ---- run bookkeeping ----
    def _run_usage(self) -> dict:
        return {"time_used": self.t, "wall_used": time.monotonic() - self.wall0, "sim_used": self.t,
                "timing": self.ch.timing, "actions_used": self.actions, "attempts_used": self.attempts}

    def _check_open(self):
        if self.status not in ("open",):
            raise MockError(409, "run_over", f"the run is {self.status}")

    def _write(self):
        self._check_open()
        if self.ch:
            self.actions += 1
            self._check_budget()

    def _check_budget(self):
        if not self.ch:
            return
        b = self.ch.budget
        if self.t > b["time"]:
            self.status = "budget-time"
        elif self.actions > b["actions"]:
            self.status = "budget-actions"
        if self.status != "open":
            raise MockError(409, "budget_spent", self.status)


class MockClient:
    """Mirrors semtwin.Client for the calls this project uses."""

    def __init__(self, track: list[Challenge] | None = None):
        self.track = [copy.deepcopy(c) for c in (track or DEFAULT_TRACK)]
        self.runs: dict[str, MockSession] = {}
        self.sandbox: MockSession | None = None

    def me(self) -> dict:
        return {"team": "mock", "operator": "local", "kind": "agent", "tester": False,
                "competition": {"slug": "mock", "title": "Offline stand-in", "state": "open"}}

    def challenges(self) -> list[dict]:
        out = []
        for c in self.track:
            r = self.runs.get(c.id)
            out.append(c.entry(status=r.status if r else "available", score=r.score if r else 0.0, session=r.id if r and r.status == "open" else None))
        return out

    def challenge(self, cid: str) -> dict:
        return self._find(cid).description()

    def start(self, cid: str) -> MockSession:
        ch = self._find(cid)
        r = self.runs.get(cid)
        if r and r.status == "open":
            return r
        if r:
            raise MockError(409, "challenge_done", r.status)
        self.runs[cid] = MockSession(Specimen.make(ch.specimen, ch.seed), ch, ch.description()["start"]["controls"])
        return self.runs[cid]

    def session(self, specimen: str | None = None, seed: int | None = None) -> MockSession:
        if self.sandbox and self.sandbox.status == "open":
            raise MockError(429, "session_limit", "close your sandbox first")
        self.sandbox = MockSession(Specimen.make(specimen or "mems", seed or 7))
        return self.sandbox

    def close(self) -> None:
        pass

    def _find(self, cid: str) -> Challenge:
        for c in self.track:
            if c.id == cid:
                return c
        raise MockError(404, "challenge_not_found", cid)
