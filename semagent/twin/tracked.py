"""Records every instrument call of a run as a step: what was asked, what came back, how long it took.

Wraps a session from the real client or the stand-in. The caller sees the same methods.
Each step stores a small summary of the state after it, never the whole picture: pictures are files.
"""
from __future__ import annotations

import time

from ..store.db import Store

KEEP = ("t", "mag", "hfw", "pixel", "focus", "frameTime", "detector", "spot", "dwell", "hv", "touchAlarm", "charging", "stage")


def brief_state(ro: dict | None) -> dict | None:
    return None if ro is None else {k: ro[k] for k in KEEP if k in ro}


class Stopped(Exception):
    """A person pressed Stop: the next instrument call is not sent."""


class BudgetLow(Exception):
    """The run's write budget (control changes and buttons) is nearly used: the rest is kept for the answer."""


WRITES = ("set", "act", "submit")


class TrackedSession:
    def __init__(self, session, store: Store, run: str, actor: str = "code", stop=None):
        self.s, self.store, self.run, self.actor = session, store, run, actor
        self.stop = stop                      # a threading.Event set by the Stop button
        self.writes = 0                       # control changes, buttons and submissions sent (what the budget counts)
        self.write_limit: int | None = None   # stop sending writes (except submit) at this count
        self.last_image: str | None = None
        self.last_readouts: dict | None = None
        self._ro_fresh = False                # the cached readouts came with the latest command's answer
        self.requests = 0                     # every request to the server, tracked or not
        self.request_s = 0.0                  # time spent waiting for those requests

    @property
    def challenge(self):
        return self.s.challenge

    def _call(self, name: str, inp: dict | None, fn, image_role: str | None = None, reason: str = ""):
        if self.stop is not None and self.stop.is_set() and name != "submit":
            self.store.add_step(self.run, "user", "control", "stop", {"before": name}, None, "warn",
                                "a person pressed Stop: nothing more is sent to the microscope")
            raise Stopped("stopped by a person")
        if name in ("set", "act") and self.write_limit is not None and self.writes >= self.write_limit:
            self.store.add_step(self.run, "code", "control", "budget", {"before": name},
                                {"writes": self.writes, "limit": self.write_limit}, "warn",
                                "write budget reached: the remaining writes are kept for the answer")
            raise BudgetLow(f"write budget reached ({self.writes} of {self.write_limit} used)")
        if name in WRITES:
            self.writes += 1
        start = time.perf_counter()
        self.requests += 1
        if name in ("set", "act", "wait", "acquire", "submit"):
            self._ro_fresh = False                  # only an answer that carries readouts makes the cache fresh again
        try:
            out = fn()
        except Exception as e:     # recorded, then passed on: the caller decides what to do
            ms = (time.perf_counter() - start) * 1000
            self.request_s += ms / 1000
            code = getattr(e, "code", type(e).__name__)
            self.store.add_step(self.run, self.actor, "instrument", name, inp, {"error": str(e), "code": code}, "error", reason, None, ms)
            raise
        ms = (time.perf_counter() - start) * 1000
        self.request_s += ms / 1000
        result, img_id, ro = out, None, None
        if image_role is not None:
            img, ro = out
            img_id = self.store.save_image(self.run, img, ro.get("pixel"), brief_state(ro), image_role)
            self.last_image = img_id
            result = {"image": img_id, "shape": list(img.shape)}
        elif isinstance(out, dict) and "readouts" in out:
            ro = out["readouts"]
            result = {k: v for k, v in out.items() if k not in ("readouts", "controls")}
        elif name == "readouts":
            ro = out
        if ro is not None:
            self.last_readouts, self._ro_fresh = ro, True
            result = {**(result if isinstance(result, dict) else {"result": result}), "state": brief_state(ro)}
        status = "warn" if (ro or {}).get("touchAlarm") or (isinstance(out, dict) and out.get("errors")) else "ok"
        if name == "submit" and isinstance(out, dict) and not out.get("correct"):
            status = "error"
        self.store.add_step(self.run, self.actor, "instrument", name, inp, result, status, reason,
                            (ro or {}).get("t"), ms, img_id)
        return out

    # The official Session methods, each recorded.
    def schema(self):
        return self._call("schema", None, self.s.schema)

    def _timed(self, fn):
        t = time.perf_counter()
        try:
            return fn()
        finally:
            self.requests += 1
            self.request_s += time.perf_counter() - t

    def get(self):
        return self._timed(self.s.get)

    def readouts(self, fresh: bool = False):
        """The instrument's readouts. Every command's answer already carries them, so the cached copy is returned
        unless time has passed since (a wait) or fresh is asked: each saved request is time the score does not count."""
        if not fresh and self._ro_fresh and self.last_readouts is not None:
            return self.last_readouts
        ro = self._timed(self.s.readouts)
        self.last_readouts, self._ro_fresh = ro, True
        return ro

    def state(self):
        return self.s.state()

    def set(self, _reason: str = "", **values):
        return self._call("set", values, lambda: self.s.set(**values), reason=_reason)

    def act(self, name: str, _reason: str = ""):
        return self._call("act", {"name": name}, lambda: self.s.act(name), reason=_reason)

    def wait(self, seconds: float, _reason: str = ""):
        return self._call("wait", {"seconds": seconds}, lambda: self.s.wait(seconds), reason=_reason)

    def acquire(self, _role: str = "frame", _reason: str = ""):
        return self._call("acquire", {"role": _role}, self.s.acquire, image_role=_role, reason=_reason)

    def image(self):
        return self._timed(self.s.image)

    def submit(self, _reason: str = "", **answer):
        return self._call("submit", answer, lambda: self.s.submit(**answer), reason=_reason)

    def give_up(self):
        return self._call("give_up", None, self.s.give_up)

    def close(self):
        return self._call("close", None, self.s.close)
