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


class TrackedSession:
    def __init__(self, session, store: Store, run: str, actor: str = "code"):
        self.s, self.store, self.run, self.actor = session, store, run, actor
        self.last_image: str | None = None
        self.last_readouts: dict | None = None

    @property
    def challenge(self):
        return self.s.challenge

    def _call(self, name: str, inp: dict | None, fn, image_role: str | None = None, reason: str = ""):
        start = time.perf_counter()
        try:
            out = fn()
        except Exception as e:     # recorded, then passed on: the caller decides what to do
            ms = (time.perf_counter() - start) * 1000
            code = getattr(e, "code", type(e).__name__)
            self.store.add_step(self.run, self.actor, "instrument", name, inp, {"error": str(e), "code": code}, "error", reason, None, ms)
            raise
        ms = (time.perf_counter() - start) * 1000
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
            self.last_readouts = ro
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

    def get(self):
        return self.s.get()

    def readouts(self):
        return self.s.readouts()                    # read-only and frequent: not recorded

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
        return self.s.image()

    def submit(self, _reason: str = "", **answer):
        return self._call("submit", answer, lambda: self.s.submit(**answer), reason=_reason)

    def give_up(self):
        return self._call("give_up", None, self.s.give_up)

    def close(self):
        return self._call("close", None, self.s.close)
