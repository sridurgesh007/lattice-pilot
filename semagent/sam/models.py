"""Versions of SAM's mask decoder: train a candidate from masks a person accepted, test it on pictures it never saw,
and let a person switch to it or back. The agent may ask for training; only a person decides what is used.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

import cv2

from ..annotate import geometry as g
from ..store.db import Store
from ..store.ids import new_id
from .client import CKPT, MODEL_NAME, ROOT, SAM_PY, Segmenter

MIN_MASKS = 12          # accepted outlines needed before training is worth trying
MIN_GROUPS = 2          # from at least two runs: one can be held out to test on


class ModelRegistry:
    def __init__(self, store: Store, seg: Segmenter, tell=None):
        self.store, self.seg = store, seg
        self.tell = tell or (lambda kind, data: None)
        self.folder = Path(store.folder) / "models"
        self.training: str | None = None
        with store.tx() as db:      # a training run cut short by a restart cannot finish any more
            db.execute("UPDATE models SET status='failed', report=? WHERE status='training'",
                       (json.dumps({"error": "the console stopped during training"}),))
        act = self.active()
        if act:
            seg.decoder_path, seg.decoder_name = act["path"], act["id"]

    def active(self) -> dict | None:
        return self.store.one("SELECT * FROM models WHERE status='active'")

    def _examples(self) -> list[dict]:
        return self.store.rows("SELECT a.id, a.kind, a.geometry, a.source, a.image, a.run, i.path, i.width, i.height, a.created "
                               "FROM annotations a JOIN images i ON i.id=a.image "
                               "WHERE a.status='accepted' AND a.kind IN ('mask','polygon') ORDER BY a.created")

    def readiness(self) -> dict:
        ex = self._examples()
        groups = sorted({e["run"] for e in ex})
        why = []
        if not self.seg.worker.installed():
            why.append("SAM is not installed on this computer")
        if len(ex) < MIN_MASKS:
            why.append(f"{len(ex)} accepted outlines, need {MIN_MASKS}")
        if len(groups) < MIN_GROUPS:
            why.append(f"outlines from {len(groups)} run(s), need {MIN_GROUPS} so one can be held out")
        return {"accepted_outlines": len(ex), "pictures": len({e['image'] for e in ex}), "runs": len(groups),
                "ready": not why, "why": "; ".join(why) or "ready"}

    def status(self) -> dict:
        rows = self.store.rows("SELECT * FROM models ORDER BY created DESC LIMIT 10")
        act = self.active()
        return {"active": act["id"] if act else MODEL_NAME, "segmenter": self.seg.status(), "readiness": self.readiness(),
                "training": self.training,
                "versions": [{"id": r["id"], "status": r["status"], "reason": r["reason"], "created": r["created"],
                              "report": json.loads(r["report"]) if r["report"] else None} for r in rows]}

    def train(self, reason: str, steps: int = 300, wait: bool = False) -> dict:
        ready = self.readiness()
        if not ready["ready"]:
            raise ValueError(f"not ready to train: {ready['why']}")
        if self.training:
            raise ValueError(f"already training {self.training}")
        ex = self._examples()
        groups = sorted({e["run"] for e in ex}, key=lambda r: max(e["created"] for e in ex if e["run"] == r))
        held = [groups[-1]]                       # the newest run is the test: it was not seen in training
        mid = new_id("mdl")
        out = self.folder / mid
        (out / "masks").mkdir(parents=True, exist_ok=True)
        items = []
        for e in ex:
            geom = json.loads(e["geometry"])
            m = g.decode(g.rle_of(e["kind"], geom, e["width"], e["height"]))
            p = out / "masks" / f"{e['id']}.png"
            cv2.imwrite(str(p), m.astype("uint8") * 255)
            items.append({"image": e["path"], "mask": str(p), "group": e["run"], "annotation": e["id"], "prompt": self._prompt_box(e)})
        (out / "manifest.json").write_text(json.dumps({"items": items, "held": held}, indent=1))
        with self.store.tx() as db:
            db.execute("INSERT INTO models VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                       (mid, "sam2-mask-decoder", MODEL_NAME, str(out / "decoder.pt"), "training",
                        json.dumps([i["annotation"] for i in items if i["group"] not in held]),
                        json.dumps([i["annotation"] for i in items if i["group"] in held]), None, reason[:300], time.time(), None))
        self.training = mid
        self._changed()

        def work():
            cmd = [str(SAM_PY), "-u", "-m", "semagent.sam.train", "--manifest", str(out / "manifest.json"),
                   "--out", str(out), "--steps", str(steps), "--ckpt", str(CKPT)]
            try:
                with open(out / "train.log", "wb") as log:
                    done = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
                rep_path = out / "report.json"
                report = json.loads(rep_path.read_text()) if rep_path.exists() else {"error": f"training stopped (code {done.returncode})"}
                status = "candidate" if done.returncode == 0 and "error" not in report else "failed"
            except Exception as e:
                report, status = {"error": f"{type(e).__name__}: {e}"}, "failed"
            with self.store.tx() as db:
                db.execute("UPDATE models SET status=?, report=? WHERE id=?", (status, json.dumps(report), mid))
            self.training = None
            self.tell("model", {"model": mid, "status": status})
            self._changed()
        t = threading.Thread(target=work, daemon=True)
        t.start()
        if wait:
            t.join()
        return {"model": mid, "status": "training", "train_outlines": sum(i["group"] not in held for i in items),
                "held_out_outlines": sum(i["group"] in held for i in items), "held_out_runs": held}

    def _prompt_box(self, e: dict) -> list[float] | None:
        """The box a person or the agent actually drew for this outline, [x0, y0, x1, y1]: training and testing use the
        prompts people really give, not a perfect box around the answer."""
        src = json.loads(e["source"]) if e["source"] else {}
        for pid in src.get("prompts", []):
            p = self.store.one("SELECT kind, bbox FROM annotations WHERE id=?", pid)
            if p and p["kind"] in ("box", "polygon"):
                x, y, w, h = json.loads(p["bbox"])
                return [x, y, x + w, y + h]
        return None

    def activate(self, mid: str) -> dict:
        """A person's choice. 'original' switches back to the decoder SAM came with."""
        with self.store.tx() as db:
            if mid != "original":
                r = db.execute("SELECT status, path FROM models WHERE id=?", (mid,)).fetchone()
                if r is None or r[0] not in ("candidate", "active") or not r[1] or not Path(r[1]).exists():
                    raise ValueError("that version is not a finished candidate")
            db.execute("UPDATE models SET status='candidate' WHERE status='active'")
            if mid != "original":
                db.execute("UPDATE models SET status='active', decided=? WHERE id=?", (time.time(), mid))
        act = self.active()
        self.seg.decoder_path, self.seg.decoder_name = (act["path"], act["id"]) if act else (None, MODEL_NAME)
        self._changed()
        return {"active": self.seg.decoder_name}

    def _changed(self):
        if self.store.on_change:
            self.store.on_change()
