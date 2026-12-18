"""References: taught examples of what to look for, kept as part of episodic memory.

A reference is an annotation (usually a box around the structure that holds the feature, such as a comb of
electrodes) on a picture with a known pixel size, saved for a specimen and a measurement key (quantity:feature).
The crop is stored as a file, so a reference survives the picture's run and can be shown to the agent.

Trust:
- 'approved': made from an annotation a person accepted. Used in sandbox and scored runs.
- 'trial': made by the agent. Used in sandbox runs; used in scored runs only once it has led to a confident
  measurement at least once (hits >= 1) and has not failed more often than it worked.
- 'retired': kept for the record, never used.
Every use is recorded (hits / misses), and recall ranks by trust, then by track record, then by recency.
"""
from __future__ import annotations

import hashlib
import json
import math
import time

import cv2
import numpy as np

from ..store.ids import new_id
from ..pipeline.reference import crop
from ..store.db import Store

SCHEMA = """
CREATE TABLE IF NOT EXISTS refs(
  id TEXT PRIMARY KEY, key TEXT NOT NULL, specimen TEXT, label TEXT NOT NULL DEFAULT '',
  annotation TEXT REFERENCES annotations(id), image TEXT REFERENCES images(id), run TEXT REFERENCES runs(id),
  path TEXT NOT NULL, pixel REAL NOT NULL, mag REAL, size_m TEXT NOT NULL, stage TEXT,
  status TEXT NOT NULL CHECK(status IN ('approved','trial','retired')), author TEXT NOT NULL,
  hits INTEGER NOT NULL DEFAULT 0, misses INTEGER NOT NULL DEFAULT 0, last_used REAL, note TEXT, created REAL);
CREATE INDEX IF NOT EXISTS refs_by_key ON refs(key, specimen, status);
CREATE TABLE IF NOT EXISTS ref_uses(
  ref TEXT NOT NULL REFERENCES refs(id), run TEXT NOT NULL REFERENCES runs(id), step TEXT, success INTEGER,
  score REAL, created REAL);
CREATE INDEX IF NOT EXISTS ref_uses_by_ref ON ref_uses(ref);
"""


SAME_FEATURE = {"finger": "electrode", "fingers": "electrode", "electrodes": "electrode", "comb": "electrode",
                "pillars": "pillar", "pads": "pad", "tracks": "track", "lines": "line"}


def _feature(key: str) -> tuple[str, str]:
    """(quantity, feature) with plural and synonym words folded, so 'width:finger' finds 'width:electrode'."""
    q, _, f = key.partition(":")
    words = [SAME_FEATURE.get(w, w) for w in f.lower().replace("-", " ").split()]
    return q, (words[-1] if words else "")


def _wilson_low(hits: int, n: int, z: float = 1.0) -> float:
    if n == 0:
        return 0.0
    p = hits / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


class References:
    def __init__(self, store: Store):
        self.store = store
        with store.tx() as db:
            for stmt in filter(str.strip, SCHEMA.split(";")):
                db.execute(stmt)
            have = {r[1] for r in db.execute("PRAGMA table_info(refs)")}
            for col in ("picture_step", "taught_step", "place"):          # where in a trajectory it came from (added later)
                if col not in have:
                    db.execute(f"ALTER TABLE refs ADD COLUMN {col} TEXT")

    def save(self, annotation: dict, image_row: dict, img: np.ndarray, key: str, specimen: str | None,
             author: str, note: str = "", place: dict | None = None) -> dict:
        if not image_row.get("pixel"):
            raise ValueError("the picture has no pixel size, so it cannot teach a size-independent reference")
        if annotation["status"] == "rejected":
            raise ValueError("a rejected annotation cannot become a reference")
        x, y, w, h = annotation["bbox"]
        if min(w, h) < 12:
            raise ValueError("draw a bigger box: a reference needs at least 12 pixels each way to keep its shape")
        c = crop(img, annotation["bbox"])
        ok, png = cv2.imencode(".png", c)
        data = png.tobytes()
        path = self.store.folder / "images" / f"ref_{hashlib.sha256(data).hexdigest()[:24]}.png"
        if not path.exists():
            path.write_bytes(data)
        st = json.loads(image_row.get("settings") or "{}")
        by_person = annotation["status"] == "accepted" and annotation.get("decided_by") in ("user", None)
        status = "approved" if (by_person or author == "user") else "trial"
        rid = new_id("ref")
        px = float(image_row["pixel"])
        with self.store.tx() as db:
            db.execute("INSERT INTO refs(id,key,specimen,label,annotation,image,run,path,pixel,mag,size_m,stage,status,author,hits,misses,last_used,note,created) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (rid, key, specimen, annotation.get("label") or "", annotation["id"], image_row["id"], image_row.get("run"),
                        str(path), px, st.get("mag"), json.dumps([w * px, h * px]), json.dumps(st.get("stage")),
                        status, author, 0, 0, None, note, time.time()))
        if place:
            with self.store.tx() as db:
                db.execute("UPDATE refs SET place=? WHERE id=?", (json.dumps(place), rid))
        pic = self.store.one("SELECT id FROM steps WHERE image=? AND kind='instrument' ORDER BY seq LIMIT 1", image_row["id"])
        if pic:
            with self.store.tx() as db:
                db.execute("UPDATE refs SET picture_step=? WHERE id=?", (pic["id"], rid))
        return self.summary(self.get(rid))

    def set_taught_step(self, rid: str, step: str) -> None:
        with self.store.tx() as db:
            db.execute("UPDATE refs SET taught_step=? WHERE id=?", (step, rid))

    def set_outline(self, rid: str, annotation_id: str) -> None:
        r = self.get(rid)
        place = json.loads(r["place"]) if r.get("place") else {}
        place["outline"] = annotation_id
        with self.store.tx() as db:
            db.execute("UPDATE refs SET place=? WHERE id=?", (json.dumps(place), rid))

    def outline_mask(self, r: dict):
        """The reference's SAM outline, cropped to its box (unless a person or the agent rejected it)."""
        from ..annotate import geometry as g
        place = json.loads(r["place"]) if r.get("place") else {}
        aid = place.get("outline")
        if not aid:
            return None
        o = self.store.one("SELECT * FROM annotations WHERE id=?", aid)
        a = self.store.one("SELECT bbox FROM annotations WHERE id=?", r["annotation"])
        img = self.store.one("SELECT width, height FROM images WHERE id=?", r["image"])
        if not o or o["status"] == "rejected" or not a or not img:
            return None
        m = g.decode(g.rle_of(o["kind"], json.loads(o["geometry"]), img["width"], img["height"]))
        x, y, w, h = (int(round(v)) for v in json.loads(a["bbox"]))
        return m[max(0, y):y + h, max(0, x):x + w].astype(bool)

    def remember_mag(self, rid: str, mag: float) -> None:
        """The measuring magnification at which this reference last gave a confident result: the next run starts there."""
        r = self.get(rid)
        place = json.loads(r["place"]) if r.get("place") else {}
        place["measure_mag"] = float(mag)
        with self.store.tx() as db:
            db.execute("UPDATE refs SET place=? WHERE id=?", (json.dumps(place), rid))

    def use(self, rid: str, run: str, step: str | None, success: bool, score: float | None = None) -> None:
        """Record one use of a reference in a run, with the step where it matched, so its history can be traced."""
        with self.store.tx() as db:
            db.execute("INSERT INTO ref_uses VALUES(?,?,?,?,?,?)", (rid, run, step, int(success), score, time.time()))

    def trace(self, rid: str) -> dict:
        """Where a reference came from and every run that used it: for backtracking a bad result to its teaching."""
        r = self.get(rid)
        def step(sid):
            s = self.store.one("SELECT id, run, seq, actor, name, reason, image FROM steps WHERE id=?", sid) if sid else None
            return dict(s) if s else None
        chain, aid = [], r["annotation"]
        while aid:
            a = self.store.one("SELECT id, author, status, decided_by, label, note, parent FROM annotations WHERE id=?", aid)
            if not a:
                break
            chain.append({k: a[k] for k in ("id", "author", "status", "decided_by", "label", "note")})
            aid = a["parent"]
        uses = self.store.rows("SELECT u.run, u.step, u.success, u.score, u.created, r.specimen, r.outcome, r.value "
                               "FROM ref_uses u JOIN runs r ON r.id=u.run WHERE u.ref=? ORDER BY u.created", rid)
        return {**self.summary(r), "taught_in_run": r["run"], "picture_step": step(r.get("picture_step")),
                "taught_step": step(r.get("taught_step")), "annotation_history": chain, "uses": uses}

    def get(self, rid: str) -> dict:
        r = self.store.one("SELECT * FROM refs WHERE id=?", rid)
        if r is None:
            raise ValueError(f"no reference {rid}")
        return r

    def image(self, r: dict) -> np.ndarray:
        return cv2.imread(r["path"], cv2.IMREAD_UNCHANGED)

    def usable(self, r: dict, scored: bool) -> bool:
        if r["status"] == "retired":
            return False
        if r["status"] == "approved" or not scored:
            return True
        return r["hits"] >= 1 and r["hits"] >= r["misses"]

    def recall(self, key: str, specimen: str | None, scored: bool = False, k: int = 3) -> list[dict]:
        """Best references for this measurement on this specimen, then for this measurement on any specimen."""
        want = _feature(key)
        # A reference marks where a structure is, so it serves every quantity of that feature (width, pitch, gap);
        # the same quantity ranks first.
        rows = [r for r in self.store.rows("SELECT * FROM refs WHERE status!='retired'") if _feature(r["key"])[1] == want[1]]
        rows = [r for r in rows if self.usable(r, scored)]
        now = time.time()

        def rank(r):
            n = r["hits"] + r["misses"]
            return (r["specimen"] == specimen, _feature(r["key"]) == want, r["status"] == "approved", _wilson_low(r["hits"], n) if n else 0.5,
                    -(now - (r["last_used"] or r["created"])))
        rows.sort(key=rank, reverse=True)
        same = [r for r in rows if r["specimen"] == specimen]
        return (same or rows)[:k]

    def record(self, rid: str, success: bool) -> None:
        col = "hits" if success else "misses"
        with self.store.tx() as db:
            db.execute(f"UPDATE refs SET {col}={col}+1, last_used=? WHERE id=?", (time.time(), rid))

    def set_status(self, rid: str, status: str) -> dict:
        if status not in ("approved", "trial", "retired"):
            raise ValueError("status is approved, trial or retired")
        with self.store.tx() as db:
            db.execute("UPDATE refs SET status=? WHERE id=?", (status, rid))
        return self.summary(self.get(rid))

    def all(self) -> list[dict]:
        return [self.summary(r) for r in self.store.rows("SELECT * FROM refs ORDER BY created DESC")]

    def summary(self, r: dict) -> dict:
        size = json.loads(r["size_m"])
        return {"id": r["id"], "key": r["key"], "specimen": r["specimen"], "label": r["label"], "status": r["status"],
                "author": r["author"], "annotation": r["annotation"], "image": r["image"], "run": r["run"],
                "mag": r["mag"], "size_um": [round(size[0] * 1e6, 3), round(size[1] * 1e6, 3)],
                "hits": r["hits"], "misses": r["misses"], "note": r["note"],
                "place": json.loads(r["place"]) if r.get("place") else None}
