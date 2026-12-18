"""One SQLite file holds everything a run leaves behind. Pictures are files next to it.

Steps are append-only: a correction is a new step, never an edit. Recipes keep every version.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from .ids import new_id

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS conversations(id TEXT PRIMARY KEY, title TEXT, created REAL);
CREATE TABLE IF NOT EXISTS messages(
  id TEXT PRIMARY KEY, conversation TEXT NOT NULL REFERENCES conversations(id), seq INTEGER NOT NULL,
  role TEXT NOT NULL CHECK(role IN ('user','assistant','system')), text TEXT NOT NULL,
  attachments TEXT NOT NULL DEFAULT '[]', edited_from TEXT REFERENCES messages(id), run TEXT, created REAL,
  UNIQUE(conversation, seq));
CREATE TABLE IF NOT EXISTS runs(
  id TEXT PRIMARY KEY, conversation TEXT REFERENCES conversations(id), kind TEXT NOT NULL CHECK(kind IN ('scored','sandbox','offline')),
  challenge TEXT, specimen TEXT, brief TEXT, spec TEXT, recipe TEXT, status TEXT NOT NULL DEFAULT 'open',
  outcome TEXT, score REAL, value REAL, time_used REAL, started REAL, ended REAL, failure TEXT);
CREATE TABLE IF NOT EXISTS steps(
  id TEXT PRIMARY KEY, run TEXT NOT NULL REFERENCES runs(id), seq INTEGER NOT NULL, parent TEXT REFERENCES steps(id),
  actor TEXT NOT NULL CHECK(actor IN ('agent','code','user','instrument')), kind TEXT NOT NULL, name TEXT NOT NULL,
  input TEXT, output TEXT, status TEXT NOT NULL CHECK(status IN ('ok','warn','error')), reason TEXT,
  t_sim REAL, t_wall REAL, ms REAL, image TEXT, created REAL, UNIQUE(run, seq));
CREATE TABLE IF NOT EXISTS images(
  id TEXT PRIMARY KEY, run TEXT REFERENCES runs(id), path TEXT NOT NULL, sha TEXT NOT NULL,
  width INTEGER, height INTEGER, pixel REAL, settings TEXT, role TEXT, created REAL);
CREATE TABLE IF NOT EXISTS attachments(
  id TEXT PRIMARY KEY, message TEXT, path TEXT NOT NULL, sha TEXT NOT NULL, mime TEXT, name TEXT, caption TEXT, created REAL);
CREATE TABLE IF NOT EXISTS recipes(
  id TEXT PRIMARY KEY, key TEXT NOT NULL, version INTEGER NOT NULL, parent TEXT REFERENCES recipes(id),
  body TEXT NOT NULL, fingerprint TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('draft','active','retired')),
  origin TEXT, created REAL, UNIQUE(key, version));
CREATE TABLE IF NOT EXISTS recipe_outcomes(
  recipe TEXT NOT NULL REFERENCES recipes(id), run TEXT NOT NULL REFERENCES runs(id), success INTEGER NOT NULL,
  q REAL, time_used REAL, kind TEXT, created REAL, PRIMARY KEY(recipe, run));
CREATE TABLE IF NOT EXISTS episodes(
  id TEXT PRIMARY KEY, run TEXT NOT NULL UNIQUE REFERENCES runs(id), key TEXT NOT NULL, specimen TEXT,
  outcome TEXT NOT NULL, failure TEXT, summary TEXT NOT NULL, words TEXT NOT NULL, evidence TEXT NOT NULL,
  uses INTEGER NOT NULL DEFAULT 0, created REAL);
CREATE TABLE IF NOT EXISTS lessons(
  id TEXT PRIMARY KEY, key TEXT NOT NULL, text TEXT NOT NULL, evidence TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('proposed','approved','rejected','switched_off')),
  helped INTEGER NOT NULL DEFAULT 0, failed INTEGER NOT NULL DEFAULT 0, created REAL);
CREATE TABLE IF NOT EXISTS annotations(
  id TEXT PRIMARY KEY, image TEXT NOT NULL REFERENCES images(id), run TEXT REFERENCES runs(id),
  kind TEXT NOT NULL CHECK(kind IN ('box','polygon','points','mask')), label TEXT NOT NULL DEFAULT '',
  geometry TEXT NOT NULL, bbox TEXT NOT NULL, area REAL NOT NULL,
  author TEXT NOT NULL CHECK(author IN ('user','agent','sam','code')),
  status TEXT NOT NULL CHECK(status IN ('draft','accepted','rejected','replaced')),
  parent TEXT REFERENCES annotations(id), version INTEGER NOT NULL DEFAULT 1, source TEXT, note TEXT,
  created REAL, decided REAL);
CREATE TABLE IF NOT EXISTS models(
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, base TEXT NOT NULL, path TEXT,
  status TEXT NOT NULL CHECK(status IN ('training','candidate','active','retired','failed')),
  trained_on TEXT, held_out TEXT, report TEXT, reason TEXT, created REAL, decided REAL);
CREATE INDEX IF NOT EXISTS annotations_by_image ON annotations(image, status);
CREATE INDEX IF NOT EXISTS steps_by_status ON steps(run, status);
CREATE INDEX IF NOT EXISTS recipes_by_key ON recipes(key, status);
CREATE INDEX IF NOT EXISTS episodes_by_key ON episodes(key, outcome);
"""


def _finite(v):
    """NaN and infinity are not valid JSON: a browser cannot read them. They are stored as null ('no value')."""
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite(x) for x in v]
    if isinstance(v, np.generic):
        return _finite(v.item())
    return v


def _json(v) -> str | None:
    return None if v is None else json.dumps(_finite(v), default=_plain, separators=(",", ":"), allow_nan=False)


def loads(text: str | None):
    """Reads stored JSON; records saved before NaN was cleaned still load, with null in its place."""
    return _finite(json.loads(text)) if text else None


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return {"array": list(o.shape), "dtype": str(o.dtype)}
    return str(o)


class Store:
    def __init__(self, folder: Path | str):
        self.folder = Path(folder)
        (self.folder / "images").mkdir(parents=True, exist_ok=True)
        (self.folder / "uploads").mkdir(parents=True, exist_ok=True)
        # timeout: two consoles (two operators) may share this file; a writer waits for the other instead of failing
        self._db = sqlite3.connect(self.folder / "semagent.sqlite", check_same_thread=False, isolation_level=None,
                                   timeout=15)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA busy_timeout=15000")
        self._lock = threading.RLock()
        self.on_change = None        # the console sets this to show new steps and messages live
        for table, col in (("annotations", "decided_by"), ("models", "decided_by")):      # added later: older databases lack them
            if col not in {r[1] for r in self._db.execute(f"PRAGMA table_info({table})")}:
                self._db.execute(f"ALTER TABLE {table} ADD COLUMN {col} TEXT")

    @contextmanager
    def tx(self):
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def rows(self, sql: str, *args) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, args).fetchall()]

    def one(self, sql: str, *args) -> dict | None:
        r = self.rows(sql, *args)
        return r[0] if r else None

    # ---- conversations and messages ----
    def conversation(self, title: str) -> str:
        cid = new_id("cnv")
        with self.tx() as db:
            db.execute("INSERT INTO conversations VALUES(?,?,?)", (cid, title, time.time()))
        return cid

    def message(self, conversation: str, role: str, text: str, attachments: list[str] = (), edited_from: str | None = None,
                run: str | None = None) -> str:
        mid = new_id("msg")
        with self.tx() as db:
            seq = db.execute("SELECT COALESCE(MAX(seq),0)+1 FROM messages WHERE conversation=?", (conversation,)).fetchone()[0]
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?,?,?)",
                       (mid, conversation, seq, role, text, _json(list(attachments)), edited_from, run, time.time()))
            if attachments:
                db.executemany("UPDATE attachments SET message=? WHERE id=?", [(mid, a) for a in attachments])
        if self.on_change:
            self.on_change()
        return mid

    def attach(self, data: bytes, name: str, mime: str, caption: str = "") -> str:
        if not data or len(data) > 15 * 2**20:
            raise ValueError("an attachment must be between 1 byte and 15 MB")
        if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED) is None:
            raise ValueError("only pictures can be attached")
        sha = hashlib.sha256(data).hexdigest()
        path = self.folder / "uploads" / f"{sha[:24]}{Path(name).suffix.lower()[:6] or '.png'}"
        if not path.exists():
            path.write_bytes(data)
        aid = new_id("att")
        with self.tx() as db:
            db.execute("INSERT INTO attachments VALUES(?,?,?,?,?,?,?,?)", (aid, None, str(path), sha, mime, name[:120], caption[:500], time.time()))
        return aid

    # ---- runs and steps ----
    def start_run(self, kind: str, challenge: str | None, specimen: str | None, brief: str, conversation: str | None = None) -> str:
        rid = new_id("run")
        with self.tx() as db:
            db.execute("INSERT INTO runs(id,conversation,kind,challenge,specimen,brief,status,started) VALUES(?,?,?,?,?,?,?,?)",
                       (rid, conversation, kind, challenge, specimen, brief, "open", time.time()))
        return rid

    def update_run(self, run: str, **fields) -> None:
        allowed = {"spec", "recipe", "status", "outcome", "score", "value", "time_used", "ended", "failure", "specimen"}
        if not set(fields) <= allowed:
            raise ValueError(f"cannot set {set(fields) - allowed}")
        vals = [_json(v) if isinstance(v, (dict, list)) else v for v in fields.values()]
        with self.tx() as db:
            db.execute(f"UPDATE runs SET {', '.join(f'{k}=?' for k in fields)} WHERE id=?", (*vals, run))

    def add_step(self, run: str, actor: str, kind: str, name: str, inp=None, out=None, status: str = "ok", reason: str = "",
                 t_sim: float | None = None, ms: float | None = None, image: str | None = None, parent: str | None = None) -> str:
        sid = new_id("stp")
        with self.tx() as db:
            seq = db.execute("SELECT COALESCE(MAX(seq),0)+1 FROM steps WHERE run=?", (run,)).fetchone()[0]
            db.execute("INSERT INTO steps VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (sid, run, seq, parent, actor, kind, name, _json(inp), _json(out), status, reason[:2000],
                        t_sim, time.time(), ms, image, time.time()))
        if self.on_change:
            self.on_change()
        return sid

    def save_image(self, run: str, img: np.ndarray, pixel: float | None, settings: dict | None, role: str) -> str:
        """Raw 16-bit PNG for measuring later, never altered."""
        ok, png = cv2.imencode(".png", img)
        if not ok:
            raise ValueError("could not encode the picture")
        data = png.tobytes()
        sha = hashlib.sha256(data).hexdigest()
        path = self.folder / "images" / f"{sha[:24]}.png"
        if not path.exists():
            path.write_bytes(data)
        iid = new_id("img")
        with self.tx() as db:
            db.execute("INSERT INTO images VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (iid, run, str(path), sha, img.shape[1], img.shape[0], pixel, _json(settings), role, time.time()))
        return iid

    def steps(self, run: str, only_problems: bool = False, after: int = 0) -> list[dict]:
        q = "SELECT * FROM steps WHERE run=? AND seq>?" + (" AND status!='ok'" if only_problems else "") + " ORDER BY seq"
        out = self.rows(q, run, after)
        for s in out:
            for k in ("input", "output"):
                s[k] = loads(s[k])
        return out
