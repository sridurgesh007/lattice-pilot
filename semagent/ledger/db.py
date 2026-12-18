"""Ledger tables in the same SQLite file: workflow card versions, trials and their stages."""
from __future__ import annotations

import json
import time

from ..store.ids import new_id
from .card import validate_card

SCHEMA = """
CREATE TABLE IF NOT EXISTS workflows(
  id TEXT PRIMARY KEY, challenge TEXT NOT NULL, version INTEGER NOT NULL, parent TEXT, card TEXT NOT NULL,
  status TEXT NOT NULL, author TEXT, note TEXT, created REAL, UNIQUE(challenge, version));
CREATE TABLE IF NOT EXISTS trials(
  id TEXT PRIMARY KEY, workflow TEXT, challenge TEXT, mode TEXT NOT NULL CHECK(mode IN ('replay','sandbox','scored')),
  run TEXT, seed INTEGER, value REAL, confident INTEGER, verdict TEXT, correct INTEGER, cause TEXT, failed_stage TEXT,
  our_side_s REAL, instrument_s REAL, writes INTEGER, requests INTEGER, note TEXT, created REAL);
CREATE TABLE IF NOT EXISTS atlas(
  specimen TEXT NOT NULL, version INTEGER NOT NULL, entry TEXT NOT NULL, author TEXT, note TEXT, created REAL,
  PRIMARY KEY(specimen, version));
CREATE TABLE IF NOT EXISTS trial_stages(
  trial TEXT NOT NULL, seq INTEGER NOT NULL, stage TEXT, op TEXT, with_ TEXT, status TEXT, cause TEXT, checks TEXT,
  writes INTEGER, seconds REAL, PRIMARY KEY(trial, seq));
"""


class Ledger:
    def __init__(self, store):
        self.store = store
        for stmt in [s for s in SCHEMA.split(";") if s.strip()]:
            with store.tx() as db:
                db.execute(stmt)

    # ---- cards ----
    def card(self, challenge: str, version: int | None = None) -> dict | None:
        row = (self.store.one("SELECT * FROM workflows WHERE challenge=? AND version=?", challenge, version) if version
               else self.store.one("SELECT * FROM workflows WHERE challenge=? ORDER BY version DESC LIMIT 1", challenge))
        if not row:
            return None
        card = json.loads(row["card"])
        card["_id"], card["_version"], card["_status"] = row["id"], row["version"], row["status"]
        return card

    def save(self, card: dict, author: str = "agent", note: str = "") -> dict:
        """A new version of the card. Refused if it does not validate."""
        card = {k: v for k, v in card.items() if not k.startswith("_")}
        errs = validate_card(card)
        if errs:
            raise ValueError("card not saved: " + "; ".join(errs))
        prev = self.store.one("SELECT id, version FROM workflows WHERE challenge=? ORDER BY version DESC LIMIT 1",
                              card["challenge"])
        version = (prev["version"] + 1) if prev else 1
        wid = new_id("wfl")
        with self.store.tx() as db:
            db.execute("INSERT INTO workflows(id, challenge, version, parent, card, status, author, note, created) "
                       "VALUES(?,?,?,?,?,?,?,?,?)", (wid, card["challenge"], version, prev["id"] if prev else None,
                                                    json.dumps(card), card.get("status", "draft"), author, note[:300], time.time()))
        return {"id": wid, "challenge": card["challenge"], "version": version}

    def versions(self, challenge: str) -> list[dict]:
        return self.store.rows("SELECT id, version, status, author, note, created FROM workflows WHERE challenge=? "
                               "ORDER BY version", challenge)

    def challenges(self) -> list[dict]:
        return self.store.rows("SELECT challenge, MAX(version) version FROM workflows GROUP BY challenge ORDER BY challenge")

    # ---- specimen atlas: what each sample contains, shared by all its tasks ----
    def atlas(self, specimen: str) -> dict | None:
        row = self.store.one("SELECT * FROM atlas WHERE specimen=? ORDER BY version DESC LIMIT 1", specimen)
        return {**json.loads(row["entry"]), "_version": row["version"]} if row else None

    def save_atlas(self, specimen: str, entry: dict, author: str = "agent", note: str = "") -> dict:
        entry = {k: v for k, v in entry.items() if not k.startswith("_")}
        prev = self.store.one("SELECT version FROM atlas WHERE specimen=? ORDER BY version DESC LIMIT 1", specimen)
        v = (prev["version"] + 1) if prev else 1
        with self.store.tx() as db:
            db.execute("INSERT INTO atlas VALUES(?,?,?,?,?,?)", (specimen, v, json.dumps(entry), author, note[:300], time.time()))
        return {"specimen": specimen, "version": v}

    # ---- trials ----
    def add_trial(self, challenge: str, workflow: str | None, mode: str, run: str | None, seed: int | None,
                  value, confident: bool, verdict: dict | None, attempts: list[dict], timing: dict | None,
                  note: str = "") -> str:
        tid = new_id("trl")
        failed = next((a for a in attempts if a.get("status") == "failed"), None)
        correct = None if not verdict else (1 if verdict.get("correct") else 0)
        t = timing or {}
        with self.store.tx() as db:
            db.execute("INSERT INTO trials(id, workflow, challenge, mode, run, seed, value, confident, verdict, correct, cause, "
                       "failed_stage, our_side_s, instrument_s, writes, requests, note, created) "
                       "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (tid, workflow, challenge, mode, run, seed, value, int(bool(confident)),
                        json.dumps(verdict) if verdict else None, correct,
                        (failed or {}).get("cause"), (failed or {}).get("stage"), t.get("our_side_s"), t.get("instrument_s"),
                        t.get("writes"), t.get("requests"), note[:300], time.time()))
            for i, a in enumerate(attempts):
                db.execute("INSERT INTO trial_stages VALUES(?,?,?,?,?,?,?,?,?,?)",
                           (tid, i, a.get("stage"), a.get("do"), json.dumps(a.get("with") or {}), a.get("status"),
                            a.get("cause"), json.dumps(a.get("checks") or []), a.get("writes"), a.get("seconds")))
        return tid

    def trials(self, challenge: str, limit: int = 20) -> list[dict]:
        return self.store.rows("SELECT t.*, w.version FROM trials t LEFT JOIN workflows w ON w.id=t.workflow "
                               "WHERE t.challenge=? ORDER BY t.created DESC LIMIT ?", challenge, limit)

    def trial(self, tid: str) -> dict | None:
        t = self.store.one("SELECT * FROM trials WHERE id=?", tid)
        if t:
            t["stages"] = self.store.rows("SELECT * FROM trial_stages WHERE trial=? ORDER BY seq", tid)
        return t

    def summary(self, challenge: str) -> dict:
        """The card plus a short trial record: what the agent reads first."""
        card = self.card(challenge)
        ts = self.trials(challenge, 8)
        atlas = self.atlas(card.get("specimen")) if card and card.get("specimen") else None
        return {"card": card, "atlas": atlas, "trials": [{"id": t["id"], "version": t["version"], "mode": t["mode"], "seed": t["seed"],
                                          "value": t["value"], "confident": bool(t["confident"]), "correct": t["correct"],
                                          "failed_stage": t["failed_stage"], "cause": t["cause"],
                                          "our_side_s": t["our_side_s"]} for t in ts]}
