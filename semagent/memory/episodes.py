"""Episodes: a short, evidence-linked account of each run. Lessons: rules a person has approved.

Retrieval favours runs of the same task and specimen, and the same kind of failure when we are stuck.
Each summary is capped in length and each claim points to the steps that support it, so recalled
memory can be checked rather than trusted.
"""
from __future__ import annotations

import json
import math
import re
import time

from ..store.db import Store, _json
from ..store.ids import new_id

FAILURES = ("not_found", "out_of_focus", "charging", "wrong_feature", "out_of_tolerance", "budget", "server", "touch_alarm", "other")
SUMMARY_MAX = 420


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in {"the", "and", "with", "this", "that", "for", "from"}}


def classify_failure(steps: list[dict], outcome: str) -> str | None:
    if outcome == "success":
        return None
    text = " ".join(f"{s['name']} {s.get('reason') or ''} {json.dumps(s.get('output') or '')}" for s in steps if s["status"] != "ok").lower()
    for cue, kind in (("touch", "touch_alarm"), ("budget", "budget"), ("tolerance", "out_of_tolerance"), ("not found", "not_found"),
                      ("no candidate", "not_found"), ("focus", "out_of_focus"), ("charging", "charging"), ("wrong feature", "wrong_feature"),
                      ("503", "server"), ("429", "server"), ("busy", "server")):
        if cue in text:
            return kind
    return "other"


class Memory:
    def __init__(self, store: Store):
        self.store = store

    # ---- episodes ----
    def write_episode(self, run: str) -> str:
        r = self.store.one("SELECT * FROM runs WHERE id=?", run)
        steps = self.store.steps(run)
        outcome = "success" if r["outcome"] == "success" else "failure"
        failure = r["failure"] or classify_failure(steps, outcome)
        spec = json.loads(r["spec"]) if r["spec"] else {}
        key = f"{spec.get('quantity', '?')}:{spec.get('feature', '?')}"
        problems = [s for s in steps if s["status"] != "ok"]
        decisions = [s for s in steps if s["actor"] == "agent" and s["reason"]]
        parts = [f"{outcome.upper()}" + (f" ({failure})" if failure else ""), f"task {key} on {r['specimen'] or '?'}"]
        if r["value"] is not None:
            parts.append(f"answer {r['value']:.4g}")
        if r["time_used"] is not None:
            parts.append(f"{r['time_used']:.0f} s")
        if problems:
            parts.append("problems: " + "; ".join(f"{p['name']} ({(p['reason'] or '')[:60]})" for p in problems[:3]))
        if decisions:
            parts.append("decided: " + "; ".join(d["reason"][:70] for d in decisions[-2:]))
        summary = ". ".join(parts)[:SUMMARY_MAX]
        evidence = [s["id"] for s in (problems[:3] + decisions[-2:])]
        eid = new_id("epi")
        with self.store.tx() as db:
            db.execute("INSERT OR REPLACE INTO episodes VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                       (eid, run, key, r["specimen"], outcome, failure, summary,
                        " ".join(sorted(words(f"{r['brief']} {key} {failure or ''}"))), _json(evidence), 0, time.time()))
        return eid

    def recall(self, key: str, specimen: str | None, brief: str, failure: str | None = None, k: int = 3) -> list[dict]:
        want, now, scored = words(f"{brief} {key} {failure or ''}"), time.time(), []
        quantity = key.split(":")[0]
        for e in self.store.rows("SELECT * FROM episodes"):
            s = 3.0 * (e["key"] == key) + 1.0 * (e["key"].split(":")[0] == quantity) + 2.0 * (e["specimen"] == specimen)
            if failure:
                s += 1.5 * (e["failure"] == failure)
            have = set(e["words"].split())
            s += 2.0 * len(want & have) / max(1, len(want | have))
            s += 0.5 * (e["outcome"] == "success")
            s *= 0.5 ** ((now - e["created"]) / 86400 / 7)          # fades over weeks
            scored.append((s, e))
        top = [e for s, e in sorted(scored, key=lambda t: -t[0]) if s > 1.0][:k]
        if top:
            with self.store.tx() as db:
                db.executemany("UPDATE episodes SET uses=uses+1 WHERE id=?", [(e["id"],) for e in top])
        return [{"id": e["id"], "run": e["run"], "summary": e["summary"], "evidence": json.loads(e["evidence"])} for e in top]

    # ---- lessons ----
    def propose_lesson(self, key: str, text: str, evidence: list[str]) -> str:
        if not evidence:
            raise ValueError("a lesson needs evidence: the steps that show it")
        found = {r["id"] for r in self.store.rows(f"SELECT id FROM steps WHERE id IN ({','.join('?' * len(evidence))})", *evidence)}
        if found != set(evidence):
            raise ValueError("a lesson can only cite steps that exist")
        lid = new_id("les")
        with self.store.tx() as db:
            db.execute("INSERT INTO lessons VALUES(?,?,?,?,?,?,?,?)", (lid, key, text[:400], _json(evidence), "proposed", 0, 0, time.time()))
        return lid

    def decide_lesson(self, lesson: str, approve: bool) -> None:
        """A person's decision, from the console. Never called by the agent."""
        with self.store.tx() as db:
            db.execute("UPDATE lessons SET status=? WHERE id=? AND status='proposed'", ("approved" if approve else "rejected", lesson))

    def lesson_result(self, lesson: str, helped: bool) -> None:
        """Every run that was shown a lesson tests it. A proposed lesson that keeps working becomes verified; one that
        keeps failing is dropped; a verified one that starts failing is switched off."""
        col = "helped" if helped else "failed"
        with self.store.tx() as db:
            db.execute(f"UPDATE lessons SET {col}={col}+1 WHERE id=?", (lesson,))
            db.execute("UPDATE lessons SET status='approved' WHERE id=? AND status='proposed' AND helped>=2 AND helped>failed", (lesson,))
            db.execute("UPDATE lessons SET status='rejected' WHERE id=? AND status='proposed' AND failed>=3 AND failed>2*helped", (lesson,))
            db.execute("UPDATE lessons SET status='switched_off' WHERE id=? AND status='approved' AND failed>=2 AND failed>helped", (lesson,))

    def lessons_for(self, key: str, specimen: str | None, k: int = 6) -> list[dict]:
        """Lessons for this task or specimen: approved ones first, then proposed ones marked unverified (a proposal
        nobody has reviewed is still evidence from a real run; it must reach the next run)."""
        feature = key.split(":", 1)[-1]
        rows = self.store.rows(
            "SELECT id, key, text, status, helped, failed FROM lessons WHERE status IN ('approved','proposed') AND "
            "(key=? OR key='*' OR key LIKE ? OR text LIKE ?) ORDER BY (status='approved') DESC, helped - failed DESC, "
            "created DESC LIMIT ?", key, f"%{feature}%", f"%{specimen or '@@'}%", k)
        return [{"id": r["id"], "text": r["text"], "verified": r["status"] == "approved",
                 "helped": r["helped"], "failed": r["failed"]} for r in rows]

    def past_runs(self, challenge: str | None, specimen: str | None, key: str | None, k: int = 4) -> list[dict]:
        """Earlier runs of the same challenge, or the same task on the same specimen: failures first, newest first."""
        rows = self.store.rows(
            "SELECT e.summary, e.outcome, e.failure, r.kind, r.challenge, r.id run FROM episodes e JOIN runs r ON r.id=e.run "
            "WHERE (r.challenge IS NOT NULL AND r.challenge=?) OR (e.specimen=? AND e.key=?) "
            "ORDER BY (r.challenge=?) DESC, (e.outcome='failure') DESC, e.created DESC LIMIT ?",
            challenge or "@@", specimen or "@@", key or "@@", challenge or "@@", k)
        return [{"run": r["run"], "kind": r["kind"], "outcome": r["outcome"], "failure": r["failure"],
                 "summary": r["summary"]} for r in rows]

    def lessons(self, key: str) -> list[dict]:
        return self.store.rows("SELECT id, text, helped, failed FROM lessons WHERE status='approved' AND (key=? OR key='*') "
                               "ORDER BY helped - failed DESC LIMIT 5", key)
