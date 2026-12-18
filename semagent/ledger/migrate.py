"""Build the first workflow cards from what is already stored: saved plans, imaging memory, ruled-out answers,
taught references, lessons and observations. Old stores stay as read-only history."""
from __future__ import annotations

import json
from pathlib import Path

from ..pipeline.spec import read_brief
from ..playbook.engine import playbook_for
from .card import new_card, from_playbook

FAMILY = {"soimems": "mems-comb", "mems": "mems-comb", "photonic": "photonic", "asic": "asic", "metalens": "metalens"}


def _json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def build_cards(store, ledger, challenges: list[dict], overwrite: bool = False) -> list[dict]:
    """challenges: [{id, brief, specimen, tolerance?, budget?}] (from the server's challenge list)."""
    folder = Path(store.folder)
    plans, imaging, rejected = _json(folder / "plans.json"), _json(folder / "imaging.json"), _json(folder / "rejected.json")
    made = []
    for ch in challenges:
        cid = ch["id"]
        if ledger.card(cid) and not overwrite:
            continue
        plan = plans.get(cid) or {}
        try:
            spec = dict(plan.get("spec") or read_brief(ch["brief"]).to_dict())
        except ValueError:
            spec = {"quantity": "width", "feature": "feature"}
        for k in ("tolerance", "budget"):
            if ch.get(k) is not None:
                spec[k] = ch[k]
        spec.setdefault("quantity", "width")
        spec.setdefault("feature", "feature")

        class _S:                                   # what playbook_for reads
            quantity, group = spec.get("quantity"), spec.get("group")
        program = from_playbook(playbook_for(_S, {}))
        card = new_card(cid, ch["brief"], spec, program, FAMILY.get(ch.get("specimen") or "", ch.get("specimen")))
        card["specimen"] = ch.get("specimen")
        card["recipe"] = plan.get("changes") or {}
        card["imaging"] = imaging.get(ch.get("specimen") or "", {})
        card["ruled_out"] = rejected.get(cid, [])
        feature = spec.get("feature") or ""
        refs = store.rows("SELECT id, label, place FROM refs WHERE specimen=? AND status NOT IN ('retired','rejected')", ch.get("specimen") or "")
        card["target"]["references"] = [r["id"] for r in refs if feature.split()[-1] in (r["label"] or "")][:6] or \
            [r["id"] for r in refs][:4]
        card["target"]["observations"] = [o["text"] for o in plan.get("observations", [])][-6:]
        less = store.rows("SELECT text, status FROM lessons WHERE status IN ('approved','proposed') AND "
                          "(text LIKE ? OR text LIKE ?) ORDER BY created DESC LIMIT 8",
                          f"%{ch.get('specimen') or '@@'}%", f"%{feature.split()[-1] if feature else '@@'}%")
        card["notes"] = [("(verified) " if l["status"] == "approved" else "") + l["text"] for l in less]
        if plan.get("tests"):
            card["notes"].append("earlier compiled tests: " + "; ".join(
                f"{'ok' if t.get('confident') else 'no'} {t.get('value')}" for t in plan["tests"][-4:]))
        solved = store.one("SELECT value, score FROM runs WHERE challenge=? AND kind='scored' AND outcome='success'", cid)
        if solved:
            card["status"] = "scored"
            card["notes"].append(f"solved in a scored run: {solved['value']} (score {solved['score']})")
        elif plan.get("tests") and any(t.get("confident") for t in plan["tests"]):
            card["status"] = "tested"
        made.append(ledger.save(card, "migration", "built from plans, imaging memory, references and lessons"))
    return made
