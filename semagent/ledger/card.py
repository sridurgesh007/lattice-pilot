"""Workflow card: the agent's whole knowledge of one task, in one compact document it can read and edit.

    brief, spec            what is asked (official text, and the target, relation, rule, units, tolerance, budget)
    target                 how to recognise it: reference ids, observations, distractors
    imaging                detector, hv, spot, min_mag, frames, notes
    program                executable stages: each {id, goal, checks, try: [{op, with}], recover: {cause: [{op, with}]},
                           optional}
    ruled_out              answers the server rejected, as [lo, hi]
    open_questions, notes  what is still unknown, and what was learned
    status                 draft, tested, validated, scored
"""
from __future__ import annotations

import copy

# operations the executor can run (playbook engine actions); "agent" ones ask Claude
OPS = {
    "prepare": "voltage, then gun, beam shift, unrotate, level, focus",
    "reference_search": "find the taught reference at survey magnification and centre it",
    "general_search": "blind spiral search for the structure",
    "survey_box": "the agent's eyes box the target on a survey picture (with: zoom_out for a wider view), then go there",
    "confirm_target": "after zooming: the detail/negative references decide, else the eyes judge (measure / deeper / wrong)",
    "zoom_parts": "zoom so whole interleaved parts and their anchors are in view",
    "zoom_roi": "zoom inside the chosen region until features are big enough",
    "improve_picture": "imaging protocol: measure structure strength, climb a ladder (frames, spot, detector, dwell) until it passes (with: snr, period_m, ladder)",
    "steer": "the agent steers: Claude sees each view and picks box & go / zoom / overview / measure / give up (with: max_steps)",
    "zoom_to": "one jump: centre the chosen region and zoom to a pixel size (with: pixel_m), one quick focus",
    "zoom_band": "at the window view find the bands, centre on band N (with: band, fill) and zoom into it",
    "measure_here": "take the measuring picture(s) and measure the spec's quantity",
    "gap_close_view": "centre on the narrowest gap next to the chosen group, zoom, read along the fast axis",
    "check_zooms": "measure again at another magnification; confident only if they agree",
    "submit": "send the answer (scored runs only, never inside a ruled-out range)",
    "tilt_height": "widths at several tilts (with: tilts_deg, region {band}) -> true height h from W = w cos t + h sin t",
    "tilt_ratio": "two heights from one tilt series (with: a {band}, b {band}, tilts_deg) -> ratio a/b",
    "check_fit": "confident if the tilt fit uses 3+ tilts and its worst residual is under 0.3 x tolerance",
    "improve_visibility": "frames, contrast, detector for the voltage, zoom to 8-15 px per period, until visible "
                          "(with: snr, period_m)",
}
CHECKS = ("gun>=", "found", "has_result", "feature_px>=", "count>=", "confident", "not_ruled_out", "submitted",
          "picture_ok", "visible>=", "in_range")
CAUSES = ("not_found", "ambiguous", "too_few", "too_small", "blurred", "dark", "charging", "drift", "server_error",
          "budget", "wrong_identity")
QUANTITIES = ("width", "diameter", "pitch", "gap", "duty", "height", "ratio", "period")
STATUSES = ("draft", "tested", "validated", "scored")


def new_card(challenge: str, brief: str, spec: dict, program: dict | None = None, family: str | None = None) -> dict:
    return {"challenge": challenge, "family": family, "brief": brief, "spec": spec,
            "target": {"references": [], "observations": [], "distractors": []},
            "imaging": {}, "program": program or {"stages": []}, "ruled_out": [], "open_questions": [], "notes": [],
            "status": "draft"}


def validate_card(card: dict) -> list[str]:
    """Problems with a card (empty when it is usable). Unknown operations, checks or causes are refused, so the
    agent can only compose what the executor can run."""
    errs = []
    for k in ("challenge", "spec", "program"):
        if k not in card:
            errs.append(f"missing {k}")
    spec = card.get("spec") or {}
    if spec.get("quantity") not in QUANTITIES:
        errs.append(f"spec.quantity must be one of {QUANTITIES}")
    if not spec.get("feature"):
        errs.append("spec.feature is needed")
    if card.get("status", "draft") not in STATUSES:
        errs.append(f"status must be one of {STATUSES}")
    stages = (card.get("program") or {}).get("stages") or []
    seen = set()
    for st in stages:
        sid = st.get("id")
        if not sid or sid in seen:
            errs.append(f"stage id missing or repeated: {sid}")
        seen.add(sid)
        for t in st.get("try", []):
            if t.get("op", t.get("do")) not in OPS:
                errs.append(f"stage {sid}: unknown operation {t.get('op', t.get('do'))}")
        for c in st.get("checks", []):
            if not any(c == p or (p.endswith(">=") and c.startswith(p)) for p in CHECKS):
                errs.append(f"stage {sid}: unknown check {c}")
        for cause, ways in (st.get("recover") or {}).items():
            if cause not in CAUSES:
                errs.append(f"stage {sid}: unknown cause {cause}")
            for t in ways:
                if t.get("op", t.get("do")) not in OPS:
                    errs.append(f"stage {sid}: unknown recovery operation {t.get('op', t.get('do'))}")
    if not stages:
        errs.append("program has no stages")
    return errs


def to_playbook(card: dict) -> dict:
    """The card's program in the engine's format (op -> do)."""
    pb = copy.deepcopy(card["program"])
    for st in pb["stages"]:
        st["try"] = [{"do": t.get("op", t.get("do")), **({"with": t["with"]} if t.get("with") else {})} for t in st.get("try", [])]
        st["recover"] = {c: [{"do": t.get("op", t.get("do")), **({"with": t["with"]} if t.get("with") else {})} for t in ways]
                         for c, ways in (st.get("recover") or {}).items()}
    return pb


def from_playbook(pb: dict) -> dict:
    prog = copy.deepcopy(pb)
    for st in prog["stages"]:
        st["try"] = [{"op": t["do"], **({"with": t["with"]} if t.get("with") else {})} for t in st.get("try", [])]
    return prog
