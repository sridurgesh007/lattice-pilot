"""Starting programs by measurement kind. The agent edits them; these only give every card a runnable beginning."""
from __future__ import annotations

PREP = {"id": "prepare", "goal": "the column is usable", "checks": ["gun>=0.9"],
        "try": [{"op": "prepare"}, {"op": "prepare", "with": {"realign": True}}]}
FIND = {"id": "find", "goal": "the target from the atlas is in view and chosen", "checks": ["found"],
        "try": [{"op": "reference_search"}, {"op": "survey_box"}],
        "recover": {"not_found": [{"op": "survey_box"}]}}
VERIFY = {"id": "verify", "goal": "a confident value", "checks": ["confident", "not_ruled_out"],
          "try": [{"op": "check_zooms"}]}
SUBMIT = {"id": "submit", "goal": "answer sent", "checks": ["submitted"], "try": [{"op": "submit"}]}
MEASURE = {"id": "measure", "goal": "a first value", "checks": ["has_result"],
           "try": [{"op": "measure_here"}, {"op": "measure_here", "with": {"adaptive": True, "zoom": 0.8}}],
           "recover": {"too_few": [{"op": "measure_here", "with": {"zoom": 0.7}}],
                       "too_small": [{"op": "measure_here", "with": {"zoom": 1.6}}]}}


def program_for(spec: dict) -> dict:
    q, m = spec.get("quantity"), spec.get("method")
    if m == "tilt":
        op = "tilt_ratio" if q == "ratio" else "tilt_height"
        return {"stages": [PREP, FIND,
                           {"id": "frame", "goal": "the structure big enough", "checks": [], "try": [{"op": "zoom_roi"}]},
                           {"id": "measure", "goal": "widths at several tilts", "checks": ["has_result"],
                            "try": [{"op": op, "with": {"tilts_deg": [0, 20, 35]}}],
                            "recover": {"ambiguous": [{"op": op, "with": {"tilts_deg": [0, 30, 45]}}]}},
                           {"id": "verify", "goal": "a consistent tilt fit", "checks": ["confident"], "try": [{"op": "check_fit"}]},
                           SUBMIT]}
    stages = [PREP, FIND]
    if spec.get("group"):
        stages.append({"id": "frame", "goal": "whole parts and their anchors in view", "checks": [], "try": [{"op": "zoom_parts"}]})
    else:
        stages.append({"id": "frame", "goal": "features big enough", "checks": [], "try": [{"op": "zoom_roi"}]})
    if q in ("pitch", "duty"):
        stages.append({"id": "see", "goal": "the repeating structure clearly visible", "checks": ["visible>=8"],
                       "try": [{"op": "improve_visibility", "with": {"snr": 8}}], "optional": True})
    stages.append(MEASURE)
    if q == "gap" and spec.get("group"):
        stages.append({"id": "refine", "goal": "gaps big enough to measure well", "checks": ["has_result", "feature_px>=30"],
                       "try": [{"op": "gap_close_view"}], "optional": True})
    return {"stages": stages + [VERIFY, SUBMIT]}
