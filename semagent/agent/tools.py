"""Claude's tools. Answers are short JSON. Only `look` returns a picture, and only on request."""
from __future__ import annotations

import json
import math

from .workbench import Workbench


def tool(name: str, description: str, **props) -> dict:
    return {"name": name, "description": description, "strict": True,
            "input_schema": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}}


S, N, I, B = {"type": "string"}, {"type": "number"}, {"type": "integer"}, {"type": "boolean"}
NULL_S, NULL_N = {"type": ["string", "null"]}, {"type": ["number", "null"]}

TOOLS = [
    tool("list_challenges", "The track: challenges with status and answer type."),
    tool("read_challenge", "Brief, budget, answer format, tolerance, scoring and locked actions of one challenge. Costs no time.",
         challenge_id=S),
    tool("open_sandbox", "Practice session with no score. Use it to test before any scored run.",
         specimen={"type": "string", "enum": ["mems", "cpu", "insect", "dielectric", "tpp", "pic", "optics", "resist"]},
         seed=I, brief=S),
    tool("open_challenge", "Start the scored run. Its clock runs from now, including thinking time, so plan first.", challenge_id=S),
    tool("set_spec", "Record what to measure. Leave every field null to use the rules-based reading of the request.",
         quantity={"type": ["string", "null"], "enum": ["width", "diameter", "pitch", "gap", None]}, feature=NULL_S,
         phase={"type": ["string", "null"], "enum": ["bright", "dark", None]}, reason=S),
    tool("recall", "The recipe to start from and why, approved lessons, and similar past runs."),
    tool("measure", "Run the whole pipeline: set up, find, focus, zoom, measure, check at a second magnification. "
         "Submits only when submit is true, the run is scored and the two magnifications agree. "
         "changes overrides recipe parts as a JSON object, for example {\"setup\": {\"detector\": \"bse\"}}, or null. "
         "roi_annotation: an annotation ID to go to that region first and measure only inside it, or null to search.",
         changes_json=NULL_S, submit=B, reason=S, roi_annotation=NULL_S),
    tool("annotate", "Draw on a picture (latest if image_id is null), in original pixels. kind box: [x, y, w, h]; "
         "polygon: [[x, y], ...]; points: [[x, y, 1 include | 0 exclude], ...]. Yours stay drafts until a person accepts them.",
         image_id=NULL_S, kind={"type": "string", "enum": ["box", "polygon", "points"]}, geometry_json=S, label=S, note=S),
    tool("segment", "A mask from prompts on one picture: the IDs of boxes, polygons or points you or the person drew. "
         "Uses SAM 2.1 when installed, else a classical bright/dark split; the answer says which and its score. "
         "Masks find regions; measurements always come from edge fitting on the raw picture.",
         image_id=NULL_S, prompt_ids={"type": "array", "items": S}, label=S),
    tool("annotations", "Annotations on a picture (latest if image_id is null): kind, label, author, status, box, area.",
         image_id=NULL_S, include_rejected=B),
    tool("revise_annotation", "Draw a corrected version of an annotation (a new draft that names the old one as parent).",
         annotation_id=S, geometry_json=S, note=S),
    tool("go_to_roi", "Move the microscope to a region: centre it, zoom so it fills `fill` (0.2-0.9) of the view, focus, take a "
         "picture, and check the arrival by matching. Arrival is confirmed, ambiguous (a repeating pattern) or not confirmed. "
         "Costs instrument time.", annotation_id=S, fill=N, reason=S),
    tool("sam_status", "SAM installed or not, the mask decoder version in use, past versions with their held-out test, and "
         "whether there are enough accepted outlines to train."),
    tool("request_finetune", "Train a new SAM mask decoder in the background from outlines people accepted, and test it on a "
         "run it never saw. A person decides whether to switch to it.", reason=S),
    tool("steps", "Recorded steps of the current run, newest last.", only_problems=B, last=I),
    tool("candidates", "Regions that stand out in a picture (latest if image_id is null), largest first.", image_id=NULL_S),
    tool("look", "See a picture (latest if image_id is null) as an 8-bit view, optionally cropped to box [x, y, w, h] in original pixels. "
         "show_annotations draws outlines: green accepted, amber drafts. Costs context: crop when you can.", image_id=NULL_S,
         box={"type": ["array", "null"], "items": {"type": "integer"}}, size=I, show_annotations=B),
    tool("finish", "Close the run record: outcome and failure kind. Writes the episode used by future runs.",
         outcome={"type": "string", "enum": ["success", "failure"]}, value=NULL_N,
         failure={"type": ["string", "null"], "enum": ["not_found", "out_of_focus", "charging", "wrong_feature", "out_of_tolerance",
                                                       "budget", "server", "touch_alarm", "other", None]}),
    tool("propose_lesson", "Suggest a rule for future runs, citing the step IDs that show it. A person must approve it.",
         text=S, evidence={"type": "array", "items": S}),
]


class Toolbox:
    def __init__(self, bench: Workbench):
        self.b = bench

    def call(self, name: str, args: dict) -> tuple[dict, str | None]:
        """Returns (answer, optional base64 PNG). Errors come back as text the agent can act on."""
        spec = next((t for t in TOOLS if t["name"] == name), None)
        if spec is None:
            return {"error": f"no tool called {name}"}, None
        if not isinstance(args, dict) or set(args) != set(spec["input_schema"]["properties"]):
            return {"error": f"expected exactly: {sorted(spec['input_schema']['properties'])}"}, None
        try:
            return self._run(name, args)
        except Exception as e:
            return {"error": f"{type(e).__name__}: {getattr(e, 'detail', '') or e}"}, None

    def _run(self, name, a):
        b = self.b
        if name == "list_challenges":
            return {"challenges": b.challenges()}, None
        if name == "read_challenge":
            return b.read_challenge(a["challenge_id"]), None
        if name == "open_sandbox":
            return b.open_sandbox(a["specimen"], a["seed"], a["brief"]), None
        if name == "open_challenge":
            return b.open_challenge(a["challenge_id"]), None
        if name == "set_spec":
            given = {k: a[k] for k in ("quantity", "feature", "phase") if a[k] is not None}
            return b.set_spec(given or None, a["reason"]), None
        if name == "recall":
            return b.recall(), None
        if name == "measure":
            changes = json.loads(a["changes_json"]) if a["changes_json"] else None
            return b.measure(changes, a["submit"], a["reason"], roi=a["roi_annotation"], actor="agent"), None
        if name == "annotate":
            return b.annotate(a["image_id"], a["kind"], json.loads(a["geometry_json"]), a["label"], a["note"], "agent"), None
        if name == "segment":
            return b.segment(a["image_id"], a["prompt_ids"], a["label"], "agent"), None
        if name == "annotations":
            return {"annotations": b.annotations(a["image_id"], a["include_rejected"])}, None
        if name == "revise_annotation":
            return b.revise(a["annotation_id"], json.loads(a["geometry_json"]), a["note"], "agent"), None
        if name == "go_to_roi":
            return b.go_to_roi(a["annotation_id"], a["fill"], a["reason"], "agent"), None
        if name == "sam_status":
            return b.models.status(), None
        if name == "request_finetune":
            return b.models.train(a["reason"]), None
        if name == "steps":
            return {"steps": b.steps(a["only_problems"], max(1, min(a["last"], 60)))}, None
        if name == "candidates":
            return {"regions": b.candidates(a["image_id"])}, None
        if name == "look":
            info, png = b.look(a["image_id"], a["box"], max(64, min(a["size"], 768)), a["show_annotations"])
            return info, png
        if name == "finish":
            v = a["value"]
            return b.finish(a["outcome"], v if v is None or math.isfinite(v) else None, a["failure"]), None
        if name == "propose_lesson":
            r = b.store.one("SELECT spec FROM runs WHERE id=?", b._need_run())
            spec = json.loads(r["spec"] or "{}")
            return {"lesson": b.memory.propose_lesson(f"{spec.get('quantity')}:{spec.get('feature')}", a["text"], a["evidence"]),
                    "status": "waiting for a person to approve"}, None
        return {"error": "not wired"}, None
