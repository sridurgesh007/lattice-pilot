"""Claude's tools. Answers are short JSON. Only `look` returns a picture, and only on request."""
from __future__ import annotations

import json
import math

from .workbench import Workbench


# The API limits strict tools (at most 20, and a size limit on their combined schemas). Only tools that act on the
# instrument or decide something are strict; the Toolbox checks every call's arguments exactly anyway.
STRICT = {"open_sandbox", "request_scored_run", "measure", "set_controls", "correct", "decide_annotation",
          "switch_sam_version", "finish"}


def tool(name: str, description: str, **props) -> dict:
    return {"name": name, "description": description, "strict": name in STRICT,
            "input_schema": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}}


S, N, I, B = {"type": "string"}, {"type": "number"}, {"type": "integer"}, {"type": "boolean"}
NULL_S, NULL_N = {"type": ["string", "null"]}, {"type": ["number", "null"]}

TOOLS = [
    tool("list_challenges", "The track: challenges with status and answer type."),
    tool("read_challenge", "Brief, budget, answer format, tolerance, scoring and locked actions of one challenge. Costs no time.",
         challenge_id=S),
    tool("open_sandbox", "Practice session with no score. Use it to test before any scored run. The scored challenges use soimems, asic, metalens and photonic: practise on the same specimen as the challenge, with practice_for set to the challenge ID so its tolerance applies.",
         specimen={"type": "string", "enum": ["soimems", "asic", "metalens", "photonic", "mems", "cpu", "insect", "dielectric", "tpp", "pic", "optics", "resist"]},
         seed=I, brief=S, practice_for=NULL_S),
    tool("request_scored_run", "Ask the person to approve starting a scored run. Each challenge allows one attempt, so you cannot "
         "start one yourself: this shows an Approve card in the console and you must stop and wait. Give the plan you will follow.",
         challenge_id=S, plan=S),
    tool("set_spec", "Record what to measure. Leave every field null to use the rules-based reading of the request.",
         quantity={"anyOf": [{"type": "string", "enum": ["width", "diameter", "pitch", "gap", "duty", "height", "ratio"]}, {"type": "null"}]}, feature=NULL_S,
         phase={"anyOf": [{"type": "string", "enum": ["bright", "dark"]}, {"type": "null"}]},
         group={"anyOf": [{"type": "string", "enum": ["moving", "fixed"]}, {"type": "null"}]}, reason=S),
    tool("recall", "The recipe to start from and why, approved lessons, and similar past runs."),
    tool("measure", "Run the whole pipeline: set up, find, focus, zoom, measure, check at a second magnification. "
         "Submits only when submit is true, the run is scored and the two magnifications agree. "
         "changes overrides recipe parts as a JSON object, for example {\"setup\": {\"detector\": \"bse\"}}, or null. "
         "roi_annotation: an annotation ID to go to that region first and measure only inside it, or null to search. "
         "use_references: search first for taught references of this feature (see recall), falling back to the general search.",
         changes_json=NULL_S, submit=B, reason=S, roi_annotation=NULL_S, use_references=B),
    tool("correct", "One general action on the instrument, reporting numbers: assess (sharpness, contrast, noise, clipping, "
         "line direction, gun transmission, stage), align_gun (maximise gun transmission), level_stage (tilt to 0; not for "
         "tilt tasks), straighten (scan rotation so lines run along the axes), stigmate, focus, calibrate_motion (measure how "
         "picture offsets map to stage moves when the stage or scan is rotated). You decide which to use.",
         action={"type": "string", "enum": ["assess", "align_gun", "level_stage", "straighten", "stigmate", "focus", "calibrate_motion"]}, reason=S),
    tool("set_controls", "Set instrument controls directly as a JSON object, e.g. {\"srot\": 0.05} or {\"stageX\": 1e-4, \"mag\": 800}. "
         "Recorded. The stage height (wd) is refused.", values_json=S, reason=S),
    tool("save_reference", "Keep an annotation (a box around the structure that holds the feature, e.g. a comb of electrodes, "
         "big enough to recognise) as a taught example for this specimen and measurement. Later searches look for it first. "
         "Give a clear label (what the box holds). role: search = the structure in its surroundings at survey scale (distinctive context, e.g. the taper ending in the grating); detail = the measured structure close up (e.g. the teeth), checked after arriving; negative = something that looks similar but is NOT the target (e.g. a bond pad). The place (stage position, magnification, rotation, seed) is stored for "
         "go_to_reference, and SAM outlines the box: look at that outline and accept or reject it (accepted outlines train SAM). "
         "One you make is a trial until it leads to a confident measurement or a person accepts the annotation. The box must be at "
         "least 64 px on its short side and not dark or flat; retake=true centres on it, zooms, focuses and averages "
         "frames first, giving a clean reference.",
         role={"type": "string", "enum": ["search", "detail", "negative"]}, annotation_id=S, label=S, quantity={"anyOf": [{"type": "string", "enum": ["width", "diameter", "pitch", "gap", "duty", "height", "ratio"]}, {"type": "null"}]},
         feature=NULL_S, note=S, retake=B),
    tool("go_to_reference", "Return to where a reference was taught (stage position, magnification, scan rotation) and check by "
         "matching that the structure is in view. Exact on the same specimen and seed, a guess elsewhere.",
         reference_id=S, fill=N, reason=S),
    tool("label_annotation", "Change the label of a shape (saved as a new draft version, history kept).",
         annotation_id=S, label=S, note=S),
    tool("propose_regions", "Ask SAM what is in a picture (latest if image_id is null): outlines found by a grid of clicks, "
         "duplicates merged and grouped by size and shape. A large group of alike outlines is usually a repeating feature. "
         "Saved as drafts labelled proposal-<group>. Takes a few seconds; use it to find or check structures.",
         image_id=NULL_S, max_regions=I),
    tool("retire_reference", "Stop using one of your trial references that misleads the search. Approved ones need a person.",
         reference_id=S, reason=S),
    tool("set_imaging", "Remember how a specimen must be imaged for its measured feature (detector, lowest measuring "
         "magnification, beam voltage hv in volts, and fast_frames for a charging specimen: that many fast scans averaged "
         "instead of one slow scan), e.g. photonic grating teeth show only with etd above ~2000x. Used by every later run.",
         specimen=S, detector=NULL_S, min_measure_mag=NULL_N, reason=S, hv=NULL_N, fast_frames={"anyOf": [{"type": "integer"}, {"type": "null"}]}),
    tool("read_card", "Read a challenge's workflow card (brief, spec, target, imaging, program, ruled-out answers, notes, "
         "open questions, status) and its recent trials. Start every task here: it is the task's whole memory.",
         challenge_id=NULL_S),
    tool("edit_card", "Save a new version of a challenge's card. patch_json holds the fields to change: spec/imaging/"
         "target/recipe are merged key by key, notes are appended, program/status/ruled_out/open_questions are replaced. "
         "program = {stages: [{id, goal, checks: [...], try: [{op, with}], recover: {cause: [{op, with}]}, optional}]}. "
         "spec may hold method (band, envelope, square, tilt), band (n from the left), outer, tilts_deg, expected_min/max. "
         "Operations: prepare, reference_search, general_search, survey_box, zoom_parts, zoom_roi, measure_here (with "
         "zoom / adaptive), gap_close_view, check_zooms, tilt_height, tilt_ratio, check_fit, improve_visibility, submit. "
         "Checks: gun>=x, found, has_result, feature_px>=n, count>=n, confident, not_ruled_out, submitted, visible>=x, "
         "in_range. Causes: not_found, ambiguous, too_few, too_small, blurred, dark, "
         "charging, drift, server_error, budget, wrong_identity. Refused if it does not validate.",
         challenge_id=S, patch_json=S, note=S),
    tool("atlas_pictures", "See labelled example pictures of a sample's structures (the clear taught references: what the "
         "target looks like at search and detail scale, and look-alikes marked NOT THE TARGET). Look at them before "
         "exploring a task on that sample.", specimen=S),
    tool("edit_atlas", "Add to the specimen atlas (shared by every task on that sample): structures [{name, looks, size, "
         "role}], distractors [...], imaging, tasks {challenge: what it measures}. Lists are extended. Write what you "
         "saw and confirmed, so the next task on this sample knows what to look for.", specimen=S, patch_json=S, note=S),
    tool("run_card", "Run the card's program on the open run in one go (no thinking in between) and record the trial. "
         "In a sandbox use it to test the card; in an approved scored run it submits only if the checks agree.",
         challenge_id=NULL_S),
    tool("diagnose", "Where a trial went wrong: first failing stage, its cause and checks, writes and seconds per stage, "
         "and the pictures to look at.", trial_id=S),
    tool("compare_trials", "All recent trials of a challenge side by side (version, seed, value, confident, verdict, "
         "failing stage, cause, our-side seconds).", challenge_id=NULL_S),
    tool("replay", "Re-measure stored pictures of earlier runs with a method, offline in seconds, to test a measurement "
         "change before spending sandbox time. Methods: auto, stripes, stripe_pitch, pattern_period, centred_gap, "
         "gap_families, edge_variants. crop_json: [x0,y0,x1,y1] fractions or null.",
         runs_json=S, method=S, quantity=S, phase=S, expect_m=NULL_N, crop_json=NULL_S),
    tool("save_plan", "Save the complete plan for a challenge, worked out in the sandbox: spec (quantity, feature, phase, "
         "group), recipe changes, whether to search with taught references. The scored run then runs it with run_plan "
         "and no thinking between commands (thinking time costs score).", challenge_id=S,
         spec_json=S, changes_json=NULL_S, use_references=B, note=S),
    tool("note_workflow", "Write down one observation about this challenge's workflow while you learn it in the sandbox "
         "(what the specimen looks like, where the target is, which settings and steps worked, what to avoid). Shown to "
         "every later run of the challenge, sandbox or scored.", challenge_id=S, observation=S),
    tool("run_plan", "Execute the saved plan for this run's challenge in one go (no SAM, no thinking in between). In a "
         "scored run it submits only if the checks agree. Returns the result and how many seconds were spent on our side.",
         challenge_id=NULL_S),
    tool("rate_lesson", "After a run, say whether a lesson you were shown helped, hurt or was not relevant. Ratings "
         "decide which lessons become verified or are dropped.", lesson_id=S,
         verdict={"type": "string", "enum": ["helped", "hurt", "not_relevant"]}, why=S),
    tool("teach_status", "The standard teaching checklist for a task on a specimen (null fields: the open run's): which of the "
         "6 steps are done and the next one. Follow it in order for every task before asking for a scored run.",
         quantity=NULL_S, feature=NULL_S, specimen=NULL_S),
    tool("trace_reference", "Where a reference was taught (run, step, picture, the annotation's history and who accepted it) "
         "and every run that used it with its outcome. Use it to backtrack a bad result to its teaching.", reference_id=S),
    tool("references", "Taught references in memory, with trust status and how often each led to a confident measurement.",
         quantity=NULL_S, feature=NULL_S, specimen=NULL_S),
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
    tool("decide_annotation", "Accept or reject an outline or box after checking it with look(show_annotations=true). "
         "Accepted outlines become SAM training data, so accept only ones that follow the feature's real edge. "
         "You cannot change what a person decided.", annotation_id=S, accept=B, reason=S),
    tool("switch_sam_version", "Use a trained SAM version, or 'original'. You may switch only to a version whose held-out test "
         "recommends it; switching back to 'original' is always allowed.", model_id=S, reason=S),
    tool("sam_status", "SAM installed or not, the mask decoder version in use, past versions with their held-out test, and "
         "whether there are enough accepted outlines to train."),
    tool("request_finetune", "Train a new SAM mask decoder in the background from accepted outlines, and test it on a run it "
         "never saw (outlines a person accepted, when any exist). Then switch_sam_version if the test recommends it.", reason=S),
    tool("review", "A short account of a run (the current one if run_id is null): what each phase did and found, how the "
         "instrument was changed (first and last value of each control with reasons, e.g. scan rotation in degrees), the "
         "measurements, key picture IDs to look at, and how earlier runs of this task went. Use it before changing a recipe.",
         run_id=NULL_S),
    tool("steps", "Recorded steps of the current run, newest last.", only_problems=B, last=I),
    tool("candidates", "Regions that stand out in a picture (latest if image_id is null), largest first.", image_id=NULL_S),
    tool("look", "See a picture (latest if image_id is null) as an 8-bit view, optionally cropped to box [x, y, w, h] in original pixels. "
         "show_annotations draws outlines: green accepted, amber drafts. enhance (denoise + local contrast, for your eye only) helps to see faint structures; measurements always use the raw picture. Costs context: crop when you can.", image_id=NULL_S,
         box={"type": ["array", "null"], "items": {"type": "integer"}}, size=I, show_annotations=B, enhance=B),
    tool("acquire", "Take a picture at the CURRENT settings, averaging `frames` scans (1-32; noise falls as sqrt(frames); picture-taking "
         "costs no writes). Returns the image id, pixel size, field, structure_strength (~10 = noise only, >= 40 = clear "
         "repeating structure) and scan-line streaks (charging). Set scan settings first with set_controls (mag, spot, "
         "dwell, detector, hv, res...). Then look at a FULL-RESOLUTION crop to see the structure yourself.",
         frames=I, reason=S),
    tool("analyze", "Run every measuring method on a picture (latest if image_id is null) or on a box [x,y,w,h] in original "
         "pixels: the standard method for the quantity, a 2-D lattice spectrum and an averaged profile across stripes "
         "(period, width, gap, duty). method adds a shape method: envelope = outer circle of a whole disc made of small parts "
         "(metalens outer diameter), square = outer side of a square pad, band = a numbered band. Compare them and across two magnifications before trusting a value.",
         image_id=NULL_S, box={"type": ["array", "null"], "items": {"type": "integer"}},
         quantity={"type": "string", "enum": ["width", "gap", "pitch", "duty", "diameter"]}, phase=S, period_hint_m=NULL_N,
         method={"type": ["string", "null"], "enum": ["envelope", "square", "band", "lattice", None]},
         edge_criterion={"type": ["string", "null"], "enum": ["half", "maxgrad", "rim", "groove", "all", None]}),
    tool("read_policy", "Read the fast-executor policy for a challenge (all fields with defaults). The policy is what runs in the "
         "scored run with no thinking in between: imaging (hv, detector, spot, dwell, frames, res), survey and measure mag, "
         "focus_offset_m (focus = wd - offset), locate_mode, method, band, edge_criterion, insulator/fresh_patch, tolerance.",
         challenge_id=S),
    tool("edit_policy", "Write (merge) fields of the fast-executor policy for a challenge, from what you proved in the sandbox. "
         "patch_json is a JSON object of policy fields. Only you write policies.", challenge_id=S, patch_json=S, note=S),
    tool("run_policy", "Run the fast deterministic executor with your policy on the open run: batched set-up, low-res survey, "
         "jump, full-res measure + second magnification, 0-write state checks. Returns value, confidence, agreement and "
         "the evidence trace. In a scored run it submits only if submit=true AND the value is confident.",
         challenge_id=S, submit=B),
    tool("submit_value", "Submit the final answer (SI units) on the open SCORED run. One attempt: only after the operator agreed in the chat.",
         value=N, reason=S),
    tool("finish", "Close the run record: outcome and failure kind. Writes the episode used by future runs.",
         outcome={"type": "string", "enum": ["success", "failure"]}, value=NULL_N,
         failure={"anyOf": [{"type": "string", "enum": ["not_found", "out_of_focus", "charging", "wrong_feature", "out_of_tolerance",
                                                       "budget", "server", "touch_alarm", "other"]}, {"type": "null"}]}),
    tool("propose_lesson", "Suggest a rule for future runs, citing the step IDs that show it. A person must approve it.",
         text=S, evidence={"type": "array", "items": S}),
]


HEALTH_TOOLS = {"measure", "set_controls", "correct", "look", "go_to_roi", "go_to_reference", "propose_regions"}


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
            ans, png = self._run(name, args)
            if name in HEALTH_TOOLS and isinstance(ans, dict) and self.b.session is not None:
                try:
                    ans["health"] = self.b.health()
                except Exception:
                    pass
            return ans, png
        except Exception as e:
            return {"error": f"{type(e).__name__}: {getattr(e, 'detail', '') or e}"}, None

    def _run(self, name, a):
        b = self.b
        if name == "list_challenges":
            return {"challenges": b.challenges()}, None
        if name == "read_challenge":
            return b.read_challenge(a["challenge_id"]), None
        if name == "open_sandbox":
            return b.open_sandbox(a["specimen"], a["seed"], a["brief"], a["practice_for"]), None
        if name == "request_scored_run":
            return b.request_challenge(a["challenge_id"], a["plan"]), None
        if name == "correct":
            return b.correct(a["action"], a["reason"]), None
        if name == "set_controls":
            return b.set_controls(json.loads(a["values_json"]), a["reason"]), None
        if name == "save_reference":
            return b.save_reference(a["annotation_id"], a["quantity"], a["feature"], a["note"], "agent", a["label"], a["role"],
                                    bool(a.get("retake"))), None
        if name == "go_to_reference":
            return b.go_to_reference(a["reference_id"], a["fill"] or 0.6, a["reason"]), None
        if name == "label_annotation":
            return b.label(a["annotation_id"], a["label"], a["note"]), None
        if name == "propose_regions":
            return b.propose_regions(a["image_id"], max_regions=max(1, min(a["max_regions"] or 12, 30))), None
        if name == "retire_reference":
            return b.retire_reference(a["reference_id"], a["reason"]), None
        if name == "read_card":
            return b.read_card(a["challenge_id"]), None
        if name == "edit_card":
            return b.edit_card(a["challenge_id"], json.loads(a["patch_json"]), a["note"]), None
        if name == "atlas_pictures":
            return b.atlas_pictures(a["specimen"])
        if name == "edit_atlas":
            return b.edit_atlas(a["specimen"], json.loads(a["patch_json"]), a["note"]), None
        if name == "run_card":
            return b.run_card(a["challenge_id"]), None
        if name == "diagnose":
            return b.diagnose(a["trial_id"]), None
        if name == "compare_trials":
            return b.compare_trials(a["challenge_id"]), None
        if name == "replay":
            from ..replay import replay
            res = replay(b.store, json.loads(a["runs_json"]), a["method"], a["quantity"], a["phase"], a["expect_m"],
                         crop=json.loads(a["crop_json"]) if a["crop_json"] else None)
            for r in res["runs"]:                       # keep it compact for the model
                r["pictures"] = [{k: p.get(k) for k in ("role", "pixel_nm", "value", "count", "variants")} for p in r["pictures"][:8]]
            return res, None
        if name == "save_plan":
            spec = json.loads(a["spec_json"])
            ch = json.loads(a["changes_json"]) if a["changes_json"] else None
            return b.save_plan(a["challenge_id"], spec, ch, a["use_references"], a["note"]), None
        if name == "note_workflow":
            return b.note_workflow(a["challenge_id"], a["observation"]), None
        if name == "run_plan":
            return b.run_plan(a["challenge_id"]), None
        if name == "rate_lesson":
            return b.rate_lesson(a["lesson_id"], a["verdict"], a["why"]), None
        if name == "set_imaging":
            return b.set_imaging(a["specimen"], a["detector"], a["min_measure_mag"], a["reason"], a.get("hv"), a.get("fast_frames")), None
        if name == "teach_status":
            return b.teach_status(a["quantity"], a["feature"], a["specimen"]), None
        if name == "trace_reference":
            return b.trace_reference(a["reference_id"]), None
        if name == "references":
            return {"references": b.references(a["quantity"], a["feature"], a["specimen"])}, None
        if name == "set_spec":
            given = {k: a[k] for k in ("quantity", "feature", "phase", "group") if a[k] is not None}
            return b.set_spec(given or None, a["reason"]), None
        if name == "recall":
            return b.recall(), None
        if name == "measure":
            changes = json.loads(a["changes_json"]) if a["changes_json"] else None
            return b.measure(changes, a["submit"], a["reason"], roi=a["roi_annotation"], actor="agent",
                             use_references=a["use_references"]), None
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
        if name == "decide_annotation":
            return b.decide(a["annotation_id"], a["accept"], a["reason"], "agent"), None
        if name == "switch_sam_version":
            return b.models.activate(a["model_id"], by="agent", reason=a["reason"]), None
        if name == "sam_status":
            return b.models.status(), None
        if name == "request_finetune":
            return b.models.train(a["reason"]), None
        if name == "review":
            return b.review(a["run_id"]), None
        if name == "steps":
            return {"steps": b.steps(a["only_problems"], max(1, min(a["last"], 60)))}, None
        if name == "candidates":
            return {"regions": b.candidates(a["image_id"])}, None
        if name == "acquire":
            return b.acquire_avg(a["frames"], a["reason"]), None
        if name == "analyze":
            return b.analyze(a["image_id"], a["box"], a["quantity"], a["phase"] or "bright", a["period_hint_m"], a.get("method"), a.get("edge_criterion")), None
        if name == "read_policy":
            return b.read_policy(a["challenge_id"]), None
        if name == "edit_policy":
            return b.edit_policy(a["challenge_id"], a["patch_json"], a["note"]), None
        if name == "run_policy":
            return b.run_policy(a["challenge_id"], a["submit"]), None
        if name == "submit_value":
            return b.submit_value(a["value"], a["reason"]), None
        if name == "look":
            info, png = b.look(a["image_id"], a["box"], max(64, min(a["size"], 768)), a["show_annotations"], a["enhance"])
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
