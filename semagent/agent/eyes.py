"""The agent's eyes inside a compiled run: one bounded Claude call that looks at a picture (with the sample's atlas
text and example pictures) and either boxes the target or judges whether the view shows it. Everything else in the run
stays code."""
from __future__ import annotations

import base64
import json

import cv2
import numpy as np

from .loop import MODEL

BOX_SCHEMA = {"type": "object", "additionalProperties": False,
              "properties": {"found": {"type": "boolean"},
                             "box": {"type": "array", "items": {"type": "number"}},
                             "label": {"type": "string"}, "is_target": {"type": "boolean"},
                             "confidence": {"type": "number"}, "reason": {"type": "string"}},
              "required": ["found", "box", "label", "is_target", "confidence", "reason"]}
JUDGE_SCHEMA = {"type": "object", "additionalProperties": False,
                "properties": {"verdict": {"type": "string", "enum": ["measure", "deeper", "wrong"]},
                               "box": {"type": "array", "items": {"type": "number"}}, "label": {"type": "string"},
                               "reason": {"type": "string"}, "location_ok": {"type": "boolean"}},
                "required": ["verdict", "box", "label", "reason", "location_ok"]}


def where_view(overview: np.ndarray, chosen_box, view_box) -> str:
    """The overview with the chosen region (green) and where the current close-up is (red), as a PNG for the eyes."""
    a = overview.astype(np.float32)
    a = a.mean(2) if a.ndim == 3 else a
    lo, hi = np.percentile(a, (0.5, 99.5))
    v = cv2.cvtColor(np.clip((a - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    t = max(2, v.shape[1] // 300)
    if chosen_box:
        x, y, w, h = [int(round(q)) for q in chosen_box]
        cv2.rectangle(v, (x, y), (x + w, y + h), (0, 200, 0), t)
    x, y, w, h = [int(round(q)) for q in view_box]
    w, h = max(w, 6), max(h, 6)
    cv2.rectangle(v, (x, y), (x + w, y + h), (0, 0, 255), t)
    k = max(1.0, max(v.shape[:2]) / 768)
    if k > 1:
        v = cv2.resize(v, (int(v.shape[1] / k), int(v.shape[0] / k)), interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", v)
    return base64.b64encode(png.tobytes()).decode()


def _view(img: np.ndarray, size: int = 768) -> tuple[str, float]:
    a = img.astype(np.float32)
    a = a.mean(2) if a.ndim == 3 else a
    lo, hi = np.percentile(a, (0.5, 99.5))
    v = np.clip((a - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    k = max(1.0, max(v.shape) / size)
    if k > 1:
        v = cv2.resize(v, (int(v.shape[1] / k), int(v.shape[0] / k)), interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", v)
    return base64.b64encode(png.tobytes()).decode(), k


def _ask(client, content: list, schema: dict, effort: str = "medium") -> dict:
    msg = client.messages.create(model=MODEL, max_tokens=4000, thinking={"type": "adaptive"},
                                 output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
                                 messages=[{"role": "user", "content": content}])
    if msg.stop_reason == "refusal":
        raise RuntimeError("the eyes call was refused")
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    return json.loads(text)


def _context(card: dict, atlas: dict | None) -> str:
    spec = card.get("spec") or {}
    t = card.get("target") or {}
    parts = [f"Task brief: {card.get('brief', '')[:700]}",
             f"Measure: {spec.get('quantity')} of {spec.get('feature')}" + (f" (band {spec['band']} from the left)" if spec.get("band") else ""),
             f"Target description: {t.get('description', '')}"]
    if t.get("measure_when"):
        parts.append(f"READY TO MEASURE WHEN: {t['measure_when']}. If this holds, the verdict is 'measure': every "
                     "extra zoom costs scarce instrument budget, so do not go deeper for a prettier picture.")
    if atlas:
        parts.append(f"Sample: {atlas.get('summary', '')}")
        parts.append("Structures: " + "; ".join((f"{s.get('name')}: {s.get('looks', '')} {s.get('size', '')}" if isinstance(s, dict) else str(s))
                                                for s in atlas.get("structures", [])))
        txt = lambda x: x if isinstance(x, str) else "; ".join(f"{k}: {v}" for k, v in x.items()) if isinstance(x, dict) else str(x)
        parts.append("Look-alikes (NOT the target): " + "; ".join(txt(d) for d in atlas.get("distractors", [])))
    return "\n".join(parts)


def box_target(client, img: np.ndarray, pixel: float, card: dict, atlas: dict | None, examples_png: str | None, effort: str = "medium") -> dict:
    """Box the target on a picture. Returns {found, box [x, y, w, h] in picture pixels, confidence, reason}."""
    pic, k = _view(img)
    H, W = img.shape[:2]
    content = [{"type": "text", "text": _context(card, atlas) +
                f"\n\nThe picture below is {W} x {H} px at {pixel * 1e9:.0f} nm per pixel (shown scaled by 1/{k:.2f}). "
                "Find the structure that holds the target (the region to zoom into to measure it), avoiding the "
                "look-alikes. Give box = [x, y, w, h] in the SHOWN picture's pixels, a bit larger than the structure. "
                "label = the specific name of what you boxed (e.g. 'stepped passivation window, all four bands', "
                "'band 3: M3 horizontal tracks', 'grating teeth block at the wide end of the taper'); is_target = true "
                "only if the box holds the measured feature itself, false if it is the larger structure around it. "
                "If it is not in view, found=false, box=[], label=''."}]
    if examples_png:
        content += [{"type": "text", "text": "Labelled examples of this sample's structures (green = target kind, red = NOT the target):"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": examples_png}}]
    content += [{"type": "text", "text": "Picture to box:"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": pic}}]
    out = _ask(client, content, BOX_SCHEMA, effort)
    if out.get("found") and len(out.get("box") or []) == 4:
        out["box"] = [float(v) * k for v in out["box"]]
    return out


def judge_view(client, img: np.ndarray, pixel: float, card: dict, atlas: dict | None, examples_png: str | None,
               where_png: str | None = None) -> dict:
    """After zooming: does this view show the target well enough to measure? measure / deeper / wrong."""
    pic, k = _view(img)
    content = [{"type": "text", "text": _context(card, atlas) +
                f"\n\nThis is the view after zooming into the chosen region ({pixel * 1e9:.1f} nm per pixel). Decide: "
                "'measure' if it clearly shows the target with features big enough to measure, 'deeper' if it is the "
                "target but features are too small or blurred (zoom further), 'wrong' if it is not the target "
                "(a look-alike or empty). Unless verdict is 'wrong', also give box = [x, y, w, h] in the SHOWN picture's "
                "pixels around the part of the view that holds the target (only the target, e.g. only the teeth block); "
                "box=[] if the target fills the whole view. label = the specific name of what the view (or box) shows."}]
    if examples_png:
        content += [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": examples_png}}]
    if where_png:
        content += [{"type": "text", "text": "WHERE THIS VIEW IS: the next picture is the earlier overview. GREEN = the "
                     "region you chose there as the target; RED = where the current close-up actually is. Close up, "
                     "look-alike structures (e.g. neighbouring bands of tracks) are indistinguishable, so judge identity "
                     "HERE: location_ok = true only if RED lies inside the right structure (for a band task: the band "
                     "with the right position, counted in the overview). If RED is in a different structure, verdict "
                     "must be 'wrong'."},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": where_png}}]
    else:
        content += [{"type": "text", "text": "No overview is available: set location_ok from the view alone."}]
    content += [{"type": "text", "text": "The current close-up:"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": pic}}]
    out = _ask(client, content, JUDGE_SCHEMA)
    if out.get("location_ok") is False:
        out["verdict"] = "wrong"
    if len(out.get("box") or []) == 4:
        out["box"] = [float(v) * k for v in out["box"]]
    return out


STEER_SCHEMA = {"type": "object", "additionalProperties": False,
                "properties": {"action": {"type": "string", "enum": ["box_go", "zoom", "overview", "measure", "give_up"]},
                               "box": {"type": "array", "items": {"type": "number"}},
                               "pixel_m": {"type": "number"}, "label": {"type": "string"},
                               "reason": {"type": "string"}},
                "required": ["action", "box", "pixel_m", "label", "reason"]}


def steer(client, img: np.ndarray, pixel: float, card: dict, atlas: dict | None, examples_png: str | None,
          where_png: str | None, history: list, writes_left: int) -> dict:
    """One move of the agent-steered search: Claude looks at the current view and decides what to do next."""
    pic, k = _view(img)
    H, W = img.shape[:2]
    content = [{"type": "text", "text": _context(card, atlas) + f"""

You are steering a scanning electron microscope to get a picture in which the target above can be measured.
Current view: {W} x {H} px at {pixel * 1e9:.1f} nm per pixel (field {W * pixel * 1e6:.1f} um wide), shown scaled by 1/{k:.2f}.
Instrument writes left: {writes_left} (a box_go or zoom costs about 6-10, measuring and checking need about 25 more).
Moves so far:
{chr(10).join(history) if history else '(none yet)'}

Pick exactly ONE action:
- box_go: the target (or the region holding it) is in this view but off-centre or small. box = [x, y, w, h] in the SHOWN
  picture's pixels around it; the stage centres on it and zooms so it fills ~70% of the view.
- zoom: the target fills the view and is centred but features are too small. pixel_m = the pixel size to go to (m),
  chosen from the feature size you see and the READY TO MEASURE rule. Zoom stays centred.
- overview: you are lost or the view is wrong (look-alike, empty, noise only). Goes back to the overview.
- measure: the READY TO MEASURE rule holds now. If the target is only part of the view, give box around it (shown
  pixels); else box = [].
- give_up: the target cannot be found or resolved within the budget.
Do not repeat a move that already failed. Prefer measure as soon as the rule holds. label = specific name of what the
box (or view) shows. Unused fields: box = [], pixel_m = 0."""}]
    if examples_png:
        content += [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": examples_png}}]
    if where_png:
        content += [{"type": "text", "text": "The overview: GREEN = where the target was chosen, RED = the current view."},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": where_png}}]
    content += [{"type": "text", "text": "The current view:"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": pic}}]
    out = _ask(client, content, STEER_SCHEMA)
    if len(out.get("box") or []) == 4:
        out["box"] = [float(v) * k for v in out["box"]]
    return out
