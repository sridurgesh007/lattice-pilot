"""What to measure, read from the request. Claude can fill this in; the rules below are the fallback."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

QUANTITIES = {"width": ("width", "linewidth", "line width", "thickness of the line"), "diameter": ("diameter", "radius"),
              "pitch": ("pitch", "period", "periodicity"), "gap": ("gap", "spacing", "space between", "separation")}


@dataclass(frozen=True)
class Spec:
    quantity: str                  # width, diameter, pitch, gap
    feature: str                   # what is measured, singular: "electrode", "pillar"
    phase: str = "bright"          # which side of the edges is the feature: bright or dark
    radius: bool = False           # the request asks for a radius: report half the diameter
    expected_min: float | None = None
    expected_max: float | None = None
    source: str = "rules"

    def to_dict(self) -> dict:
        return asdict(self)


def _singular(word: str) -> str:
    for end, rep in (("ies", "y"), ("ses", "s"), ("s", "")):
        if word.endswith(end) and len(word) > 4:
            return word[: -len(end)] + rep
    return word


def read_brief(brief: str) -> Spec:
    text = brief.lower()
    quantity = next((q for q, cues in QUANTITIES.items() if any(c in text for c in cues)), None)
    if quantity is None:
        raise ValueError("the request does not say which quantity to measure")
    m = re.search(r"(?:of|between) (?:the |each |every |all )?([a-z\- ]+?)(?: of| on| in| at|\.|,|$)", text)
    feature = _singular(m.group(1).split()[-1]) if m else "feature"
    phase = "dark" if quantity == "gap" or any(w in text for w in ("hole", "trench", "groove", "void")) else "bright"
    sizes = [float(v) * {"nm": 1e-9, "µm": 1e-6, "um": 1e-6, "micrometre": 1e-6, "micrometer": 1e-6, "mm": 1e-3}[u]
             for v, u in re.findall(r"(\d+(?:\.\d+)?)\s*(nm|µm|um|micrometres?|micrometers?|mm)\b", text)]
    lo = min(sizes) / 3 if sizes else None
    hi = max(sizes) * 3 if sizes else None
    return Spec(quantity, feature, phase, "radius" in text and quantity == "diameter", lo, hi)
