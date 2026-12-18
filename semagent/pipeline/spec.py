"""What to measure, read from the request. Claude can fill this in; the rules below are the fallback."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

QUANTITIES = {"duty": ("duty cycle", "duty-cycle", "fill factor", "fill fraction"),
              "ratio": ("dimensionless ratio", "height ratio", "divide the"),
              "height": ("true height", "height of"),
              "width": ("side length", "width", "linewidth", "line width", "thickness of the line"), "diameter": ("diameter", "radius"),
              "pitch": ("pitch", "period", "periodicity", "centre-to-centre", "center-to-center", "centre to centre", "row spacing",
                        "lattice spacing", "spacing of the lattice"), "gap": ("gap", "space between", "separation", "spacing")}


@dataclass(frozen=True)
class Spec:
    quantity: str                  # width, diameter, pitch, gap
    feature: str                   # what is measured, singular: "electrode", "pillar"
    phase: str = "bright"          # which side of the edges is the feature: bright or dark
    radius: bool = False           # the request asks for a radius: report half the diameter
    expected_min: float | None = None
    expected_max: float | None = None
    source: str = "rules"
    group: str | None = None       # which of two interleaved sets: "moving" or "fixed" (e.g. MEMS comb fingers)
    method: str | None = None      # how: None (default for the quantity), "band", "envelope", "square", "tilt"
    band: int | None = None        # with method "band": which band from the left (1-based)
    outer: bool | None = None      # with "square": the outermost edge (metal under a layer counts)
    tilts_deg: tuple | None = None # with "tilt": tilts to measure at, e.g. (0, 20, 35)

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
    group = "moving" if "moving" in text else ("fixed" if re.search(r"(?<!skip the )fixed", text) else None)
    method = band = outer = None
    nth = re.search(r"\b(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th) band from the left", text)
    if nth:
        method, band = "band", {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
                                "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5}[nth.group(1)]
    if quantity == "diameter" and any(w in text for w in ("outside diameter", "outer diameter", "whole lens",
                                                            "patterned with")):
        method = "envelope"
    if re.search(r"\bside length\b", text):
        quantity, method, outer = "width", "square", ("under" in text or "including" in text)
    if "height" in text and ("tilt" in text or "projection" in text):
        quantity, method = "height", "tilt"
    if "ratio" in text and "height" in text:
        quantity, method = "ratio", "tilt"
    return Spec(quantity, feature, phase, "radius" in text and quantity == "diameter", lo, hi, "rules", group,
                method, band, outer)
