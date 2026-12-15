"""Annotation shapes in original picture pixels, and masks in COCO run-length encoding.

COCO RLE is what SAM itself produces and what CVAT and Label Studio import, so masks move between tools unchanged.
pycocotools does the mask arithmetic; shapely checks polygons drawn by a person or the agent.
"""
from __future__ import annotations

import cv2
import numpy as np
from pycocotools import mask as cocomask
from shapely.geometry import MultiPolygon, Polygon
from shapely.validation import make_valid


class ShapeError(ValueError):
    pass


def box(geom, w: int, h: int) -> list[float]:
    """[x, y, width, height], clipped to the picture."""
    try:
        x, y, bw, bh = (float(v) for v in geom)
    except (TypeError, ValueError):
        raise ShapeError("a box is [x, y, width, height] in picture pixels")
    x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(float(w), x + bw), min(float(h), y + bh)
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ShapeError("the box is smaller than 2 pixels or outside the picture")
    return [x0, y0, x1 - x0, y1 - y0]


def polygon(geom, w: int, h: int) -> list[list[float]]:
    """At least 3 corners [[x, y], ...]. Self-crossing outlines are repaired; the largest part is kept."""
    try:
        pts = [(float(p[0]), float(p[1])) for p in geom]
    except (TypeError, ValueError, IndexError):
        raise ShapeError("a polygon is [[x, y], [x, y], ...] in picture pixels")
    if len(pts) < 3:
        raise ShapeError("a polygon needs at least 3 corners")
    poly = Polygon(pts)
    if not poly.is_valid:                  # repair first: clipping a self-crossing outline fails
        poly = make_valid(poly)
    poly = poly.intersection(Polygon([(0, 0), (w, 0), (w, h), (0, h)]))
    if isinstance(poly, MultiPolygon) or poly.geom_type == "GeometryCollection":
        parts = [g for g in getattr(poly, "geoms", []) if g.geom_type == "Polygon"]
        if not parts:
            raise ShapeError("the polygon has no area inside the picture")
        poly = max(parts, key=lambda g: g.area)
    if poly.is_empty or poly.area < 4:
        raise ShapeError("the polygon has no area inside the picture")
    return [[round(x, 2), round(y, 2)] for x, y in list(poly.exterior.coords)[:-1]]


def points(geom, w: int, h: int) -> list[list[float]]:
    """[[x, y, 1], [x, y, 0], ...]: 1 means 'this is it', 0 means 'not this'."""
    try:
        out = [[float(p[0]), float(p[1]), int(p[2])] for p in geom]
    except (TypeError, ValueError, IndexError):
        raise ShapeError("points are [[x, y, 1 or 0], ...] in picture pixels")
    if not out or any(p[2] not in (0, 1) for p in out):
        raise ShapeError("give at least one point, each marked 1 (include) or 0 (exclude)")
    if any(not (0 <= p[0] < w and 0 <= p[1] < h) for p in out):
        raise ShapeError("a point lies outside the picture")
    if not any(p[2] == 1 for p in out):
        raise ShapeError("at least one point must be marked 1 (include)")
    return out


def encode(mask: np.ndarray) -> dict:
    rle = cocomask.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": [int(v) for v in rle["size"]], "counts": rle["counts"].decode("ascii")}


def decode(rle: dict) -> np.ndarray:
    return cocomask.decode({"size": rle["size"], "counts": rle["counts"].encode("ascii")}).astype(bool)


def rle_of(kind: str, geom, w: int, h: int) -> dict | None:
    """The filled area of a shape as RLE, for areas, overlaps and training. Points have no area."""
    if kind == "mask":
        return geom
    if kind == "box":
        return _frpy([[geom[0], geom[1], geom[0] + geom[2], geom[1], geom[0] + geom[2], geom[1] + geom[3], geom[0], geom[1] + geom[3]]], w, h)
    if kind == "polygon":
        return _frpy([[c for p in geom for c in p]], w, h)
    return None


def _frpy(polys, w, h) -> dict:
    rle = cocomask.merge(cocomask.frPyObjects(polys, h, w))
    return {"size": [int(v) for v in rle["size"]], "counts": rle["counts"].decode("ascii")}


def _coco(rle: dict) -> dict:
    return {"size": rle["size"], "counts": rle["counts"].encode("ascii")}


def area_bbox(kind: str, geom, w: int, h: int) -> tuple[float, list[float]]:
    if kind == "points":
        xs, ys = [p[0] for p in geom], [p[1] for p in geom]
        return 0.0, [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
    rle = _coco(rle_of(kind, geom, w, h))
    return float(cocomask.area(rle)), [float(v) for v in cocomask.toBbox(rle)]


def iou(a: dict, b: dict) -> float:
    return float(cocomask.iou([_coco(a)], [_coco(b)], [0])[0][0])


def outline(rle: dict, max_points: int = 400) -> list[list[list[float]]]:
    """The edges of a mask as polygons, simplified, for drawing and for the agent to read."""
    m = decode(rle).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
    total = sum(len(c) for c in contours) or 1
    out = []
    for c in contours:
        eps = 0.6
        while True:
            a = cv2.approxPolyDP(c, eps, True)
            if len(a) * total / max(len(c), 1) <= max_points or eps > 8:
                break
            eps *= 1.6
        if len(a) >= 3:
            out.append([[float(p[0][0]), float(p[0][1])] for p in a])
    return out
