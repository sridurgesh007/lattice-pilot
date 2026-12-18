"""Annotations on pictures: boxes, polygons, include/exclude points and masks, all in original pixels.

A person and the agent use the same calls. Nothing is ever edited in place: a revision is a new row whose parent is
the old one. Only a person can accept or reject, and only accepted masks are used for training.
"""
from __future__ import annotations

import json
import time

from ..store.db import Store
from ..store.ids import new_id
from . import geometry as g

KINDS = ("box", "polygon", "points", "mask")


class Annotations:
    def __init__(self, store: Store):
        self.store = store
        self._outlines: dict[str, list] = {}           # rows never change, so their outlines can be kept

    def _size(self, image: str) -> tuple[dict, int, int]:
        row = self.store.one("SELECT * FROM images WHERE id=?", image)
        if row is None:
            raise g.ShapeError("no such picture")
        return row, row["width"], row["height"]

    def clean(self, kind: str, geom, w: int, h: int):
        if kind == "box":
            return g.box(geom, w, h)
        if kind == "polygon":
            return g.polygon(geom, w, h)
        if kind == "points":
            return g.points(geom, w, h)
        if kind == "mask":
            if not isinstance(geom, dict) or list(geom.get("size", [])) != [h, w]:
                raise g.ShapeError("a mask is COCO RLE with the picture's size")
            return {"size": [h, w], "counts": geom["counts"]}
        raise g.ShapeError(f"kind must be one of {KINDS}")

    def add(self, image: str, kind: str, geom, author: str, label: str = "", note: str = "",
            parent: str | None = None, source: dict | None = None, actor: str | None = None) -> dict:
        row, w, h = self._size(image)
        geom = self.clean(kind, geom, w, h)
        area, bbox = g.area_bbox(kind, geom, w, h)
        aid, version = new_id("ann"), 1
        with self.store.tx() as db:
            if parent:
                old = db.execute("SELECT version, status FROM annotations WHERE id=?", (parent,)).fetchone()
                if old is None:
                    raise g.ShapeError("no such annotation to revise")
                version = old[0] + 1
            db.execute("INSERT INTO annotations(id,image,run,kind,label,geometry,bbox,area,author,status,parent,version,source,note,created)"
                       " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (aid, image, row["run"], kind, label[:80], json.dumps(geom), json.dumps(bbox), area, author, "draft",
                        parent, version, json.dumps(source) if source else None, note[:500], time.time()))
        if row["run"]:
            self.store.add_step(row["run"], actor or ("user" if author == "user" else "agent" if author == "agent" else "code"),
                                "annotate", "revise" if parent else f"draw_{kind}", {"image": image, "label": label, "parent": parent},
                                {"annotation": aid, "area_px": round(area), "bbox": [round(v) for v in bbox]}, "ok",
                                note or f"{author} drew a {kind}", image=image)
        return self.get(aid)

    def decide(self, aid: str, accept: bool, note: str = "", by: str = "user") -> dict:
        """Accept or reject. A person or the agent may decide; the agent never overrides a person's decision.
        Accepting a revision retires the version it replaces."""
        if by not in ("user", "agent"):
            raise ValueError("decided by user or agent")
        a = self.get(aid)
        if a["status"] not in ("draft", "rejected", "accepted"):
            raise g.ShapeError(f"this annotation is {a['status']}")
        if by == "agent" and a.get("decided_by") == "user":
            raise g.ShapeError("a person already decided this one; the agent cannot change it")
        with self.store.tx() as db:
            db.execute("UPDATE annotations SET status=?, decided=?, decided_by=? WHERE id=?",
                       ("accepted" if accept else "rejected", time.time(), by, aid))
            if accept and a["parent"]:
                db.execute("UPDATE annotations SET status='replaced' WHERE id=? AND status IN ('draft','accepted')", (a["parent"],))
        if a["run"]:
            who = "a person" if by == "user" else "the agent"
            self.store.add_step(a["run"], by, "annotate", "accept" if accept else "reject", {"annotation": aid}, None, "ok",
                                note or f"{who} {'accepted' if accept else 'rejected'} it", image=a["image"])
        return self.get(aid)

    def get(self, aid: str) -> dict:
        r = self.store.one("SELECT * FROM annotations WHERE id=?", aid)
        if r is None:
            raise g.ShapeError("no such annotation")
        return self._row(r)

    def _row(self, r: dict) -> dict:
        r = dict(r)
        for k in ("geometry", "bbox", "source"):
            r[k] = json.loads(r[k]) if r[k] else None
        return r

    def on(self, image: str, include_rejected: bool = False) -> list[dict]:
        q = "SELECT * FROM annotations WHERE image=?" + ("" if include_rejected else " AND status IN ('draft','accepted')") + " ORDER BY created"
        return [self._row(r) for r in self.store.rows(q, image)]

    def outline(self, a: dict) -> list | None:
        if a["kind"] != "mask":
            return None
        if a["id"] not in self._outlines:
            self._outlines[a["id"]] = g.outline(a["geometry"])
        return self._outlines[a["id"]]

    def summary(self, a: dict, outline_points: int = 0) -> dict:
        """What the agent reads: small, never the full mask."""
        out = {k: a[k] for k in ("id", "image", "kind", "label", "author", "status", "version", "parent", "note")}
        out["bbox"] = [round(v, 1) for v in a["bbox"]]
        out["area_px"] = round(a["area"])
        if a["kind"] in ("box", "polygon", "points"):
            out["geometry"] = a["geometry"]
        if a["source"]:
            out["source"] = {k: a["source"][k] for k in ("model", "score", "prompts") if k in a["source"]}
        if outline_points and a["kind"] == "mask":
            out["outline"] = g.outline(a["geometry"], outline_points)[:1]
        return out

    def filled(self, a: dict) -> dict | None:
        """The annotation's area as COCO RLE (None for points)."""
        if a["kind"] == "mask":
            return a["geometry"]
        _, w, h = self._size(a["image"])
        return g.rle_of(a["kind"], a["geometry"], w, h)

    def coco(self, status: str = "accepted") -> dict:
        """Accepted annotations as one COCO file that CVAT, Label Studio and SAM training read."""
        rows = [self._row(r) for r in self.store.rows("SELECT * FROM annotations WHERE status=? AND kind!='points' ORDER BY created", status)]
        labels = sorted({r["label"] or "object" for r in rows})
        cat = {name: i + 1 for i, name in enumerate(labels)}
        images, anns, seen = [], [], {}
        for r in rows:
            if r["image"] not in seen:
                im = self.store.one("SELECT * FROM images WHERE id=?", r["image"])
                seen[r["image"]] = len(seen) + 1
                images.append({"id": seen[r["image"]], "file_name": im["path"].replace("\\", "/").split("/")[-1],
                               "width": im["width"], "height": im["height"], "semagent_image": im["id"],
                               "pixel_m": im["pixel"], "run": im["run"]})
            seg = r["geometry"] if r["kind"] == "mask" else \
                ([[c for p in r["geometry"] for c in p]] if r["kind"] == "polygon" else
                 [[r["bbox"][0], r["bbox"][1], r["bbox"][0] + r["bbox"][2], r["bbox"][1], r["bbox"][0] + r["bbox"][2],
                   r["bbox"][1] + r["bbox"][3], r["bbox"][0], r["bbox"][1] + r["bbox"][3]]])
            anns.append({"id": len(anns) + 1, "image_id": seen[r["image"]], "category_id": cat[r["label"] or "object"],
                         "segmentation": seg, "area": r["area"], "bbox": r["bbox"], "iscrowd": 0, "semagent_annotation": r["id"],
                         "author": r["author"]})
        return {"info": {"description": "SEM Agent accepted annotations", "version": "1.0"}, "images": images,
                "annotations": anns, "categories": [{"id": i, "name": n} for n, i in cat.items()]}
