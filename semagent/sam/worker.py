"""SAM 2.1 in its own process, so PyTorch never loads into the console. Reads one JSON request per line.

Run by the console with the SAM environment's Python:  python -m semagent.sam.worker --ckpt ... --config ...
Requests:  {"op": "segment", "image": path, "key": sha, "box": [x0,y0,x1,y1]|null, "points": [[x,y],...]|null,
            "labels": [1,0,...]|null, "multimask": bool}
           {"op": "decoder", "path": path|null}      swap in a fine-tuned mask decoder, or go back to the original
Each picture is processed once; later prompts on it reuse the result.
"""
from __future__ import annotations

import argparse
import base64
import collections
import copy
import json
import sys
import time

import cv2
import numpy as np


def to_rgb8(img: np.ndarray) -> np.ndarray:
    """The same 8-bit view for serving and training: a percentile stretch of the raw picture.
    Ordinary colour pictures keep their colours, which SAM was trained on."""
    if img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    a = img.astype(np.float32)
    if a.ndim == 3:
        a = a.mean(2)
    lo, hi = np.percentile(a, (0.5, 99.5))
    v = np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return np.repeat(v[:, :, None], 3, axis=2)


def load(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot read {path}")
    return img


def build(ckpt: str, config: str, device: str):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    model = build_sam2(config, ckpt, device=device)
    return model, SAM2ImagePredictor(model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    ap.add_argument("--decoder", default=None)
    a = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, pred = build(a.ckpt, a.config, device)
    base = copy.deepcopy({k: v.detach().cpu() for k, v in model.sam_mask_decoder.state_dict().items()})
    decoder = None
    if a.decoder:
        model.sam_mask_decoder.load_state_dict(torch.load(a.decoder, map_location=device))
        decoder = a.decoder
    cache: collections.OrderedDict = collections.OrderedDict()
    out = sys.stdout

    def reply(d):
        out.write(json.dumps(d) + "\n")
        out.flush()

    reply({"ok": True, "op": "hello", "device": device, "model": a.ckpt.replace("\\", "/").split("/")[-1], "decoder": decoder})
    for line in sys.stdin:
        try:
            r = json.loads(line)
            if r["op"] == "quit":
                break
            if r["op"] == "decoder":
                sd = base if r["path"] is None else torch.load(r["path"], map_location="cpu")
                model.sam_mask_decoder.load_state_dict(sd)
                decoder = r["path"]
                reply({"ok": True, "decoder": decoder})
                continue
            if r["op"] != "segment":
                reply({"ok": False, "error": f"unknown op {r['op']}"})
                continue
            t0 = time.perf_counter()
            key = r["key"]
            if key in cache:
                pred._features, pred._orig_hw = cache[key]
                pred._is_image_set, pred._is_batch = True, False
                cache.move_to_end(key)
                fresh = False
            else:
                with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    pred.set_image(to_rgb8(load(r["image"])))
                cache[key] = (pred._features, pred._orig_hw)
                while len(cache) > 4:
                    cache.popitem(last=False)
                fresh = True
            box = np.array(r["box"], np.float32) if r.get("box") else None
            pts = np.array(r["points"], np.float32) if r.get("points") else None
            labels = np.array(r["labels"], np.int32) if r.get("points") else None
            with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                masks, scores, _ = pred.predict(point_coords=pts, point_labels=labels, box=box,
                                                multimask_output=bool(r.get("multimask")))
            order = np.argsort(-scores)
            found = []
            for i in order[:3]:
                m = masks[i] > 0.5
                found.append({"bits": base64.b64encode(np.packbits(m).tobytes()).decode(), "shape": list(m.shape),
                              "score": float(scores[i])})
            reply({"ok": True, "masks": found, "ms": round((time.perf_counter() - t0) * 1000, 1), "embedded": fresh, "decoder": decoder})
        except Exception as e:                                  # one bad request never stops the worker
            reply({"ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
