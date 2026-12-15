"""Fine-tune SAM 2.1's mask decoder on accepted outlines, then compare with the original on held-out runs.

Runs in the SAM environment:  python -m semagent.sam.train --manifest m.json --out folder --steps 300 --ckpt ...
The picture encoder and prompt encoder stay frozen; only the small mask decoder learns. Box prompts come from each
outline's bounding box, jittered during training. Writes decoder.pt and report.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .worker import build, load, to_rgb8

POOR_IOU = 0.75


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    man = json.loads(open(a.manifest).read())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, pred = build(a.ckpt, a.config, dev)
    t0 = time.time()

    feats = {}
    for path in sorted({i["image"] for i in man["items"]}):
        with torch.no_grad():
            pred.set_image(to_rgb8(load(path)))
        feats[path] = ({"image_embed": pred._features["image_embed"].detach(),
                        "high_res_feats": [h.detach() for h in pred._features["high_res_feats"]]}, pred._orig_hw[-1])
    data = []
    for i in man["items"]:
        m = cv2.imread(i["mask"], cv2.IMREAD_GRAYSCALE) > 127
        ys, xs = np.nonzero(m)
        if xs.size < 4:
            continue
        tight = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        data.append({**i, "gt": m, "box": i.get("prompt") or tight, "drawn": bool(i.get("prompt")),
                     "t256": torch.tensor(cv2.resize(m.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA), device=dev)})
    train = [d for d in data if d["group"] not in man["held"]]
    held = [d for d in data if d["group"] in man["held"]]
    if not train or not held:
        raise SystemExit("need outlines both to train on and to hold out")
    dec, enc = model.sam_mask_decoder, model.sam_prompt_encoder
    for p in model.parameters():
        p.requires_grad_(False)
    for p in dec.parameters():
        p.requires_grad_(True)

    def forward(d, box):
        f, hw = feats[d["image"]]
        b = torch.tensor([box], dtype=torch.float32, device=dev)
        ub = pred._transforms.transform_boxes(b, normalize=True, orig_hw=hw)
        labels = torch.tensor([[2, 3]], dtype=torch.int, device=dev)
        sparse, dense = enc(points=(ub.reshape(-1, 2, 2), labels), boxes=None, masks=None)
        low, iou, _, _ = dec(image_embeddings=f["image_embed"], image_pe=enc.get_dense_pe(), sparse_prompt_embeddings=sparse,
                             dense_prompt_embeddings=dense, multimask_output=False, repeat_image=False,
                             high_res_features=f["high_res_feats"])
        return low, iou, hw

    @torch.no_grad()
    def evaluate(rows):
        dec.eval()
        ious = []
        for d in rows:
            low, _, hw = forward(d, d["box"])
            m = (pred._transforms.postprocess_masks(low, hw)[0, 0] > 0).cpu().numpy()
            inter, union = (m & d["gt"]).sum(), (m | d["gt"]).sum()
            ious.append(float(inter / union) if union else 0.0)
        return {"mean_iou": round(float(np.mean(ious)), 4), "poor": int(sum(i < POOR_IOU for i in ious)), "n": len(ious)}

    base = {"held_out": evaluate(held), "train": evaluate(train)}
    start = copy.deepcopy(dec.state_dict())
    opt = torch.optim.AdamW([p for p in dec.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-4)
    losses = []
    for step in range(a.steps):
        dec.train()
        d = random.choice(train)
        x0, y0, x1, y1 = d["box"]
        jw, jh = 0.08 * (x1 - x0), 0.08 * (y1 - y0)            # people never draw the same box twice
        h, w = d["gt"].shape
        box = [float(np.clip(x0 + random.uniform(-jw, jw), 0, w)), float(np.clip(y0 + random.uniform(-jh, jh), 0, h)),
               float(np.clip(x1 + random.uniform(-jw, jw), 0, w)), float(np.clip(y1 + random.uniform(-jh, jh), 0, h))]
        low, iou_pred, _ = forward(d, box)
        t = d["t256"][None, None]
        prob = torch.sigmoid(low)
        dice = 1 - (2 * (prob * t).sum() + 1) / (prob.sum() + t.sum() + 1)
        with torch.no_grad():
            real_iou = ((prob > 0.5) & (t > 0.5)).sum() / (((prob > 0.5) | (t > 0.5)).sum() + 1e-6)
        loss = F.binary_cross_entropy_with_logits(low, t) + dice + 0.5 * F.mse_loss(iou_pred.reshape(-1), real_iou.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    cand = {"held_out": evaluate(held), "train": evaluate(train)}
    torch.save(dec.state_dict(), f"{a.out}/decoder.pt")
    better = cand["held_out"]["mean_iou"] >= base["held_out"]["mean_iou"] + 0.01 and cand["held_out"]["poor"] <= base["held_out"]["poor"]
    report = {"original": base, "candidate": cand, "steps": a.steps, "lr": a.lr, "train_outlines": len(train),
              "prompts": f"{sum(d['drawn'] for d in data)} of {len(data)} outlines tested with the box a person or the agent drew",
              "held_out_outlines": len(held), "held_out_runs": man["held"], "loss_start": round(float(np.mean(losses[:20])), 4),
              "loss_end": round(float(np.mean(losses[-20:])), 4), "seconds": round(time.time() - t0, 1), "device": dev,
              "recommend": "switch" if better else "keep the original",
              "rule": "switch only if held-out mean IoU improves by at least 0.01 with no more poor outlines (IoU < 0.75)"}
    del start
    with open(f"{a.out}/report.json", "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
