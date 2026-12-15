"""The console's side of segmentation: SAM 2.1 in a separate process when it is installed, the classical method otherwise.

The worker starts on first use and stays up. Requests are one at a time. If SAM is missing or fails, the answer says so
and the classical method is used, so a person or the agent always gets a mask or a clear reason.
"""
from __future__ import annotations

import base64
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

from ..annotate import classic

ROOT = Path(__file__).resolve().parents[2]
SAM_PY = ROOT / (".venv-sam/Scripts/python.exe" if os.name == "nt" else ".venv-sam/bin/python")
CKPT = ROOT / "models/sam2/sam2.1_hiera_tiny.pt"
MODEL_NAME = "sam2.1-hiera-tiny"


class SamWorker:
    def __init__(self, python: Path = SAM_PY, ckpt: Path = CKPT, log: Path | None = None):
        self.python, self.ckpt = Path(python), Path(ckpt)
        self.log = log or ROOT / "data" / "sam-worker.log"
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.info: dict = {}
        self.decoder: str | None = None

    def installed(self) -> bool:
        return os.environ.get("SEMAGENT_SAM", "on") != "off" and self.python.exists() and self.ckpt.exists()

    def _start(self, decoder: str | None):
        self.log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [str(self.python), "-u", "-m", "semagent.sam.worker", "--ckpt", str(self.ckpt)]
        if decoder:
            cmd += ["--decoder", decoder]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(self.log, "ab"),
                                     text=True, encoding="utf-8", bufsize=1, creationflags=flags)
        self.lines = queue.Queue()

        def pump(p, q):
            for line in p.stdout:
                q.put(line)
            q.put(None)
        threading.Thread(target=pump, args=(self.proc, self.lines), daemon=True).start()
        self.info = self._read(120)
        self.decoder = self.info.get("decoder")

    def _read(self, timeout: float) -> dict:
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            self.stop()
            raise TimeoutError("SAM did not answer in time")
        if line is None:
            self.proc = None
            raise RuntimeError(f"SAM stopped; see {self.log}")
        return json.loads(line)

    def call(self, req: dict, timeout: float = 90, decoder: str | None = None) -> dict:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start(decoder)
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            out = self._read(timeout)
        if not out.get("ok"):
            raise RuntimeError(out.get("error", "SAM failed"))
        return out

    def use_decoder(self, path: str | None) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.call({"op": "decoder", "path": path})
        self.decoder = path

    def stop(self):
        p, self.proc = self.proc, None
        if p and p.poll() is None:
            try:
                p.stdin.write('{"op": "quit"}\n')
                p.stdin.flush()
                p.wait(5)
            except Exception:
                p.kill()


def unpack(m: dict) -> np.ndarray:
    h, w = m["shape"]
    return np.unpackbits(np.frombuffer(base64.b64decode(m["bits"]), np.uint8))[: h * w].reshape(h, w).astype(bool)


class Segmenter:
    """One call for a mask from prompts. Says which method made it and why."""

    def __init__(self, worker: SamWorker | None = None):
        self.worker = worker or SamWorker()
        self.decoder_path: str | None = None          # set by the model registry when a fine-tuned decoder is active
        self.decoder_name: str = MODEL_NAME

    def status(self) -> dict:
        return {"sam_installed": self.worker.installed(), "running": self.worker.proc is not None,
                "model": self.decoder_name if self.worker.installed() else classic.NAME, "device": self.worker.info.get("device")}

    def segment(self, img: np.ndarray, path: str, key: str, box: list[float] | None, pts: list[list[float]] | None,
                prefer: str = "sam") -> dict:
        """box is [x, y, w, h]; pts are [[x, y, 1|0], ...]. Returns mask, score, model, note."""
        note = ""
        if prefer == "sam" and self.worker.installed():
            try:
                if self.worker.decoder != self.decoder_path:
                    self.worker.use_decoder(self.decoder_path)
                out = self.worker.call({"op": "segment", "image": path, "key": key,
                                        "box": [box[0], box[1], box[0] + box[2], box[1] + box[3]] if box else None,
                                        "points": [[p[0], p[1]] for p in pts] if pts else None,
                                        "labels": [int(p[2]) for p in pts] if pts else None,
                                        "multimask": not box and len(pts or []) == 1}, decoder=self.decoder_path)
                best = out["masks"][0]
                return {"mask": unpack(best), "score": round(best["score"], 3), "model": self.decoder_name,
                        "ms": out["ms"], "note": "picture reused" if not out["embedded"] else "picture processed"}
            except Exception as e:
                note = f"SAM failed ({type(e).__name__}: {e}); used the classical method instead. "
        elif prefer == "sam":
            note = "SAM is not installed here; used the classical method. "
        got = classic.segment(img, box, pts)
        if got is None:
            raise ValueError(note + "no clear bright/dark split inside the prompt; draw a tighter box or add points")
        return {"mask": got[0], "score": got[1], "model": classic.NAME, "ms": None, "note": note + "contrast split by Otsu"}
