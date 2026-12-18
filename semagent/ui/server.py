"""The console: chat with Claude, attach pictures, follow every step, and manage memory.

    python -m semagent.ui.server        then open http://127.0.0.1:8780
Uses the real server when SEMTWIN_URL and SEMTWIN_KEY are set, otherwise the offline stand-in.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import atexit
import json
from ..store.db import _finite
import os
import re
import threading
import traceback
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..agent.loop import Agent
from ..agent.tools import Toolbox
from ..agent.workbench import Workbench
from ..twin.tracked import Stopped
from ..store.db import Store
from ..twin.mock import MockClient
from ..twin.remote import connect

STATIC = Path(__file__).parent / "static"
CACHEABLE = re.compile(r"/api/(images|attachments)/[a-z]{3}_[0-9a-z]+")      # the pictures themselves, never their annotations
MEDIA = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".tif": "image/png", ".tiff": "image/png"}


class Console:
    def __init__(self, store: Store, client=None, claude_factory=None):
        self.store, self.seq, self.busy, self.problem = store, 0, None, None
        self.client = client or MockClient()
        self.live = not isinstance(self.client, MockClient)
        self.bench = Workbench(self.client, store, self._event)
        self.box = Toolbox(self.bench)
        self._claude_factory, self._agents = claude_factory, {}
        self._job = threading.Lock()
        self.activity: list[dict] = []
        store.on_change = self.changed

    def changed(self):
        self.seq += 1

    def _event(self, kind, data):
        if kind in ("tool", "tool_result", "assistant_text", "thinking", "run", "measured", "finished"):
            self.activity.append({"kind": kind, "data": data})
            self.activity = self.activity[-200:]
        self.changed()

    def start(self, label: str, work):
        self.problem = None
        if not self._job.acquire(blocking=False):
            raise HTTPException(409, "Something is already running. Wait for it to finish.")
        self.busy = label
        self.bench.stop.clear()
        self.changed()

        def go():
            try:
                work()
            except Stopped:
                self.problem = f"{label}: stopped by you"
                if self.bench.conversation:
                    self.store.message(self.bench.conversation, "system", "Stopped. Nothing more was sent to the microscope.")
            except Exception as e:
                # Never lose an error: the run, the header and the server log all get it.
                text = f"{label} failed: {type(e).__name__}: {getattr(e, 'detail', '') or e}"
                self.problem = text
                traceback.print_exc()
                if self.bench.run:
                    self.store.add_step(self.bench.run, "code", "error", "console", {"job": label}, {"error": str(e)}, "error", text)
                if self.bench.conversation:
                    self.store.message(self.bench.conversation, "system", text)
            finally:
                self.busy = None
                self._job.release()
                self.changed()
        threading.Thread(target=go, daemon=True).start()

    def ask(self, conversation: str, text: str, attachments: list[str], edited_from: str | None):
        self.bench.conversation = conversation
        self.store.message(conversation, "user", text, attachments, edited_from, self.bench.run)
        self.changed()
        if self._claude_factory is None:
            self.store.message(conversation, "system", "Claude is not connected on this computer. "
                               "Set the API key in your own terminal, then restart the console. The buttons still work.")
            return
        agent = self._agents.get(conversation)
        if agent is None:
            agent = self._agents[conversation] = Agent(self._claude_factory(), self.box, self._event)
            # A new agent (after a restart or an error) must not lose what was already said in this chat.
            earlier = self.store.rows("SELECT role, text FROM messages WHERE conversation=? ORDER BY seq", conversation)[:-1]
            earlier = [m for m in earlier if m["role"] in ("user", "assistant")][-20:]
            if earlier:
                lines = "\n".join(f"[{'person' if m['role'] == 'user' else 'you'}] {m['text'][:1500]}" for m in earlier)
                text = ("Earlier in this chat (restored after a restart or error; your tool results from then are in "
                        "the run records, see review):\n" + lines + "\n\nNew message from the person:\n" + text)
        images = []
        for a in attachments:
            row = self.store.one("SELECT path, mime FROM attachments WHERE id=?", a)
            data = Path(row["path"]).read_bytes()
            if row["mime"] not in ("image/png", "image/jpeg"):
                ok, png = cv2.imencode(".png", cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED))
                data = png.tobytes()
            images.append(("image/png" if row["mime"] not in ("image/jpeg",) else "image/jpeg", base64.b64encode(data).decode()))
        try:
            out = agent.say(text, images)
        except Exception as e:
            self._agents.pop(conversation, None)       # a half-finished exchange cannot be resumed safely
            msg = str(e)
            if "authentication" in msg.lower() or "api_key" in msg.lower():
                self.store.message(conversation, "system", "Claude is not signed in on this computer. The buttons still work.")
                return
            raise
        self.store.message(conversation, "assistant", out["text"] or f"(stopped: {out['stopped']})", run=self.bench.run)


class NewConversation(BaseModel):
    title: str = Field("New chat", max_length=120)


class Ask(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    attachments: list[str] = Field(default_factory=list, max_length=6)
    edited_from: str | None = None


class Upload(BaseModel):
    name: str = Field(max_length=120)
    data_base64: str = Field(max_length=22_000_000)
    caption: str = Field("", max_length=500)


class Open(BaseModel):
    kind: str = Field(pattern="^(sandbox|scored)$")
    challenge_id: str | None = None
    specimen: str | None = None
    seed: int = Field(7, ge=1, le=999999)
    brief: str = Field("", max_length=2000)


class Measure(BaseModel):
    submit: bool = False
    changes: dict | None = None
    roi: str | None = None


class Draw(BaseModel):
    image: str
    kind: str = Field(pattern="^(box|polygon|points)$")
    geometry: list
    label: str = Field("", max_length=80)
    note: str = Field("", max_length=500)


class Picture(BaseModel):
    name: str = Field(max_length=120)
    data_base64: str = Field(max_length=22_000_000)


class Revise(BaseModel):
    geometry: list
    note: str = Field("", max_length=500)


class Judge(BaseModel):
    accept: bool


class Segment(BaseModel):
    image: str
    prompts: list[str] = Field(min_length=1, max_length=20)
    label: str = Field("", max_length=80)
    method: str = Field("sam", pattern="^(sam|classic)$")


class GoTo(BaseModel):
    annotation: str
    fill: float = Field(0.6, ge=0.2, le=0.9)


class Train(BaseModel):
    reason: str = Field("requested from the console", max_length=300)
    steps: int = Field(300, ge=20, le=3000)


class Decide(BaseModel):
    approve: bool


class SaveRef(BaseModel):
    annotation: str
    quantity: str | None = Field(None, pattern="^(width|diameter|pitch|gap)$")
    feature: str | None = Field(None, max_length=80)
    note: str = Field("", max_length=300)


class RefStatus(BaseModel):
    status: str = Field(pattern="^(approved|trial|retired)$")


def make_app(c: Console, allowed: set[str]) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.headers.get("host") not in allowed:
            return JSONResponse({"detail": "Open the console on this computer."}, 403)
        if request.method != "GET" and request.headers.get("x-semagent") != "1":
            return JSONResponse({"detail": "Use the console page."}, 403)
        r = await call_next(request)
        # Pictures never change once stored (their ID names them), so the browser may keep them.
        cacheable = CACHEABLE.fullmatch(request.url.path) is not None and r.status_code == 200
        r.headers["Cache-Control"] = "private, max-age=86400, immutable" if cacheable else "no-store"
        r.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'"
        return r

    for url, name in (("/", "index.html"), ("/app.js", "app.js"), ("/style.css", "style.css")):
        app.get(url)(lambda name=name: FileResponse(STATIC / name))

    @app.get("/api/state")
    def state():
        b = c.bench
        latest = c.store.one("SELECT id FROM images WHERE run=? ORDER BY created DESC LIMIT 1", b.run) if b.run else None
        return {"seq": c.seq, "busy": c.busy, "problem": c.problem, "live": c.live, "claude": c._claude_factory is not None, "run": b.run,
                "latest_image": latest["id"] if latest else None, "pending": b.pending,
                "conversation": b.conversation, "activity": _finite(c.activity[-40:])}

    @app.get("/api/conversations")
    def conversations():
        return c.store.rows("SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation=c.id) AS n, "
                            "(SELECT COUNT(DISTINCT run) FROM messages m WHERE m.conversation=c.id AND run IS NOT NULL) AS runs, "
                            "COALESCE((SELECT MAX(created) FROM messages m WHERE m.conversation=c.id), c.created) AS last "
                            "FROM conversations c ORDER BY last DESC")

    @app.post("/api/conversations")
    def new_conversation(n: NewConversation):
        cid = c.store.conversation(n.title)
        c.bench.conversation = cid
        c.changed()
        return {"id": cid}

    @app.get("/api/conversations/{cid}")
    def messages(cid: str, after: int = 0):
        rows = c.store.rows("SELECT * FROM messages WHERE conversation=? AND seq>? ORDER BY seq", cid, after)
        for r in rows:
            r["attachments"] = [c.store.one("SELECT id, name, caption FROM attachments WHERE id=?", a) for a in json.loads(r["attachments"])]
        return rows

    @app.post("/api/conversations/{cid}/ask")
    def ask(cid: str, a: Ask):
        if not c.store.one("SELECT 1 FROM conversations WHERE id=?", cid):
            raise HTTPException(404, "No such chat.")
        for att in a.attachments:
            if not c.store.one("SELECT 1 FROM attachments WHERE id=? AND message IS NULL", att):
                raise HTTPException(422, "An attachment is missing or already used.")
        c.start("Claude is working", lambda: c.ask(cid, a.text, a.attachments, a.edited_from))

    @app.post("/api/uploads")
    def upload(u: Upload):
        try:
            data = base64.b64decode(u.data_base64, validate=True)
            aid = c.store.attach(data, u.name, MEDIA.get(Path(u.name).suffix.lower(), "image/png"), u.caption)
        except (ValueError, base64.binascii.Error) as e:
            raise HTTPException(422, str(e))
        return {"id": aid}

    @app.get("/api/attachments/{aid}")
    def attachment(aid: str, size: int = 480):
        row = c.store.one("SELECT path FROM attachments WHERE id=?", aid)
        if not row:
            raise HTTPException(404, "No such attachment.")
        return Response(_view(cv2.imread(row["path"], cv2.IMREAD_UNCHANGED), max(64, min(size, 2048))), media_type="image/png")

    @app.get("/api/challenges")
    def challenges():
        return c.bench.challenges()

    @app.post("/api/open")
    def open_run(o: Open):
        def work():
            if o.kind == "scored":
                c.bench.open_challenge(o.challenge_id)
            else:
                c.bench.open_sandbox(o.specimen or "mems", o.seed, o.brief or "measure the width of the electrodes")
            c.bench.spec = None
        c.start("Opening the microscope", work)

    @app.post("/api/measure")
    def measure(m: Measure):
        if not c.bench.run:
            raise HTTPException(409, "Open a sandbox or a challenge first.")
        c.start("Measuring", lambda: c.bench.measure(m.changes, m.submit, "started from the console", auto_finish=True,
                                                     roi=m.roi, actor="user"))

    # ---- annotations, regions of interest and SAM ----
    def shape_error(e: Exception):
        raise HTTPException(422, str(e))

    @app.get("/api/images/{iid}/annotations")
    def annotations(iid: str, all: bool = False):
        row = c.store.one("SELECT id, width, height, pixel, role, run FROM images WHERE id=?", iid)
        if not row:
            raise HTTPException(404, "No such picture.")
        out = []
        for a in c.bench.ann.on(iid, include_rejected=all):
            d = {k: a[k] for k in ("id", "kind", "label", "author", "status", "version", "parent", "bbox", "note", "area")}
            d["geometry"] = a["geometry"] if a["kind"] != "mask" else None
            d["outline"] = c.bench.ann.outline(a)
            d["source"] = {k: (a["source"] or {}).get(k) for k in ("model", "score", "from", "arrival")}
            out.append(d)
        return {"image": row, "annotations": out}

    @app.post("/api/pictures")
    def picture(p: Picture):
        try:
            data = base64.b64decode(p.data_base64, validate=True)
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            return {"image": c.bench.add_picture(img, p.name)}
        except (ValueError, base64.binascii.Error) as e:
            shape_error(e)

    @app.post("/api/attachments/{aid}/picture")
    def attachment_picture(aid: str):
        row = c.store.one("SELECT path, name FROM attachments WHERE id=?", aid)
        if not row:
            raise HTTPException(404, "No such attachment.")
        try:
            return {"image": c.bench.add_picture(cv2.imread(row["path"], cv2.IMREAD_UNCHANGED), row["name"] or "attachment")}
        except ValueError as e:
            shape_error(e)

    @app.post("/api/annotations")
    def draw(d: Draw):
        try:
            return c.bench.annotate(d.image, d.kind, d.geometry, d.label, d.note or f"drawn by a person", author="user")
        except ValueError as e:
            shape_error(e)

    @app.post("/api/annotations/{aid}/revise")
    def revise(aid: str, r: Revise):
        try:
            return c.bench.revise(aid, r.geometry, r.note or "corrected by a person", author="user")
        except ValueError as e:
            shape_error(e)

    @app.post("/api/annotations/{aid}/decide")
    def judge(aid: str, j: Judge):
        try:
            return c.bench.decide(aid, j.accept, "", by="user")
        except ValueError as e:
            shape_error(e)

    @app.post("/api/segment")
    def segment(s: Segment):
        try:
            return c.bench.segment(s.image, s.prompts, s.label, author="user", prefer=s.method)
        except ValueError as e:
            shape_error(e)

    @app.post("/api/go_to_roi")
    def go_to(g: GoTo):
        if not c.bench.run:
            raise HTTPException(409, "Open a sandbox or a challenge first.")
        c.start("Going to the region", lambda: c.bench.go_to_roi(g.annotation, g.fill, "a person asked to go there", "user"))

    @app.post("/api/references")
    def save_ref(r: SaveRef):
        try:
            out = c.bench.save_reference(r.annotation, r.quantity, r.feature, r.note or "saved by a person", author="user")
        except ValueError as e:
            shape_error(e)
        c.changed()
        return out

    @app.get("/api/references")
    def refs():
        return c.bench.references()

    @app.get("/api/references/{rid}/image")
    def ref_image(rid: str, size: int = 320):
        try:
            r = c.bench.refs.get(rid)
        except ValueError:
            raise HTTPException(404, "No such reference.")
        return Response(_view(cv2.imread(r["path"], cv2.IMREAD_UNCHANGED), max(64, min(size, 1024))), media_type="image/png")

    @app.post("/api/references/{rid}")
    def ref_status(rid: str, r: RefStatus):
        try:
            out = c.bench.refs.set_status(rid, r.status)
        except ValueError as e:
            raise HTTPException(404, str(e))
        c.changed()
        return out

    @app.post("/api/approvals/{aid}")
    def approve(aid: str, d: Decide):
        p = c.bench.pending
        if not p or p["id"] != aid:
            raise HTTPException(409, "That request is no longer waiting.")
        c.start("Starting the scored run" if d.approve else "Declining", lambda: c.bench.decide_challenge(aid, d.approve))

    @app.get("/api/instrument")
    def instrument():
        """The open session's controls (with ranges), actions and readouts, as the server reports them."""
        s = c.bench.session
        if s is None:
            raise HTTPException(409, "Open a sandbox or a challenge first.")
        return {"schema": s.s.schema(), "values": s.get(), "readouts": s.readouts()}

    @app.post("/api/instrument")
    def instrument_do(d: dict):
        """Direct control, recorded as steps: {"set": {...}}, {"act": name}, {"wait": s}, {"acquire": role}."""
        s = c.bench.session
        if s is None:
            raise HTTPException(409, "Open a sandbox or a challenge first.")
        out = {}
        try:
            if d.get("set"):
                s.set(**d["set"], _reason=d.get("reason", "set from the console"))
            if d.get("act"):
                s.act(d["act"], _reason=d.get("reason", "action from the console"))
            if d.get("wait"):
                s.wait(float(d["wait"]), _reason="wait")
            if d.get("acquire"):
                s.acquire(d["acquire"], _reason=d.get("reason", "picture from the console"))
                out["image"] = s.last_image
        except Exception as e:
            raise HTTPException(422, f"{type(e).__name__}: {getattr(e, 'detail', '') or e}")
        c.changed()
        out["readouts"] = s.readouts()
        return out

    status_cache = {"t": 0.0, "v": None}

    @app.get("/api/server_status")
    def server_status():
        """The organisers' public load figures (pages free of total), refreshed at most every 5 s."""
        import time as _t
        url = os.environ.get("SEMTWIN_URL")
        if not url:
            return {"live": False}
        if _t.time() - status_cache["t"] > 5:
            try:
                import httpx
                status_cache["v"] = httpx.get(url.rstrip("/") + "/v1/status", timeout=5).json()
            except Exception as e:
                status_cache["v"] = {"error": type(e).__name__}
            status_cache["t"] = _t.time()
        return {"live": True, **(status_cache["v"] or {})}

    @app.post("/api/tool")
    def run_tool(d: dict):
        """Call one of the agent's tools exactly as Claude does (same Toolbox, same checks, same records), for an agent
        that is not the console's own Claude, e.g. a developer driving the framework by hand. Runs as a console job."""
        name, args = d.get("name"), d.get("input") or {}
        result = {}

        def work():
            answer, png = c.box.call(name, args)
            result["answer"], result["image"] = answer, bool(png)
            c.activity.append({"kind": "tool", "data": {"name": name, "input": args}})
            c.activity.append({"kind": "tool_result", "data": {"name": name, "answer": answer}})
        if not c._job.acquire(blocking=False):
            raise HTTPException(409, "Something is already running. Wait for it to finish.")
        c._job.release()
        c.start(f"External agent: {name}", work)
        while c.busy:
            import time as _t
            _t.sleep(0.2)
        return result

    @app.post("/api/stop")
    def stop():
        """Stop the running job after the current instrument call. The agent stops before its next step."""
        c.bench.stop.set()
        c.changed()
        return {"stopping": bool(c.busy)}

    @app.get("/api/sessions")
    def my_sessions():
        """This operator's open sessions on the server (sandboxes and runs), to find a stuck one."""
        if not hasattr(c.client, "sessions"):
            return []
        return [{"id": x.id, "challenge": x.challenge} for x in c.client.sessions()]

    @app.post("/api/sessions/close_sandboxes")
    def close_sandboxes():
        """Close this operator's sandboxes (never a scored run), e.g. one left stuck after a server failure."""
        closed, failed = [], []
        for x in (c.client.sessions() if hasattr(c.client, "sessions") else []):
            if x.challenge:
                continue
            try:
                x.close()
                closed.append(x.id)
            except Exception as e:
                failed.append({"id": x.id, "error": f"{type(e).__name__}: {e}"})
        if c.bench.session is not None and c.bench.session.challenge is None:
            c.bench.session = None
        return {"closed": closed, "failed": failed}

    @app.post("/api/sessions/submit_open")
    def submit_open(body: dict):
        """Answer a scored run that is already open (e.g. left from an earlier program run). Needs the challenge id,
        the value in SI units and confirm == "submit <challenge>", so it cannot fire by accident. One attempt."""
        ch, value = body.get("challenge"), body.get("value")
        if body.get("confirm") != f"submit {ch}" or not isinstance(value, (int, float)):
            raise HTTPException(400, 'needs challenge, a numeric value and confirm "submit <challenge>"')
        open_ = [x for x in c.client.sessions() if x.challenge == ch]
        if not open_:
            raise HTTPException(404, f"no open scored run for {ch}")
        verdict = open_[0].submit(value=float(value))
        c.store.add_step(c.bench.run, "user", "submit", "submit_open", {"challenge": ch, "value": value}, verdict, "ok",
                         "answer to an open scored run, approved by the person") if c.bench.run else None
        return verdict

    @app.get("/api/cards")
    def cards():
        """Every challenge's workflow card: latest version and status, with its last trials."""
        L = c.bench.ledger
        out = []
        for row in L.challenges():
            card = L.card(row["challenge"])
            ts = L.trials(row["challenge"], 5)
            out.append({"challenge": row["challenge"], "version": row["version"], "status": card.get("status"),
                        "quantity": card["spec"].get("quantity"), "feature": card["spec"].get("feature"),
                        "trials": [{"mode": t["mode"], "value": t["value"], "confident": bool(t["confident"]),
                                    "correct": t["correct"], "cause": t["cause"], "our_side_s": t["our_side_s"]} for t in ts]})
        return out

    @app.get("/api/cards/{challenge}")
    def card(challenge: str):
        return c.bench.ledger.summary(challenge)

    @app.post("/api/restart")
    def restart():
        """Reload the code without asking for keys again: the start script runs the console again when it exits with 3.
        Refused while a job runs or during a scored run."""
        if c.busy:
            raise HTTPException(409, "Wait for the current job to finish.")
        if c.bench.session is not None and c.bench.session.challenge is not None:
            try:                                   # a scored run that the server has already ended does not block
                st = c.bench.session.state()
                run = st.get("run") or {}
                status = run.get("status", "open")
                used = run.get("budget_used") or st.get("budget_used") or {}
                lim = run.get("budget") or st.get("budget") or {}
                if status == "open" and lim and used and (
                        (lim.get("actions") and used.get("actions", 0) >= lim["actions"] - 6)
                        or (lim.get("time") and used.get("time", 0) >= lim["time"])):
                    status = "spent"               # out of writes or time: it can never give an answer
            except Exception:
                status = "closed"
            if status == "open":
                raise HTTPException(409, "A scored run is open: finish it before restarting.")
        threading.Timer(0.5, lambda: os._exit(3)).start()
        return {"restarting": True}

    @app.get("/api/coco")
    def coco():
        return Response(json.dumps(c.bench.ann.coco()), media_type="application/json",
                        headers={"Content-Disposition": 'attachment; filename="semagent-accepted-coco.json"'})

    @app.get("/api/models")
    def models():
        return c.bench.models.status()

    @app.post("/api/models/train")
    def train(t: Train):
        try:
            return c.bench.models.train(t.reason, t.steps)
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/models/{mid}/activate")
    def activate(mid: str):
        try:
            return c.bench.models.activate(mid)
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/runs")
    def runs():
        return c.store.rows("SELECT id, kind, challenge, specimen, brief, status, outcome, value, score, time_used, started, failure, "
                            "(SELECT COUNT(*) FROM steps s WHERE s.run=r.id) AS steps, "
                            "(SELECT COUNT(*) FROM steps s WHERE s.run=r.id AND s.status!='ok') AS problems "
                            "FROM runs r ORDER BY started DESC LIMIT 100")

    @app.get("/api/runs/{rid}/steps")
    def run_steps(rid: str, problems: bool = False, after: int = 0):
        return c.store.steps(rid, problems, after)

    @app.get("/api/images/{iid}")
    def image(iid: str, size: int = 640):
        row = c.store.one("SELECT path FROM images WHERE id=?", iid)
        if not row:
            raise HTTPException(404, "No such picture.")
        return Response(_view(cv2.imread(row["path"], cv2.IMREAD_UNCHANGED), max(64, min(size, 1024))), media_type="image/png")

    @app.get("/api/memory")
    def memory():
        recipes = c.store.rows("SELECT id, key, version, status, origin, created, body FROM recipes ORDER BY key, version DESC")
        for r in recipes:
            r["stats"] = c.bench.book.stats(r["id"])
            r["body"] = json.loads(r["body"])
        return {"recipes": recipes,
                "episodes": c.store.rows("SELECT id, run, key, specimen, outcome, failure, summary, uses, created FROM episodes ORDER BY created DESC LIMIT 50"),
                "lessons": c.store.rows("SELECT * FROM lessons ORDER BY created DESC")}

    @app.post("/api/lessons/{lid}")
    def decide(lid: str, d: Decide):
        c.bench.memory.decide_lesson(lid, d.approve)
        c.changed()

    @app.get("/api/events")
    async def events(request: Request):
        async def stream():
            seen = -1
            while not await request.is_disconnected():
                if c.seq != seen:
                    seen = c.seq
                    yield f"data: {seen}\n\n"
                await asyncio.sleep(0.2)
        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def _view(img: np.ndarray, size: int) -> bytes:
    """An 8-bit PNG at most `size` wide. Ordinary 8-bit colour pictures (screenshots, photos) keep their colours;
    microscope pictures are stretched from their full range."""
    if img.dtype == np.uint8 and img.ndim == 3:
        k = max(1.0, max(img.shape[:2]) / size)
        if k > 1:
            img = cv2.resize(img, (int(img.shape[1] / k), int(img.shape[0] / k)), interpolation=cv2.INTER_AREA)
        return cv2.imencode(".png", img)[1].tobytes()
    a = img.astype(np.float32)
    if a.ndim == 3:
        a = a.mean(2)
    lo, hi = np.percentile(a, (0.5, 99.5))
    v = np.clip((a - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    k = max(1.0, max(v.shape) / size)
    if k > 1:
        v = cv2.resize(v, (int(v.shape[1] / k), int(v.shape[0] / k)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".png", v)[1].tobytes()


def main():
    import uvicorn
    a = argparse.ArgumentParser()
    a.add_argument("--port", type=int, default=8780)
    a.add_argument("--data", default="data")
    o = a.parse_args()
    factory = None
    try:
        import anthropic
        if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_PROFILE"):
            factory = anthropic.Anthropic
    except ImportError:
        pass
    console = Console(Store(o.data), connect(), factory)
    console.bench.claude_factory = factory          # the eyes inside compiled card runs
    atexit.register(console.bench.seg.worker.stop)
    print(f"Open http://127.0.0.1:{o.port}  ({'real server' if console.live else 'offline stand-in'}, "
          f"Claude {'connected' if factory else 'not connected'})", flush=True)
    uvicorn.run(make_app(console, {f"127.0.0.1:{o.port}", f"localhost:{o.port}"}), host="127.0.0.1", port=o.port, log_level="warning")


if __name__ == "__main__":
    main()
