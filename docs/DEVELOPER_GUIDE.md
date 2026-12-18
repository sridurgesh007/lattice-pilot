# SEM Agent: developer guide

This guide explains how SEM Agent is built, so you can run it, change it and add to it. For how to *use* the console,
see [USER_GUIDE.md](USER_GUIDE.md).

**Contents**

1. [What the system does](#1-what-the-system-does)
2. [Install](#2-install)
3. [Run, test and benchmark](#3-run-test-and-benchmark)
4. [Architecture](#4-architecture)
5. [Folder layout](#5-folder-layout)
6. [The microscope connection](#6-the-microscope-connection)
7. [The measuring pipeline](#7-the-measuring-pipeline)
8. [The database and recorded steps](#8-the-database-and-recorded-steps)
9. [Memory: recipes, episodes, lessons and context](#9-memory-recipes-episodes-lessons-and-context)
10. [The agent](#10-the-agent)
11. [Annotations and regions of interest](#11-annotations-and-regions-of-interest)
12. [SAM 2.1: outlines and fine-tuning](#12-sam-21-outlines-and-fine-tuning)
13. [The console: server and page](#13-the-console-server-and-page)
14. [Configuration and secrets](#14-configuration-and-secrets)
15. [Rules we keep](#15-rules-we-keep)
16. [How to add things](#16-how-to-add-things)
17. [Known limits](#17-known-limits)

---

## 1. What the system does

The organisers run a simulated SEM, the **Virtual SEM**, on their server. A challenge gives a request in words, for
example *"Measure the diameter of the pillars"*, and an unknown sample. The score rewards an answer that is **within
tolerance** and **fast**. A wrong answer scores zero.

SEM Agent takes these steps:

1. **Reads** the request: what quantity (width, diameter, gap, pitch), of which feature, bright or dark.
2. **Prepares** the microscope: detector, beam settings, contrast, focus.
3. **Finds** the structure and zooms until each feature is large enough in the picture.
4. **Measures** on the raw 16-bit picture with sub-pixel edge fitting.
5. **Checks** itself at a second magnification.
6. **Submits only if** the two readings agree and the features span at least 8 pixels.

Everything is recorded as steps in a database. Settings that worked become **recipes**. Each finished run becomes a
short **episode** that similar tasks recall. A person can **annotate** pictures, **outline** objects with SAM 2.1, send
the microscope to a region, and **fine-tune** SAM with accepted outlines.

The AI agent (Claude) uses the **same functions** as the console's buttons, through a fixed set of tools.

---

## 2. Install

You need **Python 3.11** and **git**.

```powershell
cd sem-metrology
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev,twin]"
```

| Extra | Installs |
|---|---|
| `twin` | `semtwin`, the organisers' client for the Virtual SEM |
| `dev` | `pytest` and `anthropic` |
| `agent` | `anthropic` only |

Main dependencies: numpy, scipy, opencv-python-headless, pillow, fastapi, uvicorn, httpx, pycocotools, shapely.
The page uses **no front-end framework**: plain HTML, CSS and JavaScript, about 60 KB in total.

### Optional: SAM 2.1

SAM runs in **its own environment**, so PyTorch never loads into the console. It needs a CUDA build of PyTorch 2.5 or
later. The commands below reuse an existing PyTorch through `--system-site-packages`.

```powershell
<python-with-torch> -m venv --system-site-packages .venv-sam
$env:SAM2_BUILD_CUDA = "0"
.\.venv-sam\Scripts\python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git@<commit>"
mkdir models\sam2
curl.exe -L -o models\sam2\sam2.1_hiera_tiny.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

- Replace `<commit>` with the commit in `.sam2-commit`. Always install from Meta's GitHub repository. **The package
  called `sam2` on PyPI is not published by Meta.**
- The weights file is about 148 MB.
- Without SAM, every outline uses the classical method. Set `SEMAGENT_SAM=off` to force that.

---

## 3. Run, test and benchmark

```powershell
.\.venv\Scripts\python -m semagent.ui.server                  # console on http://127.0.0.1:8780
.\.venv\Scripts\python -m semagent.ui.server --port 8790 --data demo-data
.\.venv\Scripts\python -m pytest                              # 34 tests, about 40 s
.\.venv\Scripts\python -m bench.mockbench --seeds 10           # the method on many stand-in samples
```

- `--data` sets the folder for the database and pictures (default `data/`).
- Without `SEMTWIN_URL` and `SEMTWIN_KEY`, everything runs against the **offline stand-in microscope**.

| Test file | Covers |
|---|---|
| `test_store_and_tracking.py` | Database, step recording, picture saving, number handling |
| `test_memory.py` | Recipe choice and retirement, episodes, lessons, context size |
| `test_agent.py` | The agent's tools and loop with scripted replies, a full scored run |
| `test_console.py` | Server endpoints, live updates, errors never silent |
| `test_annotate.py` | Shapes, revisions, outlines, going to a region, the 8-pixel rule, model versions |

---

## 4. Architecture

```mermaid
flowchart LR
  P(["Person"]) --> UI["Console page<br/>(HTML, CSS, JS)"]
  UI <-->|"HTTP + live events"| S["Console server<br/>FastAPI"]
  S --> WB["Workbench<br/>one set of actions"]
  A["Claude agent<br/>tool loop"] -->|"tools"| WB
  S <--> A
  WB --> R["Measuring pipeline"]
  WB --> AN["Annotations<br/>+ ROI guidance"]
  WB --> M["Memory<br/>recipes · episodes · lessons"]
  AN --> SEG["Segmenter"]
  SEG -->|"JSON over pipes"| SW["SAM 2.1 worker<br/>(own process, GPU)"]
  SEG --> CL["Classical outline"]
  R --> T["Tracked session<br/>records every call"]
  AN --> T
  T --> TW{"Microscope"}
  TW --> MO["Offline stand-in"]
  TW --> RE["Virtual SEM server<br/>(semtwin client)"]
  T --> DB[("SQLite + picture files")]
  M --> DB
  AN --> DB
```

**The central idea:** a person's button and the agent's tool both call the same `Workbench` method. Every instrument
call passes through `TrackedSession`, which records it as a step. So whoever acts, the record is the same.

---

## 5. Folder layout

| Path | Contents |
|---|---|
| `semagent/twin/mock.py` | Offline stand-in microscope with the same calls as the real client |
| `semagent/twin/remote.py` | Connection to the real server, with retries on busy and rate-limit replies |
| `semagent/twin/tracked.py` | `TrackedSession`: records each instrument call as a step and saves pictures |
| `semagent/store/db.py` | SQLite schema and the `Store` class |
| `semagent/store/ids.py` | Sortable IDs such as `run_…`, `stp_…`, `img_…` |
| `semagent/pipeline/spec.py` | Reads the request into a `Spec` (quantity, feature, phase) |
| `semagent/pipeline/imaging.py` | Contrast, sharpness and the focus sweep |
| `semagent/pipeline/edges.py` | Sub-pixel edge fit (error-function model) |
| `semagent/pipeline/measure.py` | Stripe widths, disc diameters, repeat size |
| `semagent/pipeline/runner.py` | `Runner`: prepare, find, measure, check, decide, submit |
| `semagent/memory/recipes.py` | `RecipeBook`: versions, statistics, choice, retirement |
| `semagent/memory/episodes.py` | `Memory`: episodes, recall, lessons |
| `semagent/memory/context.py` | Builds the size-limited summary that Claude reads |
| `semagent/annotate/geometry.py` | Shape checks, COCO RLE masks, overlap, outlines |
| `semagent/annotate/store.py` | `Annotations`: add, revise, accept or reject, COCO export |
| `semagent/annotate/classic.py` | Classical outline (Otsu split) |
| `semagent/annotate/roi.py` | Plan the view of a region, and check the arrival |
| `semagent/sam/client.py` | `SamWorker` and `Segmenter` (SAM, or classical as a fallback) |
| `semagent/sam/worker.py` | SAM 2.1 process: runs in `.venv-sam` |
| `semagent/sam/train.py` | Mask-decoder fine-tuning: runs in `.venv-sam` |
| `semagent/sam/models.py` | `ModelRegistry`: readiness, training jobs, switching versions |
| `semagent/agent/workbench.py` | `Workbench`: every action, for buttons and tools alike |
| `semagent/agent/tools.py` | The agent's tool definitions and `Toolbox` |
| `semagent/agent/loop.py` | The Claude conversation loop |
| `semagent/ui/server.py` | FastAPI server: endpoints, background jobs, security headers |
| `semagent/ui/static/` | `index.html`, `app.js`, `style.css` |
| `bench/mockbench.py` | Many seeded runs on the stand-in, with summary numbers |
| `tests/` | Pytest tests |
| `docs/` | This guide, the user guide and screenshots |

Not in git (see `.gitignore`): `data/`, `models/`, `.venv/`, `.venv-sam/`, keys and local settings.

---

## 6. The microscope connection

`semagent/twin/` gives the rest of the code one interface, whichever microscope is behind it.

| Call | What it does |
|---|---|
| `schema()` | List the controls with their limits |
| `readouts()` / `state()` | Current settings, stage position, budgets |
| `set(**values)` | Change controls, for example `mag`, `focus`, `stageX`, `detector` |
| `act(name)` | Actions such as `pump` or `beamOn` |
| `wait(seconds)` | Let instrument time pass |
| `acquire()` | Take a picture: returns `(image, readouts)` |
| `submit(value=…)` | Submit the answer (scored runs only) |
| `give_up()`, `close()` | End the run or the sandbox |

**Pictures are 1024 × 768, 16-bit.**

- Horizontal field width: `hfw = 0.127 / mag` metres.
- Pixel size: `hfw / 1024`.
- To bring pixel `(u, v)` to the centre: `ΔstageX = −(u − 512) × pixel` and `ΔstageY = −(v − 384) × pixel`.

**The stand-in** (`mock.py`) simulates two challenge samples, MEMS electrodes and metalens pillars, with focus blur,
noise, detector contrast, edge glow, budgets and locked auto functions. It is good for development, but **it is our own
model, not the organisers' simulator.** Settings must be confirmed in the real sandbox.

**`TrackedSession`** wraps either microscope. Each call becomes a step with its input, output, time taken and a short
copy of the state. Pictures are saved as files, never inside a step. Pass `_reason="…"` to say why a call was made; the
console shows it.

---

## 7. The measuring pipeline

`Runner.go()` in `semagent/pipeline/runner.py` runs the phases in order. Each phase writes a step with its reason.

```mermaid
flowchart TD
  A["Read the request → Spec"] --> B["Prepare: vacuum, beam, recipe settings,<br/>survey at 100×, contrast, focus sweep"]
  B --> C["Find: centre the structure, zoom ≤ 8× at a time,<br/>refocus each time"]
  C --> D["Measure on the raw picture"]
  D --> E["Check at 0.6× the magnification"]
  E --> F{"Agree within limit<br/>and ≥ 8 px per feature?"}
  F -->|"yes"| G["Submit (scored run, when asked)"]
  F -->|"no"| H["Report the value, do not submit"]
```

### Reading the request

`read_brief()` finds the **quantity** (width, diameter, gap or pitch), the **feature** ("pillar", "electrode"), the
**phase** (bright, or dark for holes and gaps) and any sizes mentioned. The agent can override it with `set_spec`.

### Finding

The finder looks for a region that stands out in brightness or texture, then zooms in. It trusts a repeating pattern
only when the pattern appears **at least 6 times across the view** and spans **at least 6 pixels**. This stops it from
mistaking the whole patterned area for one feature.

The measuring magnification is the smaller of two limits:

- the magnification at which one feature spans `px_per_feature` pixels (default 120)
- the magnification that still keeps 6 repeats in view

### Measuring

**All measurements use the raw 16-bit picture.** Filters may help to *find* things, but never touch the pixels that are
measured, because smoothing and sharpening move edges.

| Function | Use |
|---|---|
| `stripes()` | Widths of bright or dark stripes. Edges are fitted to the column average with an error-function model. Lines tilted more than 2° are straightened first. |
| `discs()` | Diameters of round features. The radius is found at the half-height level along 64 rays from each centre. |
| `repeat_size()` | The repeat distance, from the strongest peak of the Fourier transform. |

Each result has the median value, its spread, the number of features, and the feature size in pixels.

### Checking

The check measures again at **0.6 × the magnification**. The answer is "sure" only if:

1. the two readings differ by less than `max_disagreement × tolerance` (30% of the tolerance by default), and
2. features span **at least 8 pixels** in both pictures. Below that, two pictures can agree on a wrong number.

---

## 8. The database and recorded steps

One SQLite file (`data/semagent.sqlite`) holds everything. Pictures are PNG files in `data/images/`, named by their
content hash. A picture is stored once and never changed.

| Table | Holds |
|---|---|
| `conversations`, `messages` | Chats. An edited message is a new message that points to the old one. |
| `attachments` | Pictures attached in the chat |
| `runs` | Each run: kind, challenge, sample, request, recipe, outcome, value, time used |
| `steps` | Every action of every run (see below) |
| `images` | Every picture: file, size, pixel size, settings, role (`survey`, `measure`, `roi`, `upload` …) |
| `recipes`, `recipe_outcomes` | Recipe versions and the result of each use |
| `episodes` | One short summary per finished run, for recall |
| `lessons` | Suggested rules and whether a person approved them |
| `annotations` | Boxes, polygons, points and masks on pictures |
| `models` | SAM mask-decoder versions and their test reports |

**Steps are append-only.** A correction is a new step, never an edit. Each step has:

- `seq`: its order within the run
- `actor`: `code`, `agent`, `user` or `instrument`
- `kind` and `name`
- `input`, `output`, `status` (`ok`, `warn` or `error`) and `reason`
- `ms`: time taken
- `image`: a picture ID, when it took one

Numbers that are not finite (NaN, infinity) are stored as `null`, so the browser can always read them.

---

## 9. Memory: recipes, episodes, lessons and context

### Recipes

A recipe is the full set of settings for one kind of task, for example `diameter:pillar`. Its sections are `setup`,
`search`, `focus`, `measure` and `check`.

- **Every use is recorded** with success or failure and time.
- **The book chooses by evidence:**
  `utility = (Wilson lower bound of the success rate) × e^(−time / 300 s)`.
  The Wilson bound is honest about how little a few tries prove.
- **Scored runs count 3 times** as much as sandbox runs. Older results fade with a half-life of 3 days.
- **At most 3 versions stay active.** A version is retired only when it is clearly beaten after at least 2 tries. The
  last version that ever succeeded is never retired.
- **Identical settings are stored once**, matched by fingerprint.
- **`validate()` refuses** unknown or unsafe settings. Only controls the API lists can be used.

### Episodes

When a run finishes, `write_episode()` saves:

- a summary of at most 420 characters
- the failure kind, if any
- the IDs of the steps that support it

`recall()` scores past episodes by:

| Factor | Weight |
|---|---|
| Same task | +3 |
| Same quantity | +1 |
| Same sample | +2 |
| Same failure | +1.5 |
| Shared words | up to +2 |
| Success | +0.5 |

The score then halves for every week of age. The top 3 are returned.

### Lessons

The agent may **propose** a lesson, and must cite the step IDs that show it. **Only a person can approve it.** Each
approved lesson counts the runs it helped and the runs it failed, and is switched off if it starts to hurt.

### Context for Claude

`context.build()` writes what Claude reads about a run, **within a size limit**. It drops detail from the bottom of
this list first:

1. the task, the answer format and the budget left
2. the recipe, in short
3. every recent problem, with its step ID
4. the last steps, word for word
5. approved lessons and recalled episodes
6. older steps, folded into one line per kind of call

Every item carries its ID, so Claude can ask for the full record of any step with the `steps` tool.

---

## 10. The agent

`semagent/agent/loop.py` runs Claude (`claude-opus-5-5`) with our own tool loop:

- streaming, with cached instructions
- effort `medium`, and at most 25 tool rounds per message
- handling for refusals and for replies cut short

Pictures reach Claude only when it asks for one with the `look` tool, or when a person attaches one in the chat.

| Tool | What it does |
|---|---|
| `list_challenges`, `read_challenge` | The track; one challenge's brief, budget, answer format and tolerance |
| `open_sandbox`, `open_challenge` | Start a practice or scored run |
| `set_spec` | Record what to measure |
| `recall` | The recipe to start from, approved lessons and similar past runs |
| `measure` | The whole pipeline, optionally with recipe changes or inside a region (`roi_annotation`) |
| `steps` | Recorded steps, optionally problems only |
| `candidates` | Regions that stand out in a picture |
| `look` | A cropped 8-bit view of a picture, optionally with outlines drawn on it |
| `annotate`, `revise_annotation`, `annotations` | Draw, correct and list shapes. Shapes start as drafts. |
| `decide_annotation` | Accept or reject a shape after looking. Never overrides a person's decision. |
| `segment` | An outline from prompts (SAM, or classical) |
| `go_to_roi` | Centre and zoom on a region, and check the arrival |
| `sam_status`, `request_finetune`, `switch_sam_version` | The outline model's state, training a new version, and switching when its held-out test recommends it |
| `save_reference`, `references` | Keep a box as a taught example for the search, and list them |
| `request_scored_run` | Ask for a scored run. A person must click Approve in the console. |
| `finish` | Close the run record and write the episode |
| `propose_lesson` | Suggest a rule, with evidence. A person approves it. |

Every tool schema is **strict**, and the `Toolbox` checks the arguments exactly. Errors return as text the agent can
act on, never as a crash. **The agent cannot start a scored run, approve lessons or overrule a person's decision.** It may accept
outlines and switch SAM versions within the guards in section 12.

---

## 11. Annotations and regions of interest

### Shapes

| Kind | Geometry (original picture pixels) |
|---|---|
| `box` | `[x, y, width, height]` |
| `polygon` | `[[x, y], …]`, at least 3 corners. Self-crossing outlines are repaired with shapely. |
| `points` | `[[x, y, 1], [x, y, 0], …]`: 1 means include, 0 means exclude |
| `mask` | COCO run-length encoding: `{"size": [h, w], "counts": "…"}` (pycocotools) |

- Each annotation has an **author** (`user`, `agent`, `sam` or `code`) and a **status** (`draft`, `accepted`,
  `rejected` or `replaced`).
- **A revision is a new row** whose `parent` is the old one. Accepting the revision marks the old one `replaced`.
- Every change also writes a step, so annotations are part of the run's history.
- `coco()` exports accepted shapes as one COCO file, which CVAT and Label Studio can read.

### Going to a region (`Workbench.go_to_roi`)

1. **Plan:** compute the stage position that centres the region, and the magnification at which it fills `fill` of the
   view (default 0.6, allowed 0.2–0.9). This uses the stage position and pixel size saved with the source picture.
2. **Move, then zoom** at most 8× at a time, with a focus sweep after each zoom.
3. **Take a picture** and **check the arrival** (`roi.locate`): shrink the new picture to the source pixel size, and
   compare it with the region and its surroundings by normalised correlation.

| Result | Rule |
|---|---|
| `not_confirmed` | Region under 24 px wide in the source, or best match below 0.5 |
| `ambiguous` | Another place matches within 0.08 of the best: a repeating pattern |
| `confirmed` | Anything else |

4. If confirmed but off by more than 3% of the view, **correct once** and check again.
5. **Carry the region** onto the new picture as a box (author `code`).

The region must be on a picture from the run that is open now. Uploaded pictures have no stage position, so they
cannot be navigated to.

### Measuring inside a region

`measure(roi=…)` first goes to the region, then runs the pipeline **without the search phase**:

1. It zooms on the region's centre until features reach `px_per_feature`.
2. It crops each picture to the region, using the offset measured on arrival.
3. It runs the same check and the same 8-pixel rule.

The region decides *where*; the recipe still decides *how closely*.

---

## 12. SAM 2.1: outlines and fine-tuning

### How outlines are made

`Segmenter.segment()` takes a box and/or points:

1. If SAM is installed, it sends the request to the **SAM worker**: a separate process started on first use, talking
   JSON lines over standard input and output.
2. The worker processes each picture once and keeps the last 4, so further clicks on the same picture take tens of
   milliseconds.
3. If SAM is missing or fails, the **classical method** is used instead, and the result says so.

| Picture | What SAM receives |
|---|---|
| 16-bit microscope picture | Stretched to 8 bits by percentiles |
| Colour picture | Kept in colour |

### Fine-tuning

| Rule | Value |
|---|---|
| What trains | Only SAM's **mask decoder**. The picture and prompt encoders stay frozen. |
| Training data | **Accepted** masks and polygons only, accepted by a person or by the agent after looking. Each training run reports how many the agent accepted. |
| Needed before training | 12 accepted outlines from at least 2 runs |
| Test set | The newest run with person-accepted outlines (else the newest run) is held out, never trained on |
| Prompts | The boxes people actually drew (jittered by 8% in training), not perfect boxes |
| Settings | 300 steps, AdamW, learning rate 3e-5; loss = BCE + Dice + 0.5 × quality-score error |
| Advice to switch | Mean held-out IoU improves by at least 0.01, with no more poor outlines (IoU < 0.75) |

`ModelRegistry`:

- `train()` writes a dataset folder and runs `semagent.sam.train` in the SAM environment, in the background.
- `activate(id)` switches to a version; `activate("original")` switches back.
- `activate(id, by="agent")` is refused unless the version's held-out test recommends switching. Switching back to
  `original` is always allowed. The registry never switches by itself.

Versions are saved in `data/models/<id>/`, with `decoder.pt`, `report.json` and `train.log`.

---

## 13. The console: server and page

### Server (`semagent/ui/server.py`)

- **One long job at a time** (open, measure, go to a region, ask Claude). It runs in a background thread, and its
  label shows at the top of the page.
- **Errors are never silent.** A failing job writes an error step, a chat note and the top-of-page message, and
  prints the traceback.
- **Live updates:** `/api/events` sends a number each time something changes. The page then fetches **only what is
  new** (`?after=<seq>` on steps and messages).

| Endpoint | Purpose |
|---|---|
| `GET /api/state` | Busy job, last problem, open run, newest picture, recent activity |
| `GET/POST /api/conversations`, `GET /api/conversations/{id}`, `POST …/{id}/ask` | Chats and messages |
| `POST /api/uploads`, `GET /api/attachments/{id}` | Chat pictures |
| `GET /api/challenges`, `POST /api/open`, `POST /api/measure` | Microscope |
| `GET /api/runs`, `GET /api/runs/{id}/steps` | Runs and steps |
| `GET /api/images/{id}` | A picture as an 8-bit PNG |
| `GET /api/images/{id}/annotations` | Shapes on a picture, with mask outlines |
| `POST /api/pictures`, `POST /api/attachments/{id}/picture` | Open your own picture for annotation |
| `POST /api/annotations`, `…/{id}/revise`, `…/{id}/decide` | Draw, revise, accept or reject |
| `POST /api/segment` | Outline from prompts |
| `POST /api/go_to_roi` | Go to a region |
| `GET /api/coco` | Download accepted shapes |
| `GET /api/models`, `POST /api/models/train`, `POST /api/models/{id}/activate` | SAM versions |
| `GET /api/memory`, `POST /api/lessons/{id}` | Memory, and approving lessons |
| `GET /api/events` | Change notifications |

**Security:**

- The server listens on 127.0.0.1 only and refuses other host names.
- Every POST must carry the header `x-semagent: 1`, so other websites cannot send commands.
- A content security policy allows scripts and styles from the console itself only.
- Pictures are cached by the browser; everything else is `no-store`.

### Page (`semagent/ui/static/`)

- **Plain JavaScript.** Text is always inserted as text, never as HTML.
- **Three themes** (dark, dim, light) and two text sizes, set with CSS variables and saved in the browser.
- **All controls are at least 44 px.** Text colours pass the WCAG AA contrast check in every theme.
- **The annotation window** is an SVG layer over the picture, sized in original picture pixels, so coordinates need no
  conversion. Line style shows the author as well as colour.

---

## 14. Configuration and secrets

| Variable | Purpose |
|---|---|
| `SEMTWIN_URL`, `SEMTWIN_KEY` | Use the organisers' Virtual SEM server instead of the stand-in |
| `ANTHROPIC_API_KEY` (or a `ant auth login` profile) | Enable Claude in the chat |
| `SEMAGENT_SAM=off` | Use only the classical outline method |

**Set keys in your own terminal only.** Never in a file, a commit, a notebook or a chat. Each operator registers once
and keeps their own key.

Server options: `--port` (default 8780) and `--data` (default `data`).

---

## 15. Rules we keep

1. **Filters help to find. They never touch the pixels we measure.**
2. **Submit only when sure:** two magnifications agree, and features span at least 8 px.
3. **SAM finds regions. Edge fitting gives the numbers.**
4. **One set of actions** for buttons and the agent. Every instrument call is a recorded step.
5. **Nothing is edited in place.** Steps are appended; annotations and recipes get new versions.
6. **A person starts scored runs and approves lessons.** The agent may accept outlines and switch SAM versions only
   within guards, and never overrules a person.
7. **Errors are visible:** in the steps, in the chat and at the top of the page.
8. **Keys stay in the terminal environment.**

---

## 16. How to add things

### A new measurement (for example, pitch)

1. Add the function to `pipeline/measure.py`. It must work on the raw picture and return a `Result`.
2. Route the quantity to it in `measure()`, and add its words to `QUANTITIES` in `pipeline/spec.py`.
3. Add a stand-in specimen to `twin/mock.py` with a known answer, and a test that measures it.
4. Run `python -m bench.mockbench` and compare the results before and after.

### A new agent tool

1. Add the action to `Workbench`, so the console can use it too.
2. Add its definition to `TOOLS` in `agent/tools.py`. All properties must be listed as `required`; use `null` for
   optional values.
3. Handle it in `Toolbox._run`.
4. Add a test in `tests/test_agent.py` that calls it through `Toolbox.call`.

### A new console feature

1. Add an endpoint in `ui/server.py`. POST requests are checked by the guard automatically.
2. Add the page part in `index.html`, its code in `app.js` (use the `el()` helper) and its style in `style.css`, using
   the theme variables.
3. Keep buttons at least 44 px tall, and check contrast in all three themes.

### Before you push

```powershell
.\.venv\Scripts\python -m pytest
node --check semagent\ui\static\app.js
git status   # no data/, models/, keys or local settings
```

---

## 17. Known limits

- **The stand-in is our own model.** Results on it do not prove results on the organisers' server. Settings such as
  the default backscatter detector must be confirmed in the real sandbox.
- Measures **widths, gaps and diameters**. Pitch, tilted views and charging samples are not handled yet.
- **Claude** has been tested with scripted replies only, until an API key is set.
- **SAM 3** (text prompts) is not included. SAM 2.1 works from clicks and boxes.
- **Fine-tuning** has been tested on stand-in pictures only.
- The Steps tab shows the run that is open now. Past runs are listed in the Runs tab, but their steps cannot be opened
  there yet.
