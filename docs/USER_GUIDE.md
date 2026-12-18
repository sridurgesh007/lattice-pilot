# SEM Agent: user guide

SEM Agent operates a scanning electron microscope (SEM) for you. You ask for a measurement, such as *"Measure the
diameter of the pillars"*. It sets up the microscope, finds the structure, focuses, measures, and checks its own answer
at a second magnification before it reports. Every step it takes is recorded, so you can see what it did and why.

This guide shows how to use the console, the web page where all of this happens.

**Contents**

1. [Start the console](#1-start-the-console)
2. [The screen at a glance](#2-the-screen-at-a-glance)
3. [Run a measurement](#3-run-a-measurement)
4. [Follow the steps](#4-follow-the-steps)
5. [Runs and memory](#5-runs-and-memory)
6. [Annotate a picture](#6-annotate-a-picture)
7. [Outline with SAM](#7-outline-with-sam)
8. [Go to a region and measure there](#8-go-to-a-region-and-measure-there)
9. [Annotate your own picture](#9-annotate-your-own-picture)
10. [Chat](#10-chat)
11. [Improve SAM with your outlines](#11-improve-sam-with-your-outlines)
12. [Comfort settings](#12-comfort-settings)
13. [Keyboard shortcuts](#13-keyboard-shortcuts)
14. [When something goes wrong](#14-when-something-goes-wrong)
15. [Autonomous scored workflow & real Virtual SEM showcase](#15-autonomous-scored-workflow--real-virtual-sem-showcase)

---

## 1. Start the console

You need the project installed once (see [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md#2-install)). Then, in PowerShell:

```powershell
cd sem-metrology
.\.venv\Scripts\python -m semagent.ui.server
```

It prints `Open http://127.0.0.1:8780`. Open that address in Chrome, Edge or Firefox.

**Keep that terminal window open.** Closing it stops the console.

The line at the top of the page tells you what the console is connected to:

| Text | Meaning |
|---|---|
| **Offline stand-in microscope** | A simulated microscope on your own computer. Good for learning and testing. |
| **Real Virtual SEM server** | The organisers' microscope server. Needs a key (see section 14). |
| **Claude connected / not connected** | Whether the AI assistant can answer in the chat. All buttons work without it. |

---

## 2. The screen at a glance

![The console when it starts](images/01-start.jpg)

The page has three columns.

| Column | What is in it |
|---|---|
| **Left** | Your chats, the **Microscope** controls, and **Tools** for annotating pictures. |
| **Middle** | The chat with the AI assistant. |
| **Right** | Three tabs: **Steps** (everything the microscope did), **Runs** (past measurements) and **Memory** (what the system has learned). |

When nothing has run yet, the Steps tab shows a short "How to start" list.

On a narrow window the three columns become one, and you scroll down the page to reach everything.

---

## 3. Run a measurement

A **run** is one session on the microscope. There are two kinds:

| Kind | Use it for | Scored? |
|---|---|---|
| **Practice sandbox** | Trying things on any sample. Nothing counts. | No |
| **Scored run** | A challenge. The clock starts at once, and a wrong answer scores zero. | Yes |

**Always practise in the sandbox first.**

### Practice sandbox

1. In the left column, under **Practice sandbox**, choose a **Specimen** (for example `optics`).
2. Set a **Seed**. Each seed is a different copy of the same kind of sample.
3. Type the **Request**, for example `Measure the diameter of the pillars.`
4. Click **Open sandbox**.
5. Click **Measure now (no submit)**.

The steps appear on the right while the microscope works. A pillar measurement takes about 10 seconds on the stand-in.

### Scored run

1. Choose the challenge in the list under **Microscope**.
2. Click **Start scored run** and confirm. The clock starts now.
3. Click **Measure and submit** and confirm.

**It submits only when it is sure:** two magnifications must agree, and each feature must be at least 8 pixels wide in
the picture. Otherwise it reports its value without submitting, so you can look at the problem first.

---

## 4. Follow the steps

![The steps of a measurement](images/02-steps.jpg)

Each line is one step. It shows:

- a mark: ✓ fine, **!** warning, ✕ error
- who did it: `code` (the measuring program), `user` (you), `agent` (the AI) or `instrument`
- what was done, and why, in plain words
- its number in the run (`#24`)

**Key steps** (ticked by default) hides routine steps, such as small focus frames. Untick it to see everything.

### Look at one step

Click a step to open its details below the list.

![Details of one step, with its picture](images/03-step-detail.jpg)

You see:

- the **reason** for the step
- the **picture** it took, if any
- the exact **input** and **output**

Under the details there are three buttons:

| Button | What it does |
|---|---|
| **Annotate this picture** | Opens the picture in the annotation window (section 6). |
| **Copy ID** | Copies the step's ID, to refer to it later. |
| **Ask Claude about this step** | Writes a question about this step into the chat box for you. |

### Find problems fast

Tick **Problems only** to see only warnings and errors. **◀ Previous** and **Next ▶** jump between problems; so do the
`[` and `]` keys.

![Problems only: a run with no problems](images/04-problems-only.png)

---

## 5. Runs and memory

### Runs

The **Runs** tab lists past runs. Each shows:

- the result: success or failure
- the kind of run and the sample
- the time, how many steps it took and how many problems it hit
- the measured value

![The Runs tab](images/05-runs.jpg)

### Memory

The system remembers what worked, so the next run of the same kind of task starts from the best known settings.

![The Memory tab](images/06-memory.png)

| Section | What it is |
|---|---|
| **Lessons** | Short rules the AI suggests, such as "use the backscatter detector for this sample". **A lesson is used only after you click Approve.** |
| **Recipes** | The settings used for each kind of measurement, with how often they succeeded and how long they took. Click **Settings** to see them. |
| **SAM versions** | The outline model in use, and training of improved versions (section 11). |
| **Past runs remembered** | A short summary of each run. Similar tasks recall them later. |

---

## 6. Annotate a picture

You can draw on any picture the microscope took. This is how you show the system *where* to look.

To open the annotation window, do one of these:

- In the left column under **Tools**, click **Annotate newest picture**.
- Click a step with a picture, then **Annotate this picture**.

![The annotation window](images/07-annotate-open.jpg)

The window has three parts:

- **Left:** the drawing tools.
- **Middle:** the picture.
- **Right:** a list of everything drawn on this picture.

The title shows the picture's scale, for example *1.24 µm per pixel*.

### Drawing tools

| Tool | Key | How to use it |
|---|---|---|
| **Look** | `V` | Click an outline to select it. |
| **Box** | `B` | Drag a rectangle. |
| **Polygon** | `P` | Click the corners. Close it by clicking the first corner, double-clicking or pressing Enter. Backspace removes the last corner. |
| **+ Include** | `I` | Click on the thing you mean. |
| **− Exclude** | `X` | Click on something that is **not** the thing you mean. |

Type a **Label** (for example `pillar`) before you draw. It is saved with each shape.

Here a box has been drawn around the bright patterned area:

![A box drawn around the patterned area](images/08-annotate-box.jpg)

### Line styles: who drew what

| Line | Drawn by |
|---|---|
| Solid teal | You |
| Dashed amber | The AI agent |
| Dotted violet | SAM, or the program |
| Thick solid green | Accepted |

Each shape also has a number on the picture that matches the list on the right.

### Accept or reject

Shapes from the agent and from SAM are **drafts**. Click **Accept** to keep one, or **Reject** to discard it.
The agent may also accept or reject after looking; the list then says "accepted by agent". It can never change
a decision you made.

---

## 7. Outline with SAM

SAM (Segment Anything Model 2.1) turns a click or a box into the exact outline of an object.

1. Draw a **Box** around the object, or click **+ Include** on it.
2. Click **Find outline** (`F`).

The first outline after the console starts takes about 10 seconds while SAM loads. After that it takes a fraction of a
second. The bar under the picture shows the model, its confidence score, the area and the time.

![SAM's outline inside the box](images/09-annotate-sam.jpg)

If the outline grabs too much, click **− Exclude** on the wrong part, then **Find outline** again.

When the outline is right, click **Accept**. It turns thick and green:

![The accepted outline](images/10-annotate-accepted.jpg)

**Classical outline** uses a simple bright/dark split instead of SAM. It works even where SAM is not installed.

> **Outlines show *where*. The numbers come from a precise edge measurement on the original picture.** An outline is
> never used directly as the measured size.

---

## 8. Go to a region and measure there

Each box or outline in the list has two more buttons. They work on pictures from the run that is open now.

| Button | What it does |
|---|---|
| **Go there** | Moves the microscope so the region is in the middle and fills about 60% of the view, focuses, and takes a new picture. It then **checks that it arrived** by comparing the new picture with the old one. |
| **Measure here** | Goes to the region, zooms in further until the features are big enough, and measures **only inside that region**. |

After **Go there**, click **Newest picture ▶** in the annotation window. The region is now in the middle, marked with a
dotted box that the program carried over. The list shows the arrival result:

![After Go there: the region in the middle, arrival confirmed](images/11-go-there.jpg)

| Arrival | Meaning |
|---|---|
| **confirmed** | The new picture clearly matches the region. |
| **ambiguous** | A repeating pattern matches in more than one place. The stage position is trusted. |
| **not confirmed** | Too little detail to check, for example a very small region. |

If the stage landed off-centre, the program notices and corrects the position once.

**Measure here** records each step, so you can follow what it did:

![The steps of Measure here](images/12-measure-here-steps.png)

---

## 9. Annotate your own picture

You can try outlines on any picture of your own: a PNG, JPEG or TIFF up to 15 MB, in colour or 16-bit greyscale.

- In the left column under **Tools**, click **Open your own picture**, or
- send a picture in the chat, then click **Annotate** under it.

![Your own picture: one click per shape, outlined by SAM](images/13-own-picture.jpg)

All the drawing and outline tools work. **Go there** and **Measure here** are greyed out, because there is no microscope
position behind your own picture.

---

## 10. Chat

The middle column is a chat with the AI assistant, which can use the microscope for you.

### Write a message

- Type in the box. **Ctrl+Enter** sends.
- The buttons above the box (**List challenges**, **Practise first**, **Explain problems**) write a common request
  for you.

### Add pictures

Pictures help the assistant understand what you mean, for example *"this is what a defect looks like"*.

- **Paste** a picture with **Ctrl+V** in the message box,
- **drag** a picture file onto the box, or
- click **Attach pictures**.

You can add up to 6 pictures, each up to 15 MB. Type a short caption under each one. TIFF files show a labelled tile
until you send them, because browsers cannot display TIFF.

![A pasted picture with its caption, before sending](images/14-chat-paste.jpg)

### Copy and edit

![The message after sending](images/15-chat-sent.jpg)

| Button | What it does |
|---|---|
| **Copy** | Copies that message's text. |
| **Edit** (your messages) | Puts the text back in the box to change and send again. The original stays in the history. |
| **Copy picture** | Copies the picture. |
| **Annotate** | Opens the picture in the annotation window. |
| **Copy whole chat** (top) | Copies the whole conversation as text, with times and picture captions. |

Clicking a picture opens it full size.

### History

Every chat is saved, even when the console restarts. The left column lists chats, the most recent first. The header
above the messages shows the number of messages and the last activity. Scroll up to read older messages.

---

## 11. Improve SAM with your outlines

SAM can learn the kind of outline you want from the outlines you accepted.

In **Memory → SAM versions**:

1. Training needs **at least 12 accepted outlines from at least 2 different runs**. Until then, **Train a new
   version** stays greyed out, and the panel says what is missing.
2. Click **Train a new version**. Training runs in the background, in about 10–30 seconds on a laptop GPU.
3. When it finishes, the panel compares the original model and the new version **on a run the training never saw**.
   It reports the average overlap with your outlines and the number of poor outlines, then advises whether to switch.
4. Click **Switch to this version** to use it, or **Switch back to original** at any time. The agent may also switch,
   but only to a version whose test recommends it.

**Export accepted (COCO)** downloads your accepted outlines in COCO format, which CVAT and Label Studio can open.

---

## 12. Comfort settings

At the top right:

- **Theme** cycles through **dark**, **dim** (the lowest glare, for long sessions in a dark room) and **light**.
- **Text** switches between normal and large.

The console remembers both on this computer.

| Light | Dim |
|---|---|
| ![Light theme](images/16-theme-light.jpg) | ![Dim theme](images/17-theme-dim.jpg) |

Every button is at least 44 pixels tall, and every text colour passes the standard contrast check for easy reading.

---

## 13. Keyboard shortcuts

| Where | Key | Action |
|---|---|---|
| Chat box | **Ctrl+Enter** | Send |
| Chat box | **Ctrl+V** | Paste a picture |
| Steps | **[** and **]** | Previous / next problem |
| Annotation window | **V B P I X** | Look, Box, Polygon, Include, Exclude |
| Annotation window | **F** | Find outline with SAM |
| Annotation window | **Enter** | Close the polygon |
| Annotation window | **Backspace** | Remove the last corner or point |
| Annotation window | **Esc** | Cancel the drawing; press again to close the window |

---

## 14. When something goes wrong

| What you see | What to do |
|---|---|
| The browser says it cannot reach `127.0.0.1:8780` | The console is not running. Start it again (section 1). |
| `error while attempting to bind on address` | Another console is already using that port. Close it, or start with `--port 8790`. |
| "Claude is not connected" | Set your Claude API key in the same terminal before starting the console: `$env:ANTHROPIC_API_KEY = Read-Host "Paste your key"`. Never put the key in a file or a chat. |
| The first SAM outline is slow | SAM is loading. It takes about 10 seconds the first time only. |
| "SAM is not installed" | Outlines use the classical method. To install SAM, see the developer guide. |
| Copying is blocked | Your browser refused clipboard access. Select the text and press Ctrl+C. |
| Steps say "How to start" after a restart | The console opens no run by itself. Past runs are in the **Runs** tab. |
| A step is marked ✕ | Tick **Problems only**, open the step and read its reason. **Ask Claude about this step** writes a question for you. |

### Use the real microscope server

When your team has its key from the organisers, set it in the terminal before starting the console:

```powershell
$env:SEMTWIN_URL = "https://virtual-sem-hackathon.bracara-photonics.com"
```

```powershell
$env:SEMTWIN_KEY = Read-Host "Paste your key"
```

The top line then says **Real Virtual SEM server**. Each team member has their own key. Keep it to yourself.

---

## 15. Autonomous scored workflow & real Virtual SEM showcase

For competition runs, SEM Agent executes **100% autonomously (zero-human-in-the-loop)** via `run_policy` ([`semagent/pipeline/executor.py`](../semagent/pipeline/executor.py)) using the calibrated task policies in [`data/policies.json`](../data/policies.json).

![Zero-Human-in-the-Loop Execution Trace: um-lens-diameter (SCORED 894.06)](images/19-autonomous-zoom-pipeline.png)

### How one autonomous scored run executes (`24–57 s`)

1. **1-Write Batched Init & Gun Alignment:** Pumps/turns on beam if needed, sets detector, kV, spot, WD-referenced focus, tilt/rotation, and low-res survey mode (`512×384`) in a single write, then aligns gun transmission (`>= 0.95`).
2. **Spiral Survey & Vision ROI Boxing (`agent.eyes_box`):** Scans a spiral of survey tiles until Claude boxes the target (or zooms iteratively into a context region). An ROI size gate (`expected_roi_m`) rejects false positives before jumping to measurement magnification.
3. **Sacrificial Focus & A9 Physical Edge-Blur Gate:** When enabled, moves off-target along `fresh_axis` (`x` or `y`) to sweep focus and measure physical edge blur (`edge_blur_nm`). If blur or X/Y astigmatism anisotropy exceeds threshold, coarse (`0.20`) → fine (`0.025`) stigmation and focus recovery run automatically.
4. **Free Pre-Flight Gate (`verify_state`):** Before any number is computed, checks gun transmission, true `1024×768` pixel resolution (catching pixel-doubling bugs), focus proximity to WD, clipping, charging streaks, and Gaussian-stabilized stripe orientation (`line_direction`).
5. **Dual-Magnification Cross-Check & Never-Guess Submission:** Acquires a second independent magnification (`mag2`). The measurement is submitted **only** when both magnifications agree within `<= 0.5×`–`0.65×` of the brief tolerance, feature size meets `min_feature_px`, and the value lies inside the calibrated physical range.

### Real Virtual SEM Acquisitions Across Specimen Families

![Real Challenge Specimens — Agent ROI Boxing, Zoom & Sub-Pixel Metrology](images/22-real-challenge-workflows.png)

![Real Virtual SEM Scored & HARSH Metrology Gallery](images/18-scored-showcase.png)

### Empirical Physics Calibration Built Into the Policies

![Empirical SEM Physics Calibration](images/20-physics-discoveries.png)

- **Anti-Contamination Low-Dose Imaging:** High-dose multi-frame scans on `soimems` and `asic` deposit carbon contamination (`+104 nm` finger growth / `-130 nm` gap shrinkage over 8 scans). Using low-dose single-frame BSE (`frames=1, dwell=0.6 µs, spot=2–3`) eliminates drift and yields `24–32 s` scored runs.
- **Detector & kV Invariance:** Multi-detector sweeps proved **0.00% drift across BSE 2 / 5 / 10 kV** (`744.1 nm`), whereas ETD adds `+125–200 nm` bright-rim bias.

### Pre-Scored HARSH Sandbox Validation

Before any scored attempt, validate every policy across 5 HARSH misaligned seeds (randomized stage offset, severe column misalignment, `+150 µm` defocus, and astigmatism):

```powershell
.\.venv\Scripts\python .\scripts\validate_wave.py --challenge um-lens-diameter --seeds 5 --harsh
```

To run multiple consoles in parallel for faster sandbox calibration (one operator key per port):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-real.ps1 -Port 8780
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-real.ps1 -Port 8781
```
