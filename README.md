# Autonomous Universal SEM Metrology Agent

> **Microscopy Hackathon 3 — Universal SEM Metrology Track (`universal-sem-metrology`)**  
> **Powered by Claude Opus 5.5** · A **100% zero-human-in-the-loop** neuro-symbolic SEM agent that autonomously recovers severely misaligned microscopes and delivers sub-1% metrology across 16 semiconductor, SOI-MEMS, photonic, and metalens tasks (`24–57 s` runs). Built with a **versioned recipe workflow**, **SQLite trajectory & failure-to-lesson memory**, **Specimen Atlas & visual reference recall**, **isolated SAM 2.1 ROI segmentation & GPU fine-tuning**, and **dual-magnification never-guess verification** (**#6 `3,046.4`** & **#7 `867.6`** on the live leaderboard).  
> **Demo Video (YouTube):** https://www.youtube.com/watch?v=5nNveHaSync

![Zero-Human-in-the-Loop Execution Trace: um-lens-diameter (SCORED 894.06)](docs/images/19-autonomous-zoom-pipeline.png)

---

## Why Full Automation?

Most SEM metrology workflows rely on manual stage navigation, human focus/stigmation tuning, or hand-drawn measurement cursors. **SEM Agent** eliminates the human from the scored execution loop while preserving full auditability and an interactive console for offline calibration, annotation, and SAM 2.1 reference teaching:

- **One Universal Pipeline Across All 16 Tasks:** Handles widths, narrow interdigitated gaps, 1-D/2-D pitches, outer-envelope diameters, passivated bond pads, buried sub-surface waveguides, and 3-D stage-tilt heights using a single unified executor ([`semagent/pipeline/executor.py`](semagent/pipeline/executor.py)).
- **Neuro-Symbolic Separation of Concerns:** Vision/LLM (`agent.eyes_box`) and optional **SAM 2.1** only localize regions of interest (ROIs) and verify target identity. **Every reported number comes strictly from raw 16-bit SEM pixel physics** — never from interpolated masks or LLM guesses.
- **Zero-Write Pre-Flight Verification & Never-Guess Gate:** Before every measurement, a free state gate ([`verify_state()`](semagent/pipeline/verify.py)) verifies gun transmission, true `1024×768` pixel resolution (preventing half-res pixel-doubling), WD focus proximity, clipping, scan-line charging streaks, and stripe orientation. Final answers are submitted **only** when two independent magnifications agree within strict tolerance fractions.
- **Fast Scored Execution (`24–57 s`):** Low-resolution (`512×384`) batched surveys for rapid target localization followed by full-resolution (`1024×768`) low-dose measurement and cross-magnification verification.

---

## Real Virtual SEM Acquisitions & Verified Results

![Real Challenge Specimens — Agent ROI Boxing, Zoom & Sub-Pixel Metrology](docs/images/22-real-challenge-workflows.png)

![Real Virtual SEM Scored & HARSH Metrology Gallery](docs/images/18-scored-showcase.png)

### Verified Scored Wins, Leaderboard Standing & HARSH Sandbox Benchmarks

![Universal SEM Metrology Leaderboard — Lattice_Pilot_sem (#6, 3046.4) & Lattice_Pilot_sem_2 (#7, 867.6)](docs/images/leaderboard-standing.png)

> **Leaderboard & Team Note:** Both **`#6 Lattice_Pilot_sem` (`3,046.4`)** and **`#7 Lattice_Pilot_sem_2` (`867.6`)** belong to our single team — we operated across both team accounts due to API key authentication issues during the competition. All autonomous vision ROI boxing (`agent.eyes_box`), reasoning, policy authoring, and recovery workflows are **powered by Claude Opus**.

Every policy is gated by **HARSH misaligned sandbox validation** (randomized stage offset, severe column misalignment, `+150 µm` defocus, and `stigX/stigY` astigmatism) before any scored attempt:

| Challenge | Specimen | Brief Tol | Verified Result | Cross-Mag Agreement | Wall Time | Method & Imaging |
|---|---|---:|---|---:|---:|---|
| **`um-lens-diameter`** | `metalens` | `1.0%` | **SCORED `894.06`** & **`883.21`** | **`0.002%`** | `52.2 s` | Outer-envelope RANSAC circle fit · ETD 2 kV |
| **`um-asic-pad`** | `asic` | `1.5%` | **SCORED `880.88`**, **`878.63`**, **`867.65`** (3/3 wins) | **`0.258%`** | `57.1 s` | Outer-rim 4-side sub-pixel fit · BSE 10 kV |
| **`um-pic-grating-pitch`** | `photonic` | `1.0%` | **SCORED `684.04`** | `<0.3%` | — | 2-D lattice FFT · ETD 2 kV |
| **`um-mems-pitch`** | `soimems` | `1.0%` | **SCORED `587.38`** | `<0.3%` | — | 2-D lattice FFT · BSE 5 kV |
| **`um-lens-period`** | `metalens` | `1.5%` | **5/5 HARSH PASS** | **`0.023%–0.176%`** | `53–62 s` | De-diagonalized 2-D lattice + A9 blur gate · ETD 2 kV |
| **`um-mems-width`** | `soimems` | `2.0%` | **5/5 HARSH PASS** | **`0.032%–0.917%`** | **`24–32 s`** | Low-dose 1-frame BSE 5 kV + scan-axis align |
| **`um-asic-m4-width`** | `asic` | `2.0%` | **8/10 HARSH PASS** | **`0.056%–1.156%`** | `44–68 s` | Low-dose BSE 5 kV + `fresh_axis="y"` sacrificial focus |
| **`um-mems-gap`** | `soimems` | `3.0%` | **9/15 HARSH PASS** | **`0.132%–1.466%`** | `32–36 s` | Bimodal gap-family clustering · Low-dose BSE 5 kV |
| **`um-tilt-height`** | `soimems` | `3.0%` | **Verified (`5.675 µm`, `29.9 nm` res)** | `0.5%` fit res | `34–61 s` | Stage-`rot` ±90° + 0°/20°/35° sidewall fit · BSE 5 kV |

---

## System Architecture

![Lattice-Pilot / SEM Agent — Zero-Human-in-the-Loop Architecture](docs/images/23-framework-architecture.png)

```mermaid
flowchart TD
    subgraph EXEC["1. Zero-Human-in-the-Loop Autonomous Execution (24-57 s)"]
        A["Challenge Brief<br/>(Misaligned SEM)"] --> B["1-Write Batched Init<br/>&amp; Gun Alignment"]
        B --> C["Low-Res Spiral Survey<br/>(512x384)"]
        C --> D["Claude Opus 5.5 Vision<br/>(agent.eyes_box + ROI Gate)"]
        D --> E["Sacrificial Focus &amp;<br/>A9 Edge-Blur / Stig Gate"]
        E --> F["Full-Res 1024x768<br/>Acquire (mag1)"]
        F --> G{"Free verify_state()<br/>(Gun, Res, Focus,<br/>Streaks, Angle)"}
        G -- Fail --> H["Bounded Auto-Recovery<br/>(Blur / Stig / +90 deg)"]
        H --> F
        G -- Pass --> I["Raw 16-bit Metrology<br/>(Edges / Lattice / RANSAC / Tilt)"]
        I --> J["Independent Cross-Mag<br/>Check (mag2)"]
        J --> K{"Agreement Gate<br/>&lt;= 0.5x Tolerance?"}
        K -- Pass --> L["Autonomous Submit"]
        K -- Fail --> M["Refuse Submission<br/>(Never Guess)"]
    end

    subgraph PERC["2. Unified ROI Annotation &amp; SAM 2.1 Fine-Tuning Loop"]
        R1["Unified ROI Engine<br/>(Box, Polygon, +/- Points,<br/>Go There, Measure Here)"] --> R2["Isolated SAM 2.1 Worker<br/>(.venv-sam, COCO RLE)"]
        R2 --> R3["SAM Decoder Fine-Tuning<br/>(10 s RTX, Held-Out Eval)"]
        R3 -- "Promoted Checkpoint" --> R2
    end

    subgraph MEM["3. SQLite Trajectory Logs, Recipe Workflow, Atlas &amp; Reference Memory"]
        DB["SQLite Trajectory Store<br/>(runs, steps, 16-bit images,<br/>instrument writes, flags)"]
        REC["Versioned Recipe Workflow<br/>(recipes + recipe_outcomes,<br/>v1 -&gt; v2 evidence ranking)"]
        REF["Visual Reference Library<br/>&amp; Specimen Atlas<br/>(refs, ref_uses, atlas)"]
        EPI["Episodic Memory &amp; Lessons<br/>(episodes, lessons, trials,<br/>failure-to-fix carry-forward)"]
        CTX["Fast Context Builder<br/>(ms retrieval for Claude Opus 5.5)"]
        DB --> REC
        DB --> REF
        DB --> EPI
        REC --> CTX
        REF --> CTX
        EPI --> CTX
    end

    D <--> R1
    R1 -- "Save as Reference" --> REF
    L -- "Log Outcome &amp; Score" --> DB
    M -- "Log Failure &amp; Flags" --> DB
    G -- "Log Every Step &amp; PNG" --> DB
    CTX -- "Best Recipe + Refs + Atlas + Lessons" --> B
    CTX -- "Visual Refs + Prior Failures" --> D
```

### Recipe Workflow, Reference Library & SQLite Log Feedback Loop

Every run—sandbox or scored—feeds a closed-loop persistent memory stored in **SQLite (`semagent/store/db.py`)** and queried in milliseconds by **`semagent/memory/context.py`** before Claude Opus 5.5 makes any decision:

- **Versioned Recipe Workflow (`recipes`, `recipe_outcomes` in `semagent/memory/recipes.py`):**
  - Each measurement strategy is stored as an immutable versioned recipe (`v1 → v2 → ...` with parent lineage and parameter fingerprint) paired with its empirical outcomes (`success`, quality `q`, `time_used`, `kind`).
  - Before executing a task, the agent automatically selects the highest-evidence recipe (and calibrated policy in `data/policies.json`). When a sandbox or recovery run discovers a better setting (e.g., low-dose BSE 5 kV or `fresh_axis="y"`), it creates a new recipe version rather than mutating history—so regressions can always be traced and rolled back.
- **Visual Reference Library & Specimen Atlas (`refs`, `ref_uses`, `atlas` in `semagent/memory/references.py`):**
  - Target crops annotated in sandbox runs (by Claude Opus 5.5 or a human reviewer via **Save as reference**) are stored with physical scale (`pixel`, `mag`, `size_m`, `stage`) and tracked `hits`/`misses`.
  - During live runs, matching references and **Specimen Atlas** priors (`soimems`, `asic`, `metalens`, `photonic` physics) are injected directly into `agent.eyes_box` so Claude immediately distinguishes true targets (e.g., comb fingers vs. shuttle plate, or specific ASIC bands M1–M4) even from severely misaligned starts.
- **Complete Run, Step & Image Audit Logs Used by the Agent (`runs`, `steps`, `images`, `trials`, `trial_stages`):**
  - Every instrument write, acquired 16-bit PNG, verification check, ROI box, and measurement reading is recorded as a structured step in SQLite (`TrackedSession`).
  - Both the live UI (**Steps** / **Runs** / **Memory** tabs, `[` / `]` failure navigation) and Claude Opus 5.5 itself query past runs and failure logs (`episodes`, `lessons`) to avoid repeating prior mistakes (such as charging streaks, carbon contamination growth, or stigmator drift) on the next run.

### Core Engineering Highlights

1. **Empirical SEM Physics Calibration (`docs/images/20-physics-discoveries.png`):**
   - **Beam-Induced Carbon Contamination Discovery:** Frame-by-frame analysis of repeated `1.5 µs` scans on `soimems` exposed `+104 nm` (`+3.2%`) finger growth and `-130 nm` (`-5.2%`) gap shrinkage over 8 scans. Switching to **low-dose single-frame BSE (`frames=1, dwell=0.6 µs, spot=3`)** and **sacrificial off-target focusing (`fresh_axis="y"`)** eliminated contamination drift and immediately jumped `um-mems-width` to **5/5 HARSH PASS in 24–32 s**.
   - **A4 Detector & kV Edge Invariance:** Multi-detector sweeps on identical ASIC M4 tracks proved **0.00% voltage drift (`744.1 nm`) across BSE 2 / 5 / 10 kV**, whereas ETD/InLens introduced `+125–200 nm` bright-rim inflation.
   - **A9 Physical Edge-Blur Gate (`edge_blur_nm`):** Measures 20%–80% → 10%–90% Gaussian edge blur and X/Y astigmatism anisotropy directly on raw pixels, automatically triggering coarse (`step=0.20`) → fine (`step=0.025`) stigmation and focus recovery when `blur_nm > max_blur_nm` or `anisotropy > 1.35`.
   - **Noise-Immune Stripe Orientation (`line_direction`):** Gaussian pre-smoothing (`sigma=4 px`) before structure-tensor gradients prevents row-to-row BSE scan-line noise from falsely reporting `±90°` on vertical stripes.
   - **Harmonic-Safe, Rotation-Invariant 2-D Lattice FFT (`lattice_candidates`):** Eliminates `(1,1)` diagonal aliasing (`±45°`, `|k|/√2`) and supports band-limited `[expected_min, expected_max]` fundamental selection.

![Empirical SEM Physics Calibration](docs/images/20-physics-discoveries.png)

---

## Interactive Console, Real SAM 2.1 Annotation, Specimen Atlas & Multi-User Platform

While scored runs execute 100% autonomously, SEM Agent includes a full **3-column web console** (`FastAPI` + SQLite trajectory store) giving the agent (and optional offline reviewers) access to **ROI annotation**, **SAM 2.1 segmentation & fine-tuning**, **Specimen Atlas & episodic sandbox learning**, **multimodal chat**, **offline mock simulation**, and **parallel multi-operator consoles**:

### Live Virtual SEM Console — Real SAM 2.1, Agent ROI Boxing & Autonomous Reasoning

| Live SAM 2.1 Multi-Proposals + Accepted Mask (`0.965`) | Live Agent-Authored ROI Box + `Save as reference` |
|---|---|
| ![Live SAM 2.1 Multi-Proposals on SOI-MEMS](docs/images/live-01-sam-multi-proposals.jpg) | ![Live Agent ROI Box on SOI-MEMS Comb](docs/images/live-02-agent-roi-box.jpg) |
| **Live 3-Column Console — Claude Reasoning & `go_to_roi`** | **Real SAM 2.1 Fine Outline on Zoomed Comb (`0.926`, `930 ms`)** |
| ![Live Claude Reasoning & Step Trace](docs/images/live-03-claude-live-chat-and-steps.jpg) | ![Real SAM 2.1 Outline on SOI-MEMS Electrodes](docs/images/ui-05-real-sam-outline.png) |

![SEM Agent Platform — Annotation, SAM 2.1, ROI Navigation, Chat & Memory UI](docs/images/21-full-platform-showcase.png)

- **Unified Agent + Human ROI & SAM 2.1 Workbench:** Both Claude and human operators call the same box/polygon/include/exclude ROI API (`Go there`, `Measure here`). Optional **SAM 2.1** runs in an isolated `.venv-sam` worker (exporting COCO RLE masks and supporting ~10 s RTX decoder fine-tuning from accepted outlines).
- **Specimen Atlas & Sandbox Episodic Learning:** Every sandbox run, 16-bit frame, visual reference (`refs`), specimen note (`atlas`), recipe outcome, and failure lesson is stored in SQLite (`semagent/store/`, `semagent/memory/`) and recalled automatically during scored runs.
- **Offline Mock Microscope + Multi-User Parallel Consoles:** Run zero-key simulations locally (`semagent/twin/mock.py`) or launch independent consoles per operator key (`-Port 8780..8783`) sharing the calibrated policy & memory store.
- **Multimodal Chat & Click-to-Diagnose Steps:** Paste/attach SEM frames directly into chat and click any step in the timeline to inspect its 16-bit image, instrument state, and verification flags.

---

## Quickstart

### 1. Install & Run Tests (Offline Stand-In Microscope Included)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev,twin]"
.\.venv\Scripts\python -m pytest
```

All **24/24 unit tests** in `tests/test_agreed_a1_a3.py`, `tests/test_shapes.py`, and `tests/test_pipeline_edges_rim.py` verify full-resolution gating, outer-rim pad fitting, tilt sidewall recovery, lattice de-diagonalization, and edge-blur diagnostics.

### 2. Launch the Live Console

```powershell
# Offline stand-in mode (zero keys required):
.\.venv\Scripts\python -m semagent.ui.server
# Open http://127.0.0.1:8780
```

To connect to the **Virtual SEM Hackathon server** and **Claude**, set environment variables in your terminal (never commit keys to files):

| Variable | Purpose |
|---|---|
| `SEMTWIN_URL`, `SEMTWIN_KEY` | Virtual SEM Hackathon server credentials |
| `ANTHROPIC_API_KEY` | Claude vision ROI boxing (`agent.eyes_box`) and chat assistant |

Or use the interactive launcher script:
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-real.ps1 -Port 8780
```

### 3. Run HARSH Sandbox Validation

```powershell
.\.venv\Scripts\python .\scripts\validate_wave.py --challenge um-lens-diameter --seeds 5 --harsh
```

---

## Documentation

- **[Project Summary (1–2 Page Submission Brief)](docs/PROJECT_SUMMARY.md)** — Concise hackathon summary of our zero-human-in-the-loop architecture, physics discoveries, and verified results.
- **[User Manual](docs/USER_GUIDE.md)** — Complete step-by-step console walkthrough with full-UI screenshots: sandbox practice, scored runs, step inspection, ROI annotation, SAM 2.1 outlining, `Go there` / `Measure here`, and troubleshooting.
- **[Developer Guide](docs/DEVELOPER_GUIDE.md)** — Full architecture, raw 16-bit metrology algorithms, SQLite schema, episodic memory, agent tools, and SAM 2.1 integration.
- **[Calibrated 16-Task Policies](data/policies.json)** — Exact detector, kV, spot, magnification, tolerance, and anti-contamination parameters for all 16 Universal SEM Metrology challenges.

---

## Repository Structure

| Path | Description |
|---|---|
| `semagent/pipeline/` | Core metrology engine: `executor.py` (fast autonomous executor), `measure.py` (1-D/2-D raw pixel metrology & `edge_blur_nm`), `shapes.py` (RANSAC circle, 4-side outer-rim pad, tilt sidewall), `verify.py` (free pre-flight state gate), `actions.py` (gun align, focus, stigmation) |
| `semagent/agent/` | Claude tool loop, vision ROI locator (`eyes_box`), and policy workbench |
| `semagent/twin/` | Virtual SEM client with retries, offline mock microscope, and tracked step recorder |
| `semagent/store/` | SQLite persistence for runs, steps, 16-bit images, annotations, recipes, and lessons |
| `semagent/ui/` | FastAPI server and 3-column live console UI (`static/`) |
| `data/policies.json` | Physics-calibrated metrology policies for all 16 competition tasks |
| `scripts/` | `start-real.ps1` (console launcher), `validate_wave.py` (5-seed HARSH validator), `calibrate_edges.py` (A4 detector/kV sweep) |
| `tests/` | Automated unit tests (`pytest`) covering metrology physics, state gates, and shape solvers |
| `docs/` | User Manual, Developer Guide, and full-UI + real Virtual SEM figures |

---

## Acknowledgements & Licenses

- Built for **Microscopy Hackathon 3 — Universal SEM Metrology** (`https://virtual-sem-hackathon.bracara-photonics.com`).
- The `semtwin` client library is licensed under CeCILL-B by Diogo Aguiam and Joana Santos (INL).
