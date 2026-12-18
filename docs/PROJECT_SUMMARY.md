# Project Summary — Lattice-Pilot: Zero-Human-in-the-Loop Autonomous SEM Metrology Agent

**Competition:** Microscopy Hackathon 3 — *Universal SEM Metrology* (`universal-sem-metrology`, 16 Challenges)  
**Core Model:** **Claude Opus 5.5** (Autonomous Vision ROI Boxing, Reasoning, Policy Authoring & Recovery)  
**Leaderboard Standing:** **`#6 Lattice_Pilot_sem` (`3,046.4`)** & **`#7 Lattice_Pilot_sem_2` (`867.6`)** *(both entries belong to our single team; split across two operator keys due to API key issues during the event)*  
**Public Repository:** `https://github.com/sridurgesh007/lattice-pilot`  
**Demo Video (YouTube):** `https://www.youtube.com/watch?v=5nNveHaSync`

---

## 1. Executive Overview & Zero-Human-in-the-Loop Philosophy

The *Universal SEM Metrology* track requires one unified metrology framework to solve 16 diverse semiconductor, SOI-MEMS, photonic, and metalens challenges—spanning widths, narrow interdigitated gaps, 1-D/2-D pitches, outer diameters, passivated bond pads, buried sub-surface waveguides, and 3-D tilt heights—starting from severely misaligned microscope states with strict `1%–4%` tolerances and a single scored submission per task.

**Lattice-Pilot (SEM Agent)** is engineered as a **100% zero-human-in-the-loop** neuro-symbolic agent powered by **Claude Opus 5.5**. Rather than relying on manual stage driving or human-drawn cursors during scored runs, our framework separates **semantic perception and planning** (Claude Opus 5.5 + SAM 2.1 + SQLite memory) from **deterministic raw 16-bit physical metrology**, wrapped in strict pre-flight and cross-magnification verification gates.

![Lattice-Pilot / SEM Agent — Zero-Human-in-the-Loop Architecture](images/23-framework-architecture.png)

---

## 2. End-to-End Autonomous Workflow

Every scored run executes a deterministic, auditable closed loop (`semagent/pipeline/executor.py`, typically `24–57 s`):

1. **1-Write Batched Initialization & Auto Gun Alignment:** Restores vacuum/beam if needed, applies the task's calibrated detector, accelerating voltage (kV), spot size, WD-referenced focus, tilt/rotation, and low-resolution survey mode (`512×384`) in a single batched write, then aligns gun transmission (`>= 0.95`).
2. **Spiral Survey & Claude Opus 5.5 Vision ROI Boxing (`agent.eyes_box`):** Acquires fast survey tiles in a spiral pattern until Claude Opus 5.5 locates either the measurement target directly or a parent context region (iteratively centering and zooming to 70% FOV up to 3 levels). A physical size gate (`expected_roi_m`) rejects false positives before jumping to measurement magnification.
3. **Sacrificial Off-Target Focusing & A9 Edge-Blur Gate:** When enabled, shifts off-target along `fresh_axis` (`x` or `y`) to sweep focus without charging or contaminating the measurement patch, then measures physical edge blur (`edge_blur_nm`) and X/Y astigmatism anisotropy. If blur exceeds `max_blur_nm` or anisotropy exceeds `1.35`, the agent automatically runs coarse (`0.20`) → fine (`0.025`) stigmation and focus recovery.
4. **Free Pre-Flight Verification Gate (`verify_state`):** Before any number is computed, a zero-write check inspects gun transmission, true `1024×768` pixel resolution (preventing pixel-doubled low-res traps), focus proximity to WD, intensity clipping, scan-line charging streaks, and Gaussian-smoothed stripe orientation (`line_direction`, `sigma=4 px`).
5. **Raw 16-bit Sub-Pixel Metrology & Dual-Magnification Cross-Check:** Measures strictly on raw 16-bit intensities (outer-envelope RANSAC circle fits, 4-side outward-walking outer-rim pad fits, harmonic-safe de-diagonalized 2-D lattice FFT, bimodal comb-gap clustering, or 3-D stage-rotation tilt sidewall fits). It then acquires an independent second magnification (`mag2`) to verify repeatability before deciding whether to submit.

---

## 3. How Confidence & Tolerance Safety Are Guaranteed

To prevent confident-but-wrong submissions under strict `1%–4%` tolerances, our agent enforces **four independent confidence gates**:

- **Cross-Magnification Agreement Gate:** `mag1` and `mag2` must agree within `<= 0.5×–0.65×` of the exact challenge tolerance (e.g., `<= 0.5%` for a `1.0%` tolerance task, `<= 1.0%` for a `2.0%` tolerance task).
- **Physical Resolution & Feature Count Gate:** Measured features must span at least `min_feature_px` (preventing sub-pixel aliasing) and satisfy minimum feature count and spread regularity (`max_rel_spread`).
- **Calibrated Physical Range Gate:** The result must lie inside `[expected_min, expected_max]` learned from sandbox calibration.
- **Never-Guess Submission Policy:** If any gate fails, the executor triggers one bounded recovery (e.g., `+90°` scan-axis flip or A9 blur/stig recovery). If confidence is still not met, the agent **refuses to submit** and logs the exact failure flags rather than guessing.

---

## 4. Integrated Specimen Atlas, Visual References, Unified ROI & SAM 2.1

Every perception and memory subsystem is tightly integrated through a single unified toolbelt (`semagent/agent/workbench.py`):

- **Specimen Atlas (`atlas`):** Persists per-specimen physical knowledge (`soimems`, `asic`, `metalens`, `photonic`)—including optimal detector/kV pairs, WD focus offsets, contamination sensitivity, and stage-tilt axes—so the agent never starts blind on a known specimen family.
- **Visual Reference Library (`refs`):** During sandbox calibration, labelled target crops are saved with scale (`pixel`, `mag`, `size_m`) and hit/miss statistics. At runtime, relevant references are automatically retrieved and passed into **Claude Opus 5.5's** `eyes_box` prompt so the agent distinguishes true targets (e.g., comb fingers vs. perforated shuttle plate, or specific ASIC metal bands M1–M4).
- **Unified ROI & Annotation Engine (`semagent/annotate/`):** Claude Opus 5.5 and human operators call the exact same Box, Polygon, and Include/Exclude point API. Every annotation is versioned (never overwritten), stored as COCO RLE masks, and connected directly to stage navigation (`Go there`: centers ROI, zooms to 60% FOV, focuses, verifies arrival, and corrects stage slip) and metrology (`Measure here`: zooms until features exceed 8 px).
- **Isolated SAM 2.1 & Decoder Fine-Tuning Loop (`semagent/sam/`):** SAM 2.1 (`sam2.1-hiera-tiny`) runs in an isolated `.venv-sam` worker so PyTorch never bloats the main console. Accepted outlines fine-tune only SAM's mask decoder in ~10 s on a single RTX GPU with held-out run evaluation and 1-click promotion/rollback. **Crucially, SAM and Vision only localize ROIs; all reported measurements come strictly from raw 16-bit SEM pixels.**

---

## 5. SQLite Fast Retrieval, Sandbox Learning & Failure-to-Lesson Memory

All operational state is persisted in a single indexed **SQLite database (`semagent/store/db.py`)** covering `runs`, `steps`, `images`, `annotations`, `refs`, `atlas`, `recipes`, `episodes`, `lessons`, and `trials`:

- **Millisecond Context Retrieval (`semagent/memory/context.py`):** Before each decision, the memory engine queries SQLite for the best-performing recipes, relevant Specimen Atlas entries, top-hit visual references, and high-impact lessons—packing them into a size-bounded prompt context for Claude Opus 5.5 in milliseconds.
- **Sandbox Learning Trajectory Before Main Runs:** Every challenge policy (`data/policies.json`) is first developed in sandbox mode via **A4 detector/kV invariance sweeps** and must pass **5/5 HARSH misaligned sandbox validation** (random stage offset, severe column misalignment, `+150 µm` defocus, `stigX/stigY` astigmatism) before any scored attempt.
- **Saving Failures & Carrying Lessons Forward (`episodes`, `lessons`):** Every failed run records its exact failing stage, verification flags, and diagnostic image. Lessons learned from real failures directly upgraded our production pipeline:
  - *Beam-Induced Carbon Contamination:* Frame-by-frame analysis on `soimems` revealed `+104 nm` (`+3.2%`) finger growth and `-130 nm` (`-5.2%`) gap shrinkage over 8 high-dose scans → solved with low-dose single-frame BSE (`frames=1, dwell=0.6 µs, spot=2–3`) and `fresh_axis="y"` sacrificial focus.
  - *Detector Bright-Rim Bias:* A4 sweeps on ASIC M4 proved `0.00%` voltage drift across BSE 2/5/10 kV (`744.1 nm`) vs. `+125–200 nm` bright-rim inflation on ETD/InLens.
  - *Scan-Noise Orientation Flips & Lattice Aliasing:* Fixed via `GaussianBlur(sigma=4)` in `line_direction()` and rotation-invariant `(1,1)` de-diagonalization in 2-D lattice FFT.

---

## 6. Verified Competition & Benchmark Results

- **Live Scored Wins (Zero-Human-in-the-Loop):** `um-lens-diameter` **894.06** (`0.002%` cross-mag agree, `52.2 s`) & **883.21**; `um-asic-pad` **880.88**, **878.63**, **867.65** (3/3 scored wins, `0.258%` agree, `57.1 s`); `um-pic-grating-pitch` **684.04**; `um-mems-pitch` **587.38**.
- **5/5 HARSH Misaligned Validations:** `um-lens-period` (`0.023%–0.176%` vs `1.5%` tol), `um-mems-width` (`0.032%–0.917%` in `24–32 s` vs `2.0%` tol), `um-asic-m4-width` (8/10 HARSH, `0.056%–1.156%`), `um-mems-gap` (9/15 HARSH, `0.132%–1.466%`).
- **Multi-Operator Parallelism & Automated Tests:** Supports parallel operator consoles (`8780–8783`) sharing the SQLite knowledge store, includes an offline mock microscope for zero-key evaluation, and passes **24/24 core unit tests** + **6/6 console tests** (`pytest`).
