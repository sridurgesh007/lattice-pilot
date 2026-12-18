# Project Summary — Autonomous Universal SEM Metrology Agent

**Competition:** Microscopy Hackathon 3 — *Universal SEM Metrology* (`universal-sem-metrology`)  
**Leaderboard Standing:** **`#6 Lattice_Pilot_sem` (`3,046.4`)** & **`#7 Lattice_Pilot_sem_2` (`867.6`)** *(both entries belong to our single team; split across two keys due to API key issues during the hackathon)*  
**Approach:** **Powered by Claude Opus** — 100% Zero-Human-in-the-Loop Neuro-Symbolic SEM Agent with SAM 2.1, ROI Annotation, Specimen Atlas, Episodic Sandbox Learning, and Multi-Operator Consoles

---

## 1. Problem & Motivation

The *Universal SEM Metrology* challenge requires a single metrology framework to solve 16 diverse semiconductor, SOI-MEMS, photonic, and metalens measurement tasks (widths, interdigitated gaps, 1-D/2-D pitches, outer diameters, passivated bond pads, buried sub-surface waveguides, and 3-D tilt heights) starting from severely misaligned microscope states—with random stage offsets, column misalignment, defocus, tilt, scan rotation, and strict 1%–4% tolerances.

While human-in-the-loop clicking can nurse individual runs, real-world autonomous electron microscopy demands a **zero-human-in-the-loop** system that can:
1. Recover microscope alignment and locate arbitrary unseen targets without manual stage driving,
2. Handle real SEM physics (beam-induced carbon contamination, bright-rim detector artifacts, charging streaks, astigmatism blur, and pixel-doubled low-res traps), and
3. **Never guess**—refusing submission unless independent physical checks pass.

---

## 2. System Architecture & Capabilities

Our system (**SEM Agent**) combines **LLM Vision + SAM 2.1 semantic perception** with a **deterministic raw 16-bit sub-pixel metrology engine** and a **shared SQLite knowledge store**:

- **Zero-Human-in-the-Loop Autonomous Executor (`semagent/pipeline/executor.py`):**
  1. *1-Write Batched Init & Gun Alignment:* Restores vacuum/beam, sets detector/kV/spot/WD-focus/rotation in one batched write, and aligns gun transmission (`>= 0.95`).
  2. *Spiral Survey & Vision ROI Boxing (`agent.eyes_box`):* Scans fast `512×384` survey tiles; Claude locates either the target directly or a parent context region (iteratively zooming to 70% FOV) and enforces an `expected_roi_m` physical size gate.
  3. *Sacrificial Focus & A9 Physical Edge-Blur Gate:* Moves off-target along `fresh_axis` (`x` or `y`) to sweep focus and measure physical edge blur (`edge_blur_nm` with X/Y anisotropy), automatically triggering coarse→fine stigmation and focus recovery when blurred.
  4. *Free Pre-Flight Gate (`verify_state`):* Verifies gun transmission, true `1024×768` resolution (catching pixel-doubling), WD focus proximity, clipping, scan-line streaks, and Gaussian-stabilized stripe orientation (`line_direction`) before any measurement.
  5. *Dual-Magnification Cross-Check:* Acquires a second independent magnification (`mag2`) and submits **only** when both magnifications agree within `<= 0.5×–0.65×` of the brief tolerance.
- **Unified ROI Annotation & SAM 2.1 Segmentation (`semagent/annotate/`, `semagent/sam/`):** Both the agent and human operators share the same box, polygon, and point-prompt ROI API (`Go there`, `Measure here`). Optional **SAM 2.1** runs in an isolated `.venv-sam` worker (exporting COCO RLE masks and supporting 10-second RTX decoder fine-tuning from accepted outlines). **Crucially, SAM/Vision only select ROIs; all numerical values are computed directly from raw 16-bit SEM intensities.**
- **Specimen Atlas, Reference Library & Sandbox Learning (`semagent/memory/`, `semagent/store/`):** Every run, 16-bit frame, annotation, recipe outcome, and failure lesson is persisted in SQLite (`atlas`, `refs`, `episodes`, `lessons`, `policies.json`). Sandbox runs calibrate detector/kV policies and populate visual references automatically used during scored runs.
- **Offline Mock Simulator, Multimodal Chat & Multi-User Consoles (`semagent/ui/`, `semagent/twin/mock.py`):** Includes a full offline stand-in microscope for zero-key development, a 3-column FastAPI web console with multimodal image-attached chat and click-to-diagnose step timelines, and **parallel multi-operator support** (independent consoles on ports `8780–8783` sharing the calibrated knowledge store).

---

## 3. Empirical SEM Physics Discoveries

Sandbox experimentation against the live Virtual SEM simulator uncovered four physics phenomena that we encoded directly into our metrology engine:

1. **Beam-Induced Carbon Contamination Drift:** Frame-by-frame analysis of repeated `1.5 µs` scans on `soimems` revealed `+104 nm` (`+3.2%`) finger growth and `-130 nm` (`-5.2%`) gap shrinkage over 8 scans. Switching to **low-dose single-frame BSE (`frames=1, dwell=0.6 µs, spot=2–3`)** and **sacrificial `fresh_axis="y"` focusing** eliminated drift and cut scored runtime to `24–32 s`.
2. **Detector & kV Edge Invariance (A4 Sweep):** Multi-detector sweeps on identical ASIC M4 tracks proved **0.00% voltage drift (`744.1 nm`) across BSE 2 / 5 / 10 kV**, whereas ETD/InLens added `+125–200 nm` bright-rim inflation.
3. **Noise-Immune Orientation (`line_direction`):** Pre-smoothing with `GaussianBlur(sigma=4)` before structure-tensor gradients eliminated `±90°` false flips caused by horizontal BSE scan-line noise.
4. **Harmonic-Safe, De-Diagonalized 2-D Lattice FFT & Outer-Rim Solvers:** Eliminated `(1,1)` diagonal aliasing (`±45°`, `|k|/√2`) on metalens nanoposts and upgraded bond-pad sizing to an outward-walking 4-side outer-rim fit that captures metal underneath passivation.

---

## 4. Verified Results

- **Live Scored Competition Wins (Zero-Human-in-the-Loop):**
  - **`um-lens-diameter`:** **894.06** (`427.675 µm`, **`0.002%`** cross-mag agreement, `52.2 s`) & **883.21**
  - **`um-asic-pad`:** **880.88**, **878.63**, **867.65** (**3/3 scored wins**, `0.258%` agreement, `57.1 s`)
  - **`um-pic-grating-pitch`:** **684.04** · **`um-mems-pitch`:** **587.38**
- **5/5 HARSH Misaligned Sandbox Validations (Severe Defocus + Astigmatism + Random Stage Offset):**
  - **`um-lens-period`:** **5/5 HARSH PASS** (`0.023%–0.176%` agreement vs `1.5%` tol)
  - **`um-mems-width`:** **5/5 HARSH PASS** (`0.032%–0.917%` agreement vs `2.0%` tol, **`24–32 s`**)
  - **`um-asic-m4-width`:** **8/10 HARSH PASS** (`0.056%–1.156%` agreement) · **`um-mems-gap`:** **9/15 HARSH PASS** (`0.132%–1.466%`)
- **Automated Verification:** **24/24 unit tests** passing (`pytest`) covering state gates, raw 16-bit edge/rim/tilt/lattice physics, and blur diagnostics.
