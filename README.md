# SEM Agent

An agent for the **Universal SEM Metrology** challenge of Microscopy Hackathon 3. It reads a measurement request, operates
the Virtual SEM, measures, checks itself, and submits only when two magnifications agree. Every step is recorded, and
recipes and past runs are remembered.

## Documentation

- [User guide](docs/USER_GUIDE.md): how to use the console, with screenshots of every feature.
- [Developer guide](docs/DEVELOPER_GUIDE.md): architecture, pipeline, database, memory, agent tools, SAM and how to extend it.

## Run it

Needs Python 3.11 (tested; 3.10 or later should work) and git. On macOS or Linux, use `.venv/bin/python` instead of
`.venv/Scripts/python`.

```
git clone https://github.com/sridurgesh007/lattice-pilot.git
cd lattice-pilot
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install -e . --no-deps
.venv/Scripts/python -m pytest
.venv/Scripts/python -m semagent.ui.server        # then open http://127.0.0.1:8780
```

With no settings, everything runs against an **offline stand-in microscope** (`semagent/twin/mock.py`).
To use the real server and Claude, set these **in your own terminal**. Never put them in a file or a chat.

| Variable | For |
|---|---|
| `SEMTWIN_URL`, `SEMTWIN_KEY` | The organisers' Virtual SEM server (needs an invite) |
| `ANTHROPIC_API_KEY` | Claude |

Check the method on many stand-in samples: `.venv/Scripts/python -m bench.mockbench --seeds 10`

## What is where

| Folder | Contents |
|---|---|
| `semagent/twin/` | Stand-in microscope, real-server connection with retries, and the step recorder |
| `semagent/store/` | SQLite database: chats, runs, steps, pictures, recipes, episodes, lessons |
| `semagent/memory/` | Recipe choice from evidence, episodic recall, lessons, and the size-limited context for Claude |
| `semagent/pipeline/` | Reading the request, contrast, focus, finding, measuring on raw pixels, self-check |
| `semagent/agent/` | Claude's tools and conversation loop |
| `semagent/ui/` | The console: chat with pictures, step timeline, failure navigation, memory |

## Honest status

- **Tested only on our own stand-in**, not yet on the organisers' simulator. Its specimens and physics are our models.
  Defaults such as the backscatter detector must be checked in the real sandbox.
- On the stand-in: 15 of 20 new samples were submitted, **all within tolerance**; 5 were refused, never guessed.
- Claude's loop is tested with scripted replies only, until an API key is set.
- Measures widths, gaps and diameters. Pitch, tilted views and charging are not handled yet.

## Licences

Our code: choose before publishing. The `semtwin` client is CeCILL-B, by Diogo Aguiam and Joana Santos (INL).

## Regions of interest, annotation and SAM

A person (in the console's *Annotate* screen) and the agent (through its tools) use the same calls:
box, polygon, include/exclude points, *Find outline*, *Go there*, *Measure here*. Agent and SAM shapes stay drafts; only a
person accepts or rejects. Every annotation is a step in the run's trajectory, and revisions are new versions, never edits.

- **Masks** are stored as COCO run-length encoding (pycocotools), so *Export accepted (COCO)* opens in CVAT or Label Studio.
- **SAM finds, edge fitting measures.** Outlines choose the region; numbers always come from the raw 16-bit picture.
- **Go there** centres the region, zooms so it fills 60% of the view, focuses, and checks the arrival by matching. It reports
  *confirmed*, *ambiguous* (a repeating pattern) or *not confirmed*, and corrects one stage slip.
- **Measure here** then zooms inside the region until features span enough pixels. Features under 8 px are never "sure".

### SAM 2.1 (optional; the classical outline works without it)

SAM runs in its own environment so PyTorch never loads into the console. It reuses an existing CUDA PyTorch (2.5.1):

```powershell
<python-with-torch> -m venv --system-site-packages .venv-sam
$env:SAM2_BUILD_CUDA = "0"; .\.venv-sam\Scripts\python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
curl.exe -L -o models\sam2\sam2.1_hiera_tiny.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

Use Meta's GitHub repository, pinned in `.sam2-commit`. **The `sam2` package on PyPI is not published by Meta.**
Set `SEMAGENT_SAM=off` to force the classical method.

**Fine-tuning** trains only SAM's mask decoder, from outlines a person accepted, in the background (about 10 s on an RTX 3060).
It needs 12 accepted outlines from at least 2 runs. The newest run is held out and tested with the boxes people actually drew.
The console shows original against candidate on that run; a person switches, and can switch back with one click.
