"""What Claude is shown: always the essentials, then as much detail as fits, never more than the budget.

Order of priority (lowest goes first when space runs out):
  1. the task, the answer format, the budget left           (always)
  2. the chosen recipe, in short                             (always)
  3. every recent problem, with its step ID                  (always, up to 6)
  4. the last steps, word for word                           (up to 8)
  5. approved lessons and recalled episodes                  (up to 3 each)
  6. everything older, folded into one line per kind of call
Every item carries its ID, so Claude can ask for the full record of any step.
"""
from __future__ import annotations

import json
from collections import Counter

LIMIT_CHARS = 12000


def _short(v, n=160) -> str:
    s = json.dumps(v, default=str, separators=(",", ":")) if not isinstance(v, str) else v
    return s if len(s) <= n else s[: n - 1] + "…"


def step_line(s: dict) -> str:
    mark = {"ok": "", "warn": " [WARN]", "error": " [ERROR]"}[s["status"]]
    why = f" because {s['reason'][:80]}" if s.get("reason") else ""
    return f"{s['id']} #{s['seq']} {s['actor']}:{s['name']}{mark} in={_short(s['input'], 90)} out={_short(s['output'], 120)}{why}"


def build(task: dict, recipe: dict | None, steps: list[dict], lessons: list[dict], episodes: list[dict],
          limit: int = LIMIT_CHARS) -> tuple[str, list[str]]:
    must = ["## Task", _short(task, 1500)]
    if recipe:
        must += ["## Recipe", _short(recipe, 1200)]
    problems = [s for s in steps if s["status"] != "ok"][-6:]
    if problems:
        must += ["## Recent problems"] + [step_line(s) for s in problems]
    optional = []
    recent = steps[-8:]
    older = steps[:-8]
    if older:
        counts = Counter(f"{s['name']}" for s in older)
        optional.append(("## Earlier steps, folded", [f"{len(older)} steps: " + ", ".join(f"{n}×{k}" for k, n in counts.most_common())
                                                       + f" (first {older[0]['id']}, last {older[-1]['id']})"]))
    optional.append(("## Last steps", [step_line(s) for s in recent]))
    if lessons:
        optional.append(("## Approved lessons", [f"{x['id']}: {x['text']}" for x in lessons[:3]]))
    if episodes:
        optional.append(("## Similar past runs", [f"{e['id']} (run {e['run']}): {e['summary']}" for e in episodes[:3]]))
    text = "\n".join(must)
    for title, lines in sorted(optional, key=lambda o: ["## Last steps", "## Approved lessons", "## Similar past runs",
                                                         "## Earlier steps, folded"].index(o[0])):
        block = "\n".join([title, *lines])
        if len(text) + len(block) + 1 > limit:
            # keep the newest lines that still fit
            keep = []
            for line in reversed(lines):
                if len(text) + len(title) + sum(len(k) + 1 for k in keep) + len(line) + 2 > limit:
                    break
                keep.insert(0, line)
            if keep:
                text += "\n" + "\n".join([title + " (cut to fit)", *keep])
            continue
        text += "\n" + block
    ids = sorted({w for w in text.replace("(", " ").replace(")", " ").replace(":", " ").split() if w[:4] in ("stp_", "epi_", "les_", "run_", "rec_")})
    return text[:limit], ids
