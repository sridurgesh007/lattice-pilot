"""Run the full pipeline on many stand-in samples and report accuracy, refusals and time.

    python -m bench.mockbench --seeds 10
The stand-in is our own model, not the organisers' simulator: passing here is necessary, not sufficient.
"""
import argparse
import tempfile
import time

from semagent.memory.recipes import validate
from semagent.pipeline.runner import Runner
from semagent.pipeline.spec import read_brief
from semagent.store.db import Store
from semagent.twin.mock import Challenge, MockClient
from semagent.twin.tracked import TrackedSession

TASKS = [("mems", "Measure the width of the electrodes of the comb drive on the MEMS die."),
         ("optics", "Measure the diameter of the pillars of the metalens.")]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--seeds", type=int, default=10)
    a.add_argument("--first", type=int, default=5000)
    o = a.parse_args()
    store = Store(tempfile.mkdtemp())
    for specimen, brief in TASKS:
        rows = []
        for seed in range(o.first, o.first + o.seeds):
            ch = Challenge(f"{specimen}-{seed}", specimen, brief, specimen, seed)
            c = MockClient([ch])
            s = c.start(ch.id)
            run = store.start_run("offline", ch.id, specimen, brief)
            t = time.time()
            try:
                out = Runner(TrackedSession(s, store, run), store, run, read_brief(brief), validate({"setup": {"detector": "bse"}}), ch.tolerance).go()
                err = None if out.value is None else (out.value - s.sp.size) / s.sp.size
                rows.append((seed, out.confident, err, out.submitted and out.submitted["score"], s.t, time.time() - t, out.reason))
            except Exception as e:
                rows.append((seed, False, None, None, s.t, time.time() - t, f"crash {type(e).__name__}: {e}"))
        ok = [r for r in rows if r[1]]
        wrong = [r for r in ok if r[2] is None or abs(r[2]) > ch.tolerance]
        print(f"\\n{specimen}: {len(ok)}/{len(rows)} submitted, {len(wrong)} of those wrong")
        for r in rows:
            e = "  -  " if r[2] is None else f"{100 * r[2]:+6.2f}%"
            print(f"  seed {r[0]}  {'submit' if r[1] else 'refuse'}  error {e}  score {r[3]}  sim {r[4]:5.1f}s  wall {r[5]:4.1f}s  {r[6][:70]}")


if __name__ == "__main__":
    main()
