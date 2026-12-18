"""A5 5-Seed Misaligned Sandbox Validation Harness.

Validates a policy in data/policies.json across N seeds before allowing a scored run.
Requires 5/5 confident passes with verify_state() OK on both magnifications.

Usage:
    python scripts/validate_wave.py --challenge um-mems-width --specimen soimems --seeds 5
    python scripts/validate_wave.py --mock --challenge mems-electrode-width --specimen mems --seeds 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semagent.pipeline.executor import FastExecutor, PolicyStore
from semagent.twin.mock import MockClient, Specimen
from semagent.twin.remote import connect


def validate_challenge(challenge_id: str, specimen: str, seeds: list[int], policy_path: Path, use_mock: bool = False) -> bool:
    store = PolicyStore(policy_path)
    pol = store.get(challenge_id)
    client = MockClient() if use_mock else connect()
    if client is None:
        raise RuntimeError("Set SEMTWIN_URL and SEMTWIN_KEY in your terminal (or pass --mock).")

    passed = 0
    print(f"\n=== A5 Validation: {challenge_id} ({specimen}) across {len(seeds)} seeds ===")
    for sd in seeds:
        sess = client.session(specimen=specimen, seed=sd)
        try:
            # Reproduce hard start on mock (defocused + 512x384 + offset)
            if use_mock:
                sess.set(res="512x384", mag=300, focus=0.0112)
            ex = FastExecutor(sess, pol, auto_submit=False, is_scored=False)
            ev = ex.run()
            ok = bool(ev.get("confident"))
            err_str = ""
            if use_mock and ev.get("value") is not None:
                true_val = Specimen.make(specimen, sd).size
                rel = abs(ev["value"] - true_val) / true_val
                ok = ok and (rel <= float(pol.get("tolerance", 0.03)))
                err_str = f" | err={rel*100:.2f}%"
            status = "PASS" if ok else "FAIL"
            if ok:
                passed += 1
            val = ev.get("value")
            val_s = f"{val:.4e}" if val is not None else "None"
            print(f"  seed={sd:4d} | {status} | val={val_s} | agree={ev.get('agreement_pct')}% | wall={ev.get('wall_s')}s | writes={ev.get('writes')}{err_str}")
        finally:
            try:
                sess.close()
            except Exception:
                pass

    all_ok = passed == len(seeds)
    print(f"Result: {passed}/{len(seeds)} passed -> {'READY FOR SCORED RUN' if all_ok else 'BLOCKED (fix policy first)'}")
    if all_ok:
        store.save(challenge_id, {"validated_seeds": seeds}, author=pol.get("author", "validator"))
    return all_ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenge", required=True)
    ap.add_argument("--specimen", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--start-seed", type=int, default=101)
    ap.add_argument("--policies", default="data/policies.json")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    seed_list = list(range(args.start_seed, args.start_seed + args.seeds))
    ok = validate_challenge(args.challenge, args.specimen, seed_list, Path(args.policies), use_mock=args.mock)
    sys.exit(0 if ok else 1)
