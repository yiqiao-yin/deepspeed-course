#!/usr/bin/env python3
"""
Pick the difficulty before spending anything on the real run.

A task set every arm solves measures nothing, and so does one no arm
solves. Both produce a clean-looking table and neither can separate the
arms -- which is the failure CLAUDE.md records under "synthetic data must
carry a signal, and the summary must not lie".

This runs ONLY the floor (greedy, one sample) across difficulties, which is
the cheap end: one sample per task instead of N. The band worth publishing
in is roughly 20-70% for the small model. Below that the harness has no
successes to select among; above it there is no headroom for a harness or
a bigger model to show anything.

    uv run calibrate.py --model Qwen/Qwen3-1.7B --tasks 24

Calibrate against the model the lab actually ships. A difficulty tuned on
a different model is a guess wearing a measurement's clothes.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))

from run_experiment import require_gpu  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--tasks", type=int, default=24)
    ap.add_argument("--difficulties", default="1,2,3,4")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--output-dir", default="results")
    args = ap.parse_args()

    require_gpu()

    from harness import run_single
    from run_experiment import build_generator
    from tasks import generate_set

    print(f"\n  calibrating {args.model} on {args.tasks} tasks per level\n")
    gen, peak = build_generator(args.model, args)

    rows = []
    print(f"  {'difficulty':>10} {'solve rate':>11} {'solved':>8}   band")
    for d in [int(x) for x in args.difficulties.split(",")]:
        tasks = generate_set(args.tasks, seed=args.seed, difficulty=d)
        res = run_single(tasks, gen, f"d{d}")
        band = ("TOO EASY" if res.solve_rate > 0.70 else
                "TOO HARD" if res.solve_rate < 0.20 else "usable")
        rows.append({"difficulty": d, "solve_rate": res.solve_rate,
                     "solved": res.solved, "total": res.total, "band": band})
        print(f"  {d:>10} {res.solve_rate:>10.1%} "
              f"{res.solved:>4}/{res.total:<3} {band}")

    usable = [r for r in rows if r["band"] == "usable"]
    print()
    if usable:
        pick = min(usable, key=lambda r: abs(r["solve_rate"] - 0.40))
        print(f"  PICK difficulty {pick['difficulty']} "
              f"({pick['solve_rate']:.1%}) -- closest to 40%, which leaves")
        print("  room both for a harness to climb and for a floor to exist.")
    else:
        print("  NOTHING USABLE. Every level is saturated or hopeless, so the")
        print("  experiment cannot separate the arms. Widen the generator")
        print("  rather than publishing a run that had no resolution.")

    out = pathlib.Path(args.output_dir)
    out.mkdir(exist_ok=True)
    path = out / f"calibration_{args.model.split('/')[-1]}.json"
    path.write_text(json.dumps(
        {"model": args.model, "tasks_per_level": args.tasks,
         "seed": args.seed, "peak_gb": peak(), "rows": rows}, indent=2))
    print(f"\n  wrote {path}\n")


if __name__ == "__main__":
    main()
