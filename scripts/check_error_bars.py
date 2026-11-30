"""Check the error bars: are they the right size, and is there any bias?

A single run whose result lies two error bars from the exact value proves
nothing: that happens in about 1 run in 20. This script repeats a short run
many times with independent seeds and asks two questions:

* bias: does the mean over all runs agree with the exact value?
* calibration: is the spread of the run results equal to the error bar
  that each run reports? (The ratio should be close to 1.)

Writes results/error_bar_check.md.

    python scripts/check_error_bars.py
    python scripts/check_error_bars.py --runs 200 --T 3.0
    python scripts/check_error_bars.py --T 1.5 --runs 60 --seed 50000 --out error_bar_check_T1.5.md
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from ising import cluster, exact, metropolis  # noqa: E402
from ising.runs import RESULT_DIR  # noqa: E402


def check(name, run, L, T, n, runs, seed):
    e_exact, c_exact = exact.thermodynamics(L, T)
    values = {"e": [], "e_err": [], "c": [], "c_err": []}
    for i in range(runs):
        result = run(L, T, n, seed_value=seed + i)
        e, e_err = result.energy()
        c, c_err = result.specific_heat()
        for key, v in (("e", e), ("e_err", e_err), ("c", c), ("c_err", c_err)):
            values[key].append(v)
    rows = []
    for q, target in (("e", e_exact), ("c", c_exact)):
        x, err = np.array(values[q]), np.array(values[q + "_err"])
        mean_err = x.std(ddof=1) / np.sqrt(runs)
        rows.append(
            f"| {name} | {L} | {T:.4f} | {'c_V' if q == 'c' else 'e'} | {runs} | "
            f"{(x.mean() - target):+.2e} ± {mean_err:.1e} | {(x.mean() - target) / mean_err:+.1f} | "
            f"{x.std(ddof=1) / err.mean():.2f} | {np.mean(np.abs(x - target) > 2 * err):.2f} |"
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--L", type=int, default=4)
    parser.add_argument("--T", type=float, nargs="+", default=[1.5, 3.0])
    parser.add_argument("--runs", type=int, default=50, help="independent runs per case")
    parser.add_argument("--n", type=float, default=2e6, help="sweeps or cluster steps per run")
    parser.add_argument("--seed", type=int, default=40000)
    parser.add_argument("--out", default="error_bar_check.md", help="file name in results/")
    args = parser.parse_args()

    start = time.time()
    lines = [
        "| algorithm | L | T | quantity | runs | mean of runs minus exact | in errors of the mean | "
        "spread / reported error | fraction beyond 2 errors |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, run in (("Metropolis", metropolis.run), ("cluster", cluster.run)):
        for j, T in enumerate(args.T):
            lines += check(name, run, args.L, T, int(args.n), args.runs, args.seed + 10000 * j)
    text = (
        "# Error-bar check\n\n"
        f"Each case repeats a run of {int(args.n):,} sweeps (Metropolis) or cluster steps with "
        f"{args.runs} independent seeds. Without bias, the mean of the runs agrees with the exact "
        "value within about two errors of the mean. If the error bars are the right size, the spread of the run "
        "results divided by the average reported error is close to 1, and about 5% of runs lie "
        "beyond two error bars.\n\n" + "\n".join(lines) + f"\n\nRun time {time.time() - start:.0f} s.\n"
    )
    print(text)
    RESULT_DIR.mkdir(exist_ok=True)
    (RESULT_DIR / args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()