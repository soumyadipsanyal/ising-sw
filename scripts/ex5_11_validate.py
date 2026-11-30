"""Exercise 5.11: test the cluster algorithm against exact enumeration.

Same comparison as scripts/ex5_10_validate.py, for the cluster algorithm
(Krauth Alg. 5.9). Writes results/ex5_11_validation.md.

    python scripts/ex5_11_validate.py
    python scripts/ex5_11_validate.py --L 4 --T 2.0 --steps 2e9
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ising import T_C, cluster  # noqa: E402
from ising.runs import RESULT_DIR  # noqa: E402
from ising.validation import markdown_table, summary, validate  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--L", type=int, nargs="+", default=[4, 6], help="lattice sizes")
    parser.add_argument("--T", type=float, nargs="+", default=[1.5, 2.0, T_C, 2.5, 3.0],
                        help="temperatures")
    parser.add_argument("--steps", type=float, default=2e7, help="measured cluster steps per run")
    parser.add_argument("--blocks", type=int, default=64, help="blocks for the error bars")
    parser.add_argument("--seed", type=int, default=2027, help="random seed")
    parser.add_argument("--open", action="store_true", help="open instead of periodic boundaries")
    parser.add_argument("--out", default="ex5_11_validation.md", help="file name in results/")
    args = parser.parse_args()

    start = time.time()
    rows = validate(cluster.run, args.L, args.T, int(args.steps), seed=args.seed,
                    periodic=not args.open, n_blocks=args.blocks)
    text = (
        "# Exercise 5.11: cluster algorithm against exact enumeration\n\n"
        f"{'Open' if args.open else 'Periodic'} boundaries. {int(args.steps):,} cluster steps per run "
        f"after burn-in, split into {args.blocks} blocks. Error bars come from the spread of block "
        "means (jackknife for c_V); 'dev' is the distance from the exact value in error bars.\n\n"
        f"{markdown_table(rows)}\n\n{summary(rows)} Run time {time.time() - start:.0f} s.\n"
    )
    print(text)
    RESULT_DIR.mkdir(exist_ok=True)
    (RESULT_DIR / args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()