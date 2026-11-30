"""Exercise 5.10: test local Metropolis against exact enumeration.

Compares the energy per spin and the specific heat per spin with exact
values from Gray-code enumeration (Exercises 5.3 and 5.4) on 4x4 and 6x6
lattices with periodic boundaries, and writes results/ex5_10_validation.md.

Krauth asks for agreement to four significant digits. The default run gets
the energy there in a few minutes; on 4x4 the specific heat needs about 100
times more sweeps for its fourth digit (use --sweeps 2e9 and be patient).

    python scripts/ex5_10_validate.py
    python scripts/ex5_10_validate.py --L 4 --T 2.0 --sweeps 2e9
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ising import T_C, metropolis  # noqa: E402
from ising.runs import RESULT_DIR  # noqa: E402
from ising.validation import markdown_table, summary, validate  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--L", type=int, nargs="+", default=[4, 6], help="lattice sizes")
    parser.add_argument("--T", type=float, nargs="+", default=[1.5, 2.0, T_C, 2.5, 3.0],
                        help="temperatures")
    parser.add_argument("--sweeps", type=float, default=2e7, help="measured sweeps per run")
    parser.add_argument("--blocks", type=int, default=64, help="blocks for the error bars")
    parser.add_argument("--seed", type=int, default=2026, help="random seed")
    parser.add_argument("--open", action="store_true", help="open instead of periodic boundaries")
    parser.add_argument("--out", default="ex5_10_validation.md", help="file name in results/")
    args = parser.parse_args()

    start = time.time()
    rows = validate(metropolis.run, args.L, args.T, int(args.sweeps), seed=args.seed,
                    periodic=not args.open, n_blocks=args.blocks)
    text = (
        "# Exercise 5.10: local Metropolis against exact enumeration\n\n"
        f"{'Open' if args.open else 'Periodic'} boundaries. {int(args.sweeps):,} sweeps per run "
        f"after burn-in, split into {args.blocks} blocks. Error bars come from the spread of block "
        "means (jackknife for c_V); 'dev' is the distance from the exact value in error bars.\n\n"
        f"{markdown_table(rows)}\n\n{summary(rows)} Run time {time.time() - start:.0f} s.\n"
    )
    print(text)
    RESULT_DIR.mkdir(exist_ok=True)
    (RESULT_DIR / args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
