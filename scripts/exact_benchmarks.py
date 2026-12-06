"""Exact benchmarks from Kaufman's formula (Exercise 5.9).

1. Kaufman's formula against exact enumeration on L = 2, 3, 4 and 6.
2. Energy and specific heat at T_c up to L = 512.  The energy tends to
   Onsager's -sqrt(2), and the specific heat grows by (8/pi) K_c^2 ln 2 =
   0.3428 each time L doubles (Ferdinand and Fisher 1969).
3. A figure: the specific heat against T for several L, and its value at
   T_c against L.

Writes results/exact_benchmarks.md and figures/specific_heat_exact.png.

    python scripts/exact_benchmarks.py
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ising import T_C, exact, kaufman  # noqa: E402
from ising.runs import FIGURE_DIR, RESULT_DIR  # noqa: E402

DOUBLING = 8 / np.pi / T_C**2 * np.log(2)  # growth of c(T_c) when L doubles, for large L


def against_enumeration(sizes, temperatures):
    lines = ["| L | T | e, Kaufman | minus enumeration | c_V, Kaufman | minus enumeration |",
             "| --- | --- | --- | --- | --- | --- |"]
    worst = 0.0
    for L in sizes:
        for T in temperatures:
            e, c = kaufman.thermodynamics(L, T)
            e_enum, c_enum = exact.thermodynamics(L, T)
            worst = max(worst, abs(e - e_enum), abs(c - c_enum))
            lines.append(f"| {L} | {T:.4f} | {e:.12f} | {e - e_enum:+.1e} | {c:.12f} | {c - c_enum:+.1e} |")
    return "\n".join(lines), worst


def at_critical_temperature(sizes):
    lines = ["| L | e | e + sqrt(2) | c_V | c_V(L) - c_V(L/2) |", "| --- | --- | --- | --- | --- |"]
    values = {L: kaufman.thermodynamics(L, T_C) for L in sizes}
    for L in sizes:
        e, c = values[L]
        step = f"{c - values[L // 2][1]:.5f}" if L // 2 in values else ""
        lines.append(f"| {L} | {e:.10f} | {e + np.sqrt(2):+.6f} | {c:.10f} | {step} |")
    return "\n".join(lines), values


def plot(args, critical):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    temperatures = np.linspace(args.Tmin, args.Tmax, args.points)
    for k, L in enumerate(args.L):
        left.plot(temperatures, [kaufman.thermodynamics(L, T)[1] for T in temperatures],
                  color=f"C{k}", lw=1.2, label=f"L = {L}")
    left.axvline(T_C, color="grey", lw=0.8, ls=":")
    left.set_xlabel("temperature T")
    left.set_ylabel("specific heat per spin c$_V$")
    left.set_title("Exact specific heat of the L x L torus")
    left.legend(fontsize=8, frameon=False)

    sizes = np.array(sorted(critical))
    c = np.array([critical[L][1] for L in sizes])
    right.semilogx(sizes, c, "o", ms=4, color="black", label="Kaufman's formula")
    slope = 8 / np.pi / T_C**2
    right.semilogx(sizes, c[-1] + slope * np.log(sizes / sizes[-1]), color="C3", lw=1,
                   label="slope (8/$\\pi$) K$_c^2$ = 0.4945")
    right.set_xlabel("lattice size L")
    right.set_ylabel("c$_V$ at T$_c$")
    right.set_title("The peak grows like ln L")
    right.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    FIGURE_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURE_DIR / "specific_heat_exact.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--L", type=int, nargs="+", default=[4, 8, 16, 32, 64],
                        help="lattice sizes of the curves in the figure")
    parser.add_argument("--Lmax", type=int, default=512, help="largest size in the table at T_c")
    parser.add_argument("--Tmin", type=float, default=1.8)
    parser.add_argument("--Tmax", type=float, default=2.8)
    parser.add_argument("--points", type=int, default=201, help="temperatures per curve")
    args = parser.parse_args()

    start = time.time()
    comparison, worst = against_enumeration([2, 3, 4, 6], [1.5, 2.0, T_C, 2.5, 3.5])
    sizes = [2**k for k in range(2, int(np.log2(args.Lmax)) + 1)]
    table, critical = at_critical_temperature(sizes)
    plot(args, critical)
    text = (
        "# Exact benchmarks from Kaufman's formula\n\n"
        "All values are per spin, on the periodic L x L lattice, with J = 1.\n\n"
        "## Kaufman's formula against enumeration\n\n"
        f"{comparison}\n\nLargest difference: {worst:.1e}.\n\n"
        "## At the critical temperature\n\n"
        f"{table}\n\n"
        f"For large L the last column tends to (8/pi) K_c^2 ln 2 = {DOUBLING:.5f} "
        "(Ferdinand and Fisher 1969), and e tends to -sqrt(2).\n\n"
        f"Run time {time.time() - start:.0f} s.\n"
    )
    print(text)
    RESULT_DIR.mkdir(exist_ok=True)
    (RESULT_DIR / "exact_benchmarks.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()