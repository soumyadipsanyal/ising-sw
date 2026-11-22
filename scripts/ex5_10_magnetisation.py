"""Exercise 5.10: average absolute magnetisation against temperature.

Runs local Metropolis for several lattice sizes and plots <|m|> against T
(compare Krauth's Fig. 5.16), with the exact curves for 4x4 and 6x6 from
enumeration and Onsager's magnetisation of the infinite lattice.  Near T_c
the autocorrelation time of Metropolis grows like L^2.17, so runs there are
longer.  Writes figures/ex5_10_abs_magnetisation.png and
results/ex5_10_abs_magnetisation.csv.

    python scripts/ex5_10_magnetisation.py
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ising import T_C, exact, metropolis  # noqa: E402
from ising.runs import FIGURE_DIR, RESULT_DIR, temperature_grid  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--L", type=int, nargs="+", default=[4, 8, 16, 32], help="lattice sizes")
    parser.add_argument("--Tmin", type=float, default=1.0)
    parser.add_argument("--Tmax", type=float, default=4.0)
    parser.add_argument("--dT", type=float, default=0.1)
    parser.add_argument("--sweeps", type=float, default=2e5, help="measured sweeps per run")
    parser.add_argument("--sweeps-near-tc", type=float, default=1e6,
                        help="measured sweeps when |T - T_c| < --window")
    parser.add_argument("--window", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=510)
    args = parser.parse_args()

    start = time.time()
    temperatures = temperature_grid(args.Tmin, args.Tmax, args.dT)
    rows = []
    for i, L in enumerate(args.L):
        for j, T in enumerate(temperatures):
            near = abs(T - T_C) < args.window
            n = int(args.sweeps_near_tc if near else args.sweeps)
            result = metropolis.run(L, T, n, seed_value=args.seed + 1000 * i + j)
            m, m_err = result.abs_magnetisation()
            rows.append({"L": L, "T": T, "sweeps": n, "abs_m": m, "abs_m_err": m_err,
                         "acceptance": result.info["acceptance"]})
        print(f"L = {L} done after {time.time() - start:.0f} s", flush=True)

    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / "ex5_10_abs_magnetisation.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    T_fine = np.linspace(args.Tmin, args.Tmax, 301)
    ax.plot(T_fine, exact.onsager_magnetisation(T_fine), color="black", lw=1,
            label="Onsager, infinite lattice")
    for k, L in enumerate(args.L):
        colour = f"C{k}"
        sel = [r for r in rows if r["L"] == L]
        ax.errorbar([r["T"] for r in sel], [r["abs_m"] for r in sel],
                    yerr=[r["abs_m_err"] for r in sel], fmt="o", ms=3.5, color=colour,
                    capsize=2, label=f"Metropolis, L = {L}")
        if L <= 6:
            exact_m = [exact.magnetisation_moments(L, T)["abs_m"] for T in T_fine]
            ax.plot(T_fine, exact_m, color=colour, lw=1, ls="--", label=f"exact, L = {L}")
    ax.axvline(T_C, color="grey", lw=0.8, ls=":")
    ax.text(T_C + 0.03, 0.05, "T$_c$", color="grey")
    ax.set_xlabel("temperature T")
    ax.set_ylabel("average absolute magnetisation ⟨|m|⟩")
    ax.set_title("⟨|m|⟩ sharpens towards Onsager's curve as L grows")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    FIGURE_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURE_DIR / "ex5_10_abs_magnetisation.png", dpi=150)
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
