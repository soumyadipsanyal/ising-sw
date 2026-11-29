"""Exercise 5.11: magnetisation histograms and the Binder cumulant.

Runs the cluster algorithm on a grid of temperatures around T_c for several
lattice sizes.  As the exercise asks, each run starts from the configuration
saved by the previous run at the same temperature (data/configs/), or from
random spins if there is none, and saves its final configuration for the
next run.  Plots the Binder cumulant B(T) = (3 - <m^4>/<m^2>^2) / 2 with the
exact curves for 4x4 and 6x6; the curves for different L cross close to
T_c.  Also plots magnetisation histograms below, at and above T_c.

Writes figures/ex5_11_binder.png, figures/ex5_11_histograms.png and
results/ex5_11_binder.csv.

    python scripts/ex5_11_binder.py
    python scripts/ex5_11_binder.py --fresh    # ignore saved configurations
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

from ising import T_C, cluster, exact  # noqa: E402
from ising.runs import FIGURE_DIR, RESULT_DIR, load_config, save_config, temperature_grid  # noqa: E402


def binder_scan(args):
    temperatures = temperature_grid(args.Tmin, args.Tmax, args.dT)
    rows = []
    start = time.time()
    for i, L in enumerate(args.L):
        for j, T in enumerate(temperatures):
            spins = None if args.fresh else load_config("wolff", L, T)
            n_burn = 1000 if spins is not None else None  # a saved state is already in equilibrium
            result = cluster.run(L, T, int(args.steps), n_burn=n_burn, spins=spins,
                                 seed_value=args.seed + 1000 * i + j)
            save_config("wolff", L, T, result.spins)
            B, B_err = result.binder()
            rows.append({"L": L, "T": T, "steps": int(args.steps), "binder": B, "binder_err": B_err,
                         "mean_cluster_size": result.info["mean_cluster_size"],
                         "restarted_from_saved": spins is not None})
        print(f"L = {L} done after {time.time() - start:.0f} s", flush=True)
    return rows


def plot_binder(rows, args):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    T_fine = np.linspace(args.Tmin, args.Tmax, 241)
    for L, style in ((4, "--"), (6, ":")):
        ax.plot(T_fine, [exact.magnetisation_moments(L, T)["binder"] for T in T_fine],
                color="black", lw=1, ls=style, label=f"exact, L = {L}")
    for k, L in enumerate(args.L):
        sel = [r for r in rows if r["L"] == L]
        ax.errorbar([r["T"] for r in sel], [r["binder"] for r in sel],
                    yerr=[r["binder_err"] for r in sel], fmt="o-", ms=3.5, lw=1, color=f"C{k}",
                    capsize=2, label=f"cluster algorithm, L = {L}")
    ax.axvline(T_C, color="grey", lw=0.8, ls=":")
    ax.text(T_C + 0.005, ax.get_ylim()[0] + 0.02, "T$_c$", color="grey")
    ax.set_xlabel("temperature T")
    ax.set_ylabel("Binder cumulant B")
    ax.set_title("Binder cumulants for different L cross close to T$_c$")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "ex5_11_binder.png", dpi=150)


def plot_histograms(args):
    L = args.hist_L
    temperatures = (2.0, round(T_C, 4), 2.6)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=False)
    for ax, T, colour in zip(axes, temperatures, ("C3", "C1", "C0")):
        result = cluster.run(L, T, int(args.hist_steps), seed_value=args.seed + 7, record=True)
        m = result.info["series"][:, 1] / L**2
        values, counts = np.unique(m, return_counts=True)
        ax.bar(values, counts / counts.sum(), width=1.6 / L**2, color=colour)
        ax.set_title(f"T = {T:.3f}" + (" (T$_c$)" if abs(T - T_C) < 1e-3 else ""))
        ax.set_xlabel("magnetisation per spin m")
        ax.set_xlim(-1.05, 1.05)
    axes[0].set_ylabel("probability")
    fig.suptitle(f"Magnetisation histograms, L = {L}: two peaks below T$_c$, one above", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "ex5_11_histograms.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--L", type=int, nargs="+", default=[4, 8, 16, 32], help="lattice sizes")
    parser.add_argument("--Tmin", type=float, default=2.0)
    parser.add_argument("--Tmax", type=float, default=2.6)
    parser.add_argument("--dT", type=float, default=0.025)
    parser.add_argument("--steps", type=float, default=2e5, help="measured cluster steps per run")
    parser.add_argument("--fresh", action="store_true", help="ignore saved configurations")
    parser.add_argument("--hist-L", type=int, default=16, help="lattice size for the histograms")
    parser.add_argument("--hist-steps", type=float, default=2e5)
    parser.add_argument("--seed", type=int, default=511)
    args = parser.parse_args()

    start = time.time()
    rows = binder_scan(args)
    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / "ex5_11_binder.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    FIGURE_DIR.mkdir(exist_ok=True)
    plot_binder(rows, args)
    plot_histograms(args)
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()