# Monte Carlo algorithms for the 2D Ising model

Code for a Signature Work project at Duke Kunshan University on critical slowing down in Monte Carlo algorithms for the 2D Ising model. It follows Werner Krauth, *Statistical Mechanics: Algorithms and Computations* (Oxford, 2006), chapter 5, and Krapivsky, Redner and Ben-Naim, *A Kinetic View of Statistical Physics* (Cambridge, 2010), chapter 8.

This first version covers **Exercise 5.10** (local Metropolis) and **Exercise 5.11** (the cluster algorithm). Exact enumeration of small lattices (Exercises 5.1 to 5.6) is included because every Monte Carlo result is tested against it.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest                          # 29 tests, a few seconds after the first compile
python scripts/ex5_10_validate.py         # Metropolis against exact e and c_V (about 4 min)
python scripts/ex5_10_magnetisation.py    # <|m|> against T, as in Krauth Fig. 5.16 (about 8 min)
python scripts/ex5_11_validate.py         # cluster algorithm against exact e and c_V (about 5 min)
python scripts/ex5_11_binder.py           # histograms and Binder cumulants (about 4 min)
python scripts/check_error_bars.py        # are the error bars honest? (about 4 min)
```

The scripts write tables to `results/` and figures to `figures/`. They run from the repository root without installing the package; `pip install -e .` also works. Run times are for one core of a small cloud machine. Tested with Python 3.13, NumPy 2.5 and numba 0.68.

## Layout

| File | What it does | Exercise |
| --- | --- | --- |
| `src/ising/lattice.py` | Neighbour table for periodic or open L x L lattices; E and M of a configuration | 5.1 |
| `src/ising/exact.py` | Gray-code enumeration of N(E, M); exact e, c_V, <\|m\|> and Binder cumulant | 5.2 to 5.6 |
| `src/ising/metropolis.py` | Local Metropolis with a lookup table for exp(-beta dE) | 5.10 |
| `src/ising/cluster.py` | Cluster algorithm (Krauth Alg. 5.9, the Wolff algorithm) | 5.11 |
| `src/ising/stats.py` | Error bars from block averages; jackknife for c_V and B | |
| `src/ising/validation.py` | Runs a sampler and compares it with exact enumeration | 5.10, 5.11 |
| `src/ising/runs.py` | Temperature grids and configurations saved between runs | 5.11 |
| `scripts/` | One script per table or figure (see Quick start) | 5.10, 5.11 |
| `tests/` | Unit tests, including every sampler against exact values | |
| `data/exact/counts_L6_periodic.npz` | N(E, M) for the 6x6 torus (2^36 configurations, about 4 minutes to recompute) | 5.3, 5.6 |

## How each part of the exercises is covered

**Exercise 5.10**

- Local Metropolis (Alg. 5.7): `metropolis.run`. A sweep is N attempted flips at random sites.
- Test against exact energy and specific heat: `scripts/ex5_10_validate.py`, results in `results/ex5_10_validation.md`.
- Exponentials from a table: `metropolis.acceptance_table`.
- No random number when the move goes downhill: the test `sh <= 0 or random() < acc[...]` stops before drawing one.
- <\|m\|> against T for several L: `scripts/ex5_10_magnetisation.py`, figure `figures/ex5_10_abs_magnetisation.png`.

**Exercise 5.11**

- Alg. 5.9 with C, F_old and F_new as arrays and cluster membership by lookup: `cluster.run`.
- Test against exact energy and specific heat: `scripts/ex5_11_validate.py`, results in `results/ex5_11_validation.md`.
- Each run starts from the configuration saved at the same temperature, or from random spins, and saves its final configuration for the next run: `scripts/ex5_11_binder.py` with `src/ising/runs.py`.
- Magnetisation histograms and the Binder cumulant against T, crossing near T_c: `figures/ex5_11_histograms.png` and `figures/ex5_11_binder.png`.

## Results

All results come from the scripts with their default settings and seeds.

**Agreement with exact enumeration.** On 4x4 and 6x6 tori at T = 1.5, 2.0, T_c, 2.5 and 3.0, with 2 x 10^7 sweeps or cluster steps per run, every energy lies within 0.06% of the exact value and every specific heat within 0.4% (`results/ex5_10_validation.md`, `results/ex5_11_validation.md`). The cluster algorithm has 18 of 20 results within two error bars. Metropolis has 15 of 20: four of its 4x4 energies are about two error bars low. Repeated runs with independent seeds found no bias, and error bars within about 20% of the true spread (`results/error_bar_check.md`, plus a separate 60-run check at T = 1.5), so those four are a fluctuation of the particular seeds. Krauth asks for four significant digits; the energies reach that with the defaults, and the specific heat needs runs about 100 times longer (`--sweeps 2e9`).

**Magnetisation** (`figures/ex5_10_abs_magnetisation.png`). <|m|> approaches Onsager's curve as L grows, and the 4x4 points lie on the exact 4x4 curve.

![<|m|> against T](figures/ex5_10_abs_magnetisation.png)

**Binder cumulant** (`figures/ex5_11_binder.png`). The curves for L = 16 and 32 cross at T = 2.2676, against T_c = 2.2692; L = 8 and 16 cross at 2.2627. The 4x4 points lie on the exact curve.

![Binder cumulant against T](figures/ex5_11_binder.png)

**Magnetisation histograms** (`figures/ex5_11_histograms.png`). For L = 16 the histogram has two sharp peaks at T = 2.0, two broad ones at T_c and one at T = 2.6. Cluster moves cross between the two peaks easily, which local moves cannot do below T_c.

![Magnetisation histograms](figures/ex5_11_histograms.png)

## Conventions

J = 1 and k_B = 1. Each bond is counted once in E, so the ground state of the periodic L x L lattice has E = -2N. On the periodic 2 x 2 lattice each neighbouring pair is joined by two bonds, as in Krauth's Table 5.2. The Binder cumulant is B = (3 - <m^4>/<m^2>^2) / 2, Krauth's convention: 0 for Gaussian m, 1 for m = +-1. Seeds are fixed in every script, so results reproduce exactly.

## Changes from the reference solutions

Simon Crase's published solutions to these exercises (GPL-3) were read as a reference while writing this code; none of it is copied here. Compared with them:

1. Histograms are indexed by value. The reference read energy and magnetisation values from the first run only, so a value that appeared only in later runs was labelled 0.
2. Burn-in is on by default, and the random starting configuration is not counted.
3. Cluster membership is an array lookup, not a search through a list, so large clusters near T_c no longer cost quadratic time.
4. After a cluster flip, E changes only through the bonds on the cluster boundary, so it is updated in O(cluster size) instead of being recomputed over the whole lattice.
5. Saved configurations are keyed by one fixed temperature format. The reference recomputed T as 1/beta, which turns 3.2 into 3.200000000000002 and misses the saved file.
6. Error bars are standard errors from block averages (jackknife for c_V and B), not the spread between runs.
7. Both algorithms are tested at finite temperature against exact enumeration. Every run also checks that the E and M it tracked agree with its final configuration.
8. Periodic boundaries are the default, plots need no LaTeX installation, and the inner loops are compiled with numba.

## Next steps

Heat bath and Swendsen–Wang dynamics, Kaufman's exact partition function for any L (Exercise 5.9), and autocorrelation-time analysis for the critical slowing down study.

## Acknowledgements

The exercises and algorithms are from Krauth's book, and Simon Crase's solutions were read as a reference, as described above. I wrote every file myself and checked against exact numerations. 