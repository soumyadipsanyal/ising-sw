"""Cluster algorithm for the Ising model (Krauth Alg. 5.9, Exercise 5.11).

This is the Wolff algorithm.  Each step starts a cluster C at a random site
j and grows it in generations: every site k in the current frontier F_old
tries to add each neighbour l that has the same spin and is not yet in C,
with probability p = 1 - exp(-2 beta).  Sites added form the next frontier
F_new.  When no site is added, the whole cluster is flipped.  Every step is
accepted.

As Exercise 5.11 suggests, C, F_old and F_new are plain arrays and cluster
membership is a lookup in a boolean array, so checking "l in C" costs O(1)
instead of a search through the cluster.
"""

import numpy as np
from numba import njit

from .lattice import energy, magnetisation, neighbour_table, random_spins
from .metropolis import seed
from .stats import Result


def bond_probability(beta):
    """Probability p = 1 - exp(-2 beta) of adding an aligned neighbour (J = 1)."""
    return 1.0 - np.exp(-2.0 * beta)


@njit(cache=True)
def _wolff(spins, nbr, p, n_blocks, block_len, E, M, series,
           in_cluster, cluster, f_old, f_new):
    n_sites = spins.shape[0]
    blocks = np.zeros((n_blocks, 5))
    record = series.shape[0] > 0
    total_size = 0
    t = 0
    for b in range(n_blocks):
        for _ in range(block_len):
            j = np.random.randint(0, n_sites)
            s = spins[j]
            in_cluster[j] = True
            cluster[0] = j
            size = 1
            f_old[0] = j
            n_old = 1
            while n_old > 0:
                n_new = 0
                for a in range(n_old):
                    k = f_old[a]
                    for d in range(4):
                        neighbour = nbr[k, d]
                        if neighbour >= 0 and spins[neighbour] == s and not in_cluster[neighbour]:
                            if np.random.random() < p:
                                in_cluster[neighbour] = True
                                cluster[size] = neighbour
                                size += 1
                                f_new[n_new] = neighbour
                                n_new += 1
                f_old, f_new = f_new, f_old
                n_old = n_new
            # Only bonds that cross the cluster boundary change energy:
            # each changes by 2 s s_l, where l is the site outside the cluster.
            boundary = 0
            for a in range(size):
                k = cluster[a]
                for d in range(4):
                    neighbour = nbr[k, d]
                    if neighbour >= 0 and not in_cluster[neighbour]:
                        boundary += spins[neighbour]
            E += 2 * s * boundary
            M -= 2 * s * size
            for a in range(size):
                k = cluster[a]
                spins[k] = -s
                in_cluster[k] = False
            total_size += size
            e = E / n_sites
            m = M / n_sites
            blocks[b, 0] += e
            blocks[b, 1] += e * e
            blocks[b, 2] += abs(m)
            blocks[b, 3] += m * m
            blocks[b, 4] += m * m * m * m
            if record:
                series[t, 0] = E
                series[t, 1] = M
                series[t, 2] = size
            t += 1
        for c in range(5):
            blocks[b, c] /= block_len
    return blocks, E, M, total_size


def run(L, T, n_steps, n_burn=None, n_blocks=64, seed_value=None, periodic=True,
        spins=None, record=False):
    """Run the cluster algorithm on an L x L lattice at temperature T.

    n_steps    measured cluster steps, split into n_blocks equal blocks
    n_burn     steps discarded first (default: a tenth of n_steps, at least 1000)
    spins      starting configuration (default: random); it is not modified
    record     also return E, M and the cluster size after every step in info["series"]

    One cluster step flips <|C|> spins on average, so it is worth
    <|C|> / N sweeps; info["sweeps_per_step"] gives that ratio.
    """
    beta = 1.0 / T
    nbr = neighbour_table(L, L, periodic)
    n_sites = L * L
    rng = np.random.default_rng(seed_value)
    if seed_value is not None:
        seed(seed_value)
    spins = random_spins(n_sites, rng) if spins is None else np.array(spins, dtype=np.int8)
    p = bond_probability(beta)
    E, M = energy(spins, nbr), magnetisation(spins)
    in_cluster = np.zeros(n_sites, dtype=np.bool_)
    work = [np.zeros(n_sites, dtype=np.int64) for _ in range(3)]
    no_series = np.zeros((0, 3), dtype=np.int64)

    if n_burn is None:
        n_burn = max(1000, n_steps // 10)
    if n_burn > 0:
        _, E, M, _ = _wolff(spins, nbr, p, 1, n_burn, E, M, no_series, in_cluster, *work)

    block_len = max(1, n_steps // n_blocks)
    series = np.zeros((n_blocks * block_len, 3), dtype=np.int64) if record else no_series
    blocks, E, M, total_size = _wolff(spins, nbr, p, n_blocks, block_len, E, M, series,
                                      in_cluster, *work)

    if E != energy(spins, nbr) or M != magnetisation(spins):
        raise RuntimeError("tracked E or M disagrees with the final configuration")
    steps = n_blocks * block_len
    mean_size = total_size / steps
    info = {"algorithm": "wolff", "steps": steps, "burn_in": n_burn,
            "mean_cluster_size": mean_size, "sweeps_per_step": mean_size / n_sites}
    if record:
        info["series"] = series
    return Result(blocks, beta, n_sites, spins, info)