"""Exact dynamics of the local algorithms on small lattices.

One update of local Metropolis or of the heat bath picks a site at random
and flips its spin s with a probability that depends only on s*h, where h is
the sum of the neighbouring spins.  The transition matrix P of this Markov
chain has 2^N rows, but it never has to be stored: applying it to a vector
takes N terms per configuration.

Two facts make the matrix symmetric and halve the work:

* Detailed balance.  With D the diagonal matrix of Boltzmann weights,
  S = D^(1/2) P D^(-1/2) is symmetric and has the eigenvalues of P.  Its
  entry between two configurations a and b that differ by one spin is
  sqrt(P_ab P_ba).
* Flipping all spins commutes with P, so every eigenvector is even or odd
  under that flip.  Each sector needs only the 2^(N-1) configurations whose
  last spin is down.

The largest eigenvalue lambda < 1 of a sector gives its relaxation time,
tau = -1 / (N ln lambda) sweeps.  The odd sector holds the slowest mode of
all, the sign of the magnetisation.  Nightingale and Blöte (1996) published
these eigenvalues for the heat bath at T_c, which checks the construction.
"""

import numpy as np
from numba import njit, prange
from scipy.sparse.linalg import LinearOperator, eigsh

from .lattice import T_C, neighbour_table

RULES = ("metropolis", "heat bath")
ODD, EVEN = -1, 1
THREADS_FROM = 1 << 14  # sector size from which the product S x runs on several threads


def flip_probability(rule, beta):
    """Probability of flipping the chosen spin, indexed by s*h + 4 for s*h = -4, ..., 4."""
    dE = 2.0 * np.arange(-4, 5)  # the flip changes the energy by 2 s h
    if rule == "metropolis":
        return np.minimum(1.0, np.exp(-beta * dE))
    if rule == "heat bath":
        return 1.0 / (1.0 + np.exp(beta * dE))
    raise ValueError(f"unknown rule {rule!r}")


def _rates(L, rule, beta):
    """Neighbour table, flip probabilities and symmetrised weights, both divided by N."""
    n_sites = L * L
    p = flip_probability(rule, beta)
    w = np.sqrt(p * p[::-1])  # sqrt(P_ab P_ba): the reverse flip has s*h of the opposite sign
    return neighbour_table(L), p / n_sites, w / n_sites


@njit(cache=True)
def _row(a, x, nbr, p, w, parity):
    """Entry a of S x in one sector.  Bit k of the index a is 1 when spin k is up."""
    n_sites = nbr.shape[0]
    half = 1 << (n_sites - 1)
    mask = (1 << n_sites) - 1
    stay = 1.0
    moved = 0.0
    for k in range(n_sites):
        h = 0
        for d in range(4):
            h += 2 * ((a >> nbr[k, d]) & 1) - 1
        sh = (2 * ((a >> k) & 1) - 1) * h
        stay -= p[sh + 4]
        b = a ^ (1 << k)
        if b >= half:  # the last spin went up: use the mirror image of b
            moved += parity * w[sh + 4] * x[(~b) & mask]
        else:
            moved += w[sh + 4] * x[b]
    return stay * x[a] + moved


@njit(cache=True)
def _apply_serial(x, out, nbr, p, w, parity):
    for a in range(x.size):
        out[a] = _row(a, x, nbr, p, w, parity)


@njit(parallel=True, cache=True)
def _apply_threads(x, out, nbr, p, w, parity):
    for a in prange(x.size):
        out[a] = _row(a, x, nbr, p, w, parity)


def _apply(x, out, nbr, p, w, parity):
    """out = S x in one sector.

    Threads pay off only for large sectors (L = 4 and above); for small ones,
    starting them costs more than the loop itself.
    """
    if x.size >= THREADS_FROM:
        _apply_threads(x, out, nbr, p, w, parity)
    else:
        _apply_serial(x, out, nbr, p, w, parity)


def eigenvalues(L, rule, parity, k=2, beta=1.0 / T_C):
    """The k largest eigenvalues of the transition matrix in one sector, largest first.

    parity is ODD or EVEN.  In the even sector the first eigenvalue is 1, the
    stationary distribution.  Small sectors are diagonalised in full; larger
    ones use Lanczos iteration, which needs only products of S with a vector.
    """
    nbr, p, w = _rates(L, rule, beta)
    half = 1 << (L * L - 1)
    out = np.zeros(half)

    def matvec(x):
        _apply(np.ascontiguousarray(x, dtype=np.float64).ravel(), out, nbr, p, w, float(parity))
        return out.copy()

    if half <= 512:
        S = np.column_stack([matvec(column) for column in np.eye(half)])
        return np.sort(np.linalg.eigvalsh((S + S.T) / 2))[::-1][:k]
    operator = LinearOperator((half, half), matvec=matvec, dtype=np.float64)
    start = np.random.default_rng(0).normal(size=half)
    values = eigsh(operator, k=k, which="LA", ncv=12 if half > 10**6 else 24, tol=1e-14,
                   v0=start, return_eigenvectors=False)
    return np.sort(values)[::-1]


def relaxation_time(L, rule, parity=ODD, beta=1.0 / T_C):
    """Slowest relaxation time of one sector, in sweeps: -1 / (N ln lambda)."""
    values = eigenvalues(L, rule, parity, k=2, beta=beta)
    slowest = values[0] if parity == ODD else values[1]
    return -1.0 / (L * L * np.log(slowest))