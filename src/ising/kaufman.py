"""Kaufman's exact partition function of the L x L torus (Krauth Exercise 5.9).

Enumeration stops at L = 6.  Kaufman (1949) found the partition function of
any finite lattice with periodic boundaries as a sum of four products:

    Z = (1/2) (2 sinh 2b)^(N/2) [  prod_k 2 cosh(L g(2k+1) / 2)
                                 + prod_k 2 sinh(L g(2k+1) / 2)
                                 + prod_k 2 cosh(L g(2k) / 2)
                                 + prod_k 2 sinh(L g(2k) / 2)  ]

with b = beta, N = L^2, k = 0, ..., L - 1, and

    g(0) = 2b + ln tanh b,
    cosh g(j) = cosh(2b)^2 / sinh(2b) - cos(pi j / L)   for j >= 1.

g(0) is negative above T_c and zero at T_c; every other g(j) is positive.

The products overflow ordinary floating point already at moderate L, and the
four terms cancel in part, so everything is evaluated with mpmath in 50-digit
arithmetic.  The energy and the specific heat are derivatives of ln Z with
respect to beta, taken numerically at that precision.
"""

import mpmath as mp

DPS = 50  # decimal digits used in every calculation of this module


def _gammas(L, beta):
    c = mp.cosh(2 * beta) ** 2 / mp.sinh(2 * beta)
    gammas = [2 * beta + mp.log(mp.tanh(beta))]
    for j in range(1, 2 * L):
        gammas.append(mp.acosh(c - mp.cos(mp.pi * j / L)))
    return gammas


def _partition_function(L, beta):
    """Z at the working precision of the caller."""
    g = _gammas(L, beta)
    half = mp.mpf(L) / 2
    odd_cosh = odd_sinh = even_cosh = even_sinh = mp.mpf(1)
    for k in range(L):
        odd_cosh *= 2 * mp.cosh(half * g[2 * k + 1])
        odd_sinh *= 2 * mp.sinh(half * g[2 * k + 1])
        even_cosh *= 2 * mp.cosh(half * g[2 * k])
        even_sinh *= 2 * mp.sinh(half * g[2 * k])
    prefactor = (2 * mp.sinh(2 * beta)) ** (mp.mpf(L * L) / 2) / 2
    return prefactor * (odd_cosh + odd_sinh + even_cosh + even_sinh)


def partition_function(L, beta):
    """Z of the periodic L x L lattice at inverse temperature beta, as an mpmath number."""
    with mp.workdps(DPS):
        return _partition_function(L, mp.mpf(beta))


def log_partition(L, beta):
    """ln Z of the periodic L x L lattice, as an mpmath number."""
    with mp.workdps(DPS):
        return mp.log(_partition_function(L, mp.mpf(beta)))


def thermodynamics(L, T):
    """Exact energy per spin and specific heat per spin at temperature T, for any L.

    e = -(1/N) d ln Z / d beta   and   c_V = (beta^2 / N) d^2 ln Z / d beta^2.
    Same output as exact.thermodynamics, which enumerates and so stops at L = 6.
    """
    with mp.workdps(DPS):
        beta = 1 / mp.mpf(T)
        n_sites = L * L

        def ln_z(b):
            return mp.log(_partition_function(L, b))

        first = mp.diff(ln_z, beta, 1)
        second = mp.diff(ln_z, beta, 2)
        return float(-first / n_sites), float(beta**2 * second / n_sites)