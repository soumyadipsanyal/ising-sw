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

================================================================================================
FILE 4 OF 4: tests/test_kaufman.py   (NEW, final)
================================================================================================
import mpmath as mp
import numpy as np
import pytest

from ising import T_C, exact, kaufman


def test_partition_function_of_the_2x2_torus():
    """Krauth's Table 5.2: N(E) = 2, 12, 2 at E = -8, 0, 8."""
    beta = mp.mpf("0.3")
    with mp.workdps(40):
        by_hand = 2 * mp.exp(8 * beta) + 12 + 2 * mp.exp(-8 * beta)
        assert abs(kaufman.partition_function(2, beta) / by_hand - 1) < mp.mpf(10) ** -30


@pytest.mark.parametrize("L", [2, 3, 4, 6])
def test_log_partition_matches_enumeration(L):
    E, g = exact.density_of_states(L)
    for T in (1.5, T_C, 3.5):
        beta = 1 / mp.mpf(T)
        with mp.workdps(40):
            by_enumeration = mp.log(sum(int(n) * mp.exp(-beta * int(e)) for e, n in zip(E, g)))
            assert abs(kaufman.log_partition(L, beta) - by_enumeration) < mp.mpf(10) ** -30


@pytest.mark.parametrize("T", [1.5, 2.0, T_C, 2.5, 3.5])
@pytest.mark.parametrize("L", [2, 3, 4, 6])
def test_thermodynamics_matches_enumeration(L, T):
    assert kaufman.thermodynamics(L, T) == pytest.approx(exact.thermodynamics(L, T), abs=1e-12)


def test_specific_heat_grows_like_ln_L_at_the_critical_temperature():
    """Ferdinand and Fisher (1969): c(L) = (8 / pi) K_c^2 ln L + ..., with K_c = 1 / T_c."""
    step = 8 / np.pi / T_C**2 * np.log(2)
    c = {L: kaufman.thermodynamics(L, T_C)[1] for L in (64, 128, 256)}
    assert c[128] - c[64] == pytest.approx(step, rel=5e-3)
    assert c[256] - c[128] == pytest.approx(step, rel=3e-3)


def test_energy_approaches_onsagers_value_at_the_critical_temperature():
    """e(T_c) = -sqrt(2) on the infinite lattice; the finite-size shift falls like 1 / L."""
    shift = {L: kaufman.thermodynamics(L, T_C)[0] + np.sqrt(2) for L in (32, 64)}
    assert shift[64] < 0
    assert shift[32] / shift[64] == pytest.approx(2.0, rel=0.01)