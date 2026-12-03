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