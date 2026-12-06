import numpy as np
import pytest

from ising import T_C, exact_dynamics, metropolis
from ising.exact_dynamics import EVEN, ODD
from ising.lattice import energy, neighbour_table

BETA_C = 1.0 / T_C


def full_matrix(L, rule, beta=BETA_C):
    """Brute force: the 2^N x 2^N transition matrix, its Boltzmann weights, and E and M."""
    n_sites = L * L
    nbr = neighbour_table(L)
    p = exact_dynamics.flip_probability(rule, beta)
    P = np.zeros((2**n_sites, 2**n_sites))
    E = np.zeros(2**n_sites)
    M = np.zeros(2**n_sites)
    for a in range(2**n_sites):
        spins = 2 * ((a >> np.arange(n_sites)) & 1) - 1
        E[a] = energy(spins, nbr)
        M[a] = spins.sum()
        for k in range(n_sites):
            flip = p[spins[k] * spins[nbr[k]].sum() + 4] / n_sites
            P[a, a ^ (1 << k)] += flip
            P[a, a] += 1.0 / n_sites - flip
    weights = np.exp(-beta * (E - E.min()))
    return P, weights / weights.sum(), E, M


def test_flip_probabilities():
    assert exact_dynamics.flip_probability("metropolis", 0.4) == pytest.approx(metropolis.acceptance_table(0.4))
    heat_bath = exact_dynamics.flip_probability("heat bath", 0.4)
    assert heat_bath + heat_bath[::-1] == pytest.approx(np.ones(9))  # a flip and its reverse


@pytest.mark.parametrize("rule", exact_dynamics.RULES)
@pytest.mark.parametrize("L", [2, 3])
def test_sectors_reproduce_the_spectrum_of_the_full_matrix(L, rule):
    P, pi, _, _ = full_matrix(L, rule)
    assert P.sum(axis=1) == pytest.approx(np.ones(len(P)))
    flow = pi[:, None] * P
    assert flow == pytest.approx(flow.T, abs=1e-15)  # detailed balance
    root = np.sqrt(pi)
    full = np.sort(np.linalg.eigvalsh(root[:, None] * P / root[None, :]))[::-1]
    sectors = np.concatenate([exact_dynamics.eigenvalues(L, rule, parity, k=2 ** (L * L - 1))
                              for parity in (ODD, EVEN)])
    assert np.sort(sectors)[::-1] == pytest.approx(full, abs=1e-10)


@pytest.mark.parametrize("L, published", [(2, 0.985702260395516), (3, 0.997409385126011),
                                          (4, 0.999245567376453)])
def test_heat_bath_reproduces_nightingale_and_blote(L, published):
    """Second-largest eigenvalue of the heat-bath matrix at T_c (PRL 76, 4548, Table I).

    The table gives an uncertainty of 1e-13 (1e-12 for L = 2).
    """
    assert abs(exact_dynamics.eigenvalues(L, "heat bath", ODD)[0] - published) < 2e-14


def test_2x2_heat_bath_eigenvalue_by_hand():
    """On the 2x2 torus one heat-bath update changes M on average by -(1 - tanh 4 beta) M / 4.

    So M is an eigenvector with eigenvalue 1 - (1 - tanh 4 beta) / 4, which is 3/4 + sqrt(2)/6 at T_c.
    """
    assert exact_dynamics.eigenvalues(2, "heat bath", ODD)[0] == pytest.approx(0.75 + np.sqrt(2) / 6, abs=1e-14)
    for beta in (0.2, 0.6):
        by_hand = 1 - (1 - np.tanh(4 * beta)) / 4
        assert exact_dynamics.eigenvalues(2, "heat bath", ODD, beta=beta)[0] == pytest.approx(by_hand, abs=1e-14)


def test_even_sector_starts_with_the_stationary_distribution():
    values = exact_dynamics.eigenvalues(4, "metropolis", EVEN)
    assert values[0] == pytest.approx(1.0, abs=1e-12)
    assert values[1] < exact_dynamics.eigenvalues(4, "metropolis", ODD)[0] < 1.0


def test_relaxation_time_is_in_sweeps():
    slowest = exact_dynamics.eigenvalues(3, "metropolis", ODD)[0]
    assert exact_dynamics.relaxation_time(3, "metropolis") == pytest.approx(-1.0 / (9 * np.log(slowest)))