import pytest

from ising import T_C, exact, exact_dynamics
from ising.measure import metropolis_tau, wolff_tau


@pytest.mark.parametrize("L", [2, 3])
def test_metropolis_tau_matches_the_exact_value(L):
    """The whole chain of tools, sampler, chunks and estimator, against the transition matrix."""
    exact_tau = exact_dynamics.exact_tau_int(L, "metropolis", "M")
    r = metropolis_tau(L, T_C, n_chunks=8, chunk=64_000, seed=L)
    assert r["measurements"] == 8 * 64_000
    assert abs(r["tau"] - exact_tau) < 4 * r["tau_err"]
    assert r["tau_err"] < 0.1 * exact_tau
    assert abs(r["e"] - exact.thermodynamics(L, T_C)[0]) < 4 * r["e_err"]


def test_a_saved_run_continues_to_the_same_result(tmp_path):
    whole = metropolis_tau(4, T_C, n_chunks=4, chunk=32_000, seed=5)
    path = tmp_path / "state.pkl"
    metropolis_tau(4, T_C, n_chunks=2, chunk=32_000, seed=5, path=path)
    resumed = metropolis_tau(4, T_C, n_chunks=4, chunk=32_000, seed=5, path=path)
    for key in ("measurements", "tau", "tau_err", "window", "e", "c"):
        assert resumed[key] == whole[key]


def test_a_state_saved_by_another_run_is_refused(tmp_path):
    path = tmp_path / "state.pkl"
    metropolis_tau(4, T_C, n_chunks=1, chunk=32_000, seed=5, path=path)
    with pytest.raises(ValueError):
        metropolis_tau(4, T_C, n_chunks=2, chunk=32_000, seed=6, path=path)


def test_wolff_tau_is_reported_in_steps_and_in_sweeps():
    r = wolff_tau(4, T_C, n_chunks=4, chunk=64_000, seed=3)
    assert 0 < r["sweeps_per_step"] <= 1
    assert r["tau_sweeps"] == pytest.approx(r["tau"] * r["sweeps_per_step"])
    assert abs(r["e"] - exact.thermodynamics(4, T_C)[0]) < 4 * r["e_err"]
    assert 0.9 < r["tau"] < 1.2  # about one step on 4x4; the exact value comes with the exact cluster dynamics