import numpy as np
import pytest
from scipy.signal import lfilter

from ising.autocorr import Autocovariance, WindowNotReached, lagged_sums, tau_int, window


def ar1(phi, n, seed):
    """x[t] = phi * x[t - 1] + noise.  Its rho(t) is phi^t, so tau_int = (1 + phi) / (2 (1 - phi))."""
    noise = np.random.default_rng(seed).normal(size=n + 1000)
    return lfilter([1.0], [1.0, -phi], noise)[1000:]


def test_lagged_sums_match_direct_products():
    x = np.random.default_rng(1).normal(size=50)
    direct = [np.sum(x[: 50 - t] * x[t:]) for t in range(11)]
    assert lagged_sums(x, 10) == pytest.approx(direct, abs=1e-10)


def test_window_of_a_pure_exponential():
    """rho(t) = exp(-t / 20): the window is the first W >= 6 tau_int(W), and the error follows."""
    rho = np.exp(-np.arange(2000) / 20.0)
    tau, error, W = window(rho, n=10**6)
    exact = 0.5 + 1.0 / (np.exp(1 / 20.0) - 1.0)
    assert W >= 6 * tau and W - 1 < 6 * (0.5 + rho[1:W].sum())
    assert tau == pytest.approx(exact * (1 - np.exp(-W / 20.0)), rel=2e-3)  # the tail beyond W is missing
    assert error == pytest.approx(tau * np.sqrt(2 * (2 * W + 1) / 10**6))


@pytest.mark.parametrize("phi", [0.0, 0.5, 0.9, 0.98])
def test_ar1_matches_its_exact_tau(phi):
    exact = 0.5 * (1 + phi) / (1 - phi)
    tau, error, W = tau_int(ar1(phi, 400_000, seed=int(100 * phi)), mean=0.0)
    assert abs(tau - exact) < 4 * error
    assert error < 0.08 * exact


def test_chunks_pool_to_the_answer_of_the_whole_series():
    x = ar1(0.9, 200_000, seed=7)
    whole = Autocovariance(2000, mean=0.0)
    whole.add(x)
    pooled = Autocovariance(2000, mean=0.0)
    for chunk in np.split(x, 8):
        pooled.add(chunk)
    assert pooled.n == whole.n
    assert pooled.tau_int()[0] == pytest.approx(whole.tau_int()[0], rel=5e-3)


def test_unknown_mean_is_estimated_once_for_the_whole_run():
    x = 1000.0 + ar1(0.9, 200_000, seed=8)
    acc = Autocovariance(2000)
    for chunk in np.split(x, 8):
        acc.add(chunk)
    tau, error, _ = acc.tau_int()
    assert abs(tau - 9.5) < 4 * error


def test_window_not_reached_raises():
    with pytest.raises(WindowNotReached):
        tau_int(ar1(0.999, 20_000, seed=9), max_lag=100, mean=0.0)