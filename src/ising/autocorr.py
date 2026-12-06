"""Integrated autocorrelation times with automatic windowing.

Successive measurements of a Markov chain are correlated.  If x has the
autocorrelation function rho(t), a mean over n measurements has the variance
2 tau_int var(x) / n, with

    tau_int = 1/2 + sum over t >= 1 of rho(t).

So tau_int measures how many steps one independent measurement costs.  The
sum is cut at a window W, because terms beyond a few tau_int add only noise.
Following Madras and Sokal (1988), W is the smallest lag with
W >= c * tau_int(W), with c = 6, and the statistical error of the estimate is
tau_int * sqrt(2 (2W + 1) / n).

A long run does not fit in memory, so the lagged products are accumulated
chunk by chunk (class Autocovariance).  The mean is subtracted once, for the
whole run: subtracting the mean of every chunk separately would lower tau_int
by a fraction of about 12 tau_int / (chunk length).  When the mean is known
exactly, as for the magnetisation, pass it and nothing is estimated.
"""

import numpy as np


class WindowNotReached(ValueError):
    """No lag W <= max_lag satisfies W >= c * tau_int(W): the series is too short."""


def lagged_sums(x, max_lag):
    """Return s[t] = sum over i of x[i] * x[i + t], for t = 0, ..., max_lag.

    Computed with one FFT; the zero padding prevents wrap-around.
    """
    x = np.asarray(x, dtype=np.float64)
    size = 1
    while size < 2 * x.size:
        size *= 2
    f = np.fft.rfft(x, size)
    return np.fft.irfft(f * np.conj(f), size)[: max_lag + 1]


def window(rho, n, c=6.0):
    """Return (tau_int, error, W) from the autocorrelation function rho of n measurements."""
    tau = 0.5 + np.cumsum(rho[1:])
    lags = np.arange(1, rho.size)
    reached = np.nonzero(lags >= c * tau)[0]
    if reached.size == 0:
        raise WindowNotReached(f"no window up to lag {rho.size - 1}; tau_int is at least {tau[-1]:.4g}")
    i = reached[0]
    return float(tau[i]), float(tau[i] * np.sqrt(2.0 * (2 * lags[i] + 1) / n)), int(lags[i])


class Autocovariance:
    """Accumulate the autocovariance of one observable over the chunks of a run.

    max_lag   largest lag kept; every chunk must be longer than this
    mean      the exact mean if it is known (0 for the magnetisation), else None
    """

    def __init__(self, max_lag, mean=None):
        self.max_lag = int(max_lag)
        self.known_mean = mean is not None
        self.pivot = mean  # subtracted from the data, so that the sums stay small
        self.sums = np.zeros(self.max_lag + 1)  # sum of (x[i] - pivot) * (x[i + t] - pivot)
        self.pairs = np.zeros(self.max_lag + 1)  # number of pairs behind each sum
        self.total = 0.0  # sum of x[i] - pivot
        self.n = 0

    def add(self, x):
        """Add one chunk of the time series."""
        x = np.asarray(x, dtype=np.float64)
        if x.size <= self.max_lag:
            raise ValueError("a chunk must be longer than max_lag")
        if self.pivot is None:
            self.pivot = float(x.mean())
        y = x - self.pivot
        self.sums += lagged_sums(y, self.max_lag)
        self.pairs += y.size - np.arange(self.max_lag + 1)
        self.total += float(y.sum())
        self.n += y.size

    def covariance(self):
        """Autocovariance C(t) for t = 0, ..., max_lag."""
        mean = 0.0 if self.known_mean else self.total / self.n
        return self.sums / self.pairs - mean**2

    def tau_int(self, c=6.0):
        """Return (tau_int, error, W) in units of one measurement."""
        cov = self.covariance()
        return window(cov / cov[0], self.n, c)


def tau_int(x, c=6.0, max_lag=None, mean=None):
    """Return (tau_int, error, W) for a single series held in memory."""
    x = np.asarray(x)
    acc = Autocovariance(x.size // 20 if max_lag is None else max_lag, mean)
    acc.add(x)
    return acc.tau_int(c)