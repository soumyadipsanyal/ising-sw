"""Autocorrelation times from long runs, measured chunk by chunk.

A run of 10^8 sweeps does not fit in memory, so it is split into chunks.
Each chunk restarts from the last configuration of the one before, records
E and M after every sweep (or cluster step), and adds its lagged products to
the running sums of ising.autocorr.  With a state file, everything is saved
after each chunk, so an interrupted run continues where it stopped and a
finished run can be extended.

The chunks are also dealt in turn to a few groups.  The scatter of the
groups' tau_int is a second error estimate, independent of the formula.
"""

import os
import pickle
import time

import numpy as np

from . import cluster, metropolis
from .autocorr import Autocovariance, WindowNotReached
from .runs import ROOT, temperature_label
from .stats import Result

RUN_DIR = ROOT / "data" / "runs"  # saved states; not committed


def state_path(algorithm, L, T, chunk, seed):
    """Where the state of one run is saved."""
    return RUN_DIR / f"{algorithm}_L{L}_T{temperature_label(T)}_chunk{chunk}_seed{seed}.pkl"


def _save(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with open(partial, "wb") as f:
        pickle.dump(state, f)
    os.replace(partial, path)  # the old file survives if the write is interrupted


def measure(run, L, T, n_chunks, chunk, column, mean=None, seed=0, n_groups=8, c=6.0,
            path=None, report=None):
    """Measure tau_int of one recorded observable at temperature T.

    run        metropolis.run or cluster.run
    n_chunks   number of chunks in total, including those in a saved state
    chunk      sweeps (Metropolis) or cluster steps in each chunk; lags up to chunk / 20 are kept
    column     column of info["series"]: 0 for E, 1 for M
    mean       exact mean of the observable if it is known (0 for M), else None
    seed       chunk number k uses seed + k
    n_groups   number of groups for the second error estimate
    c          window parameter of the estimator
    path       state file to continue from and save to (None: nothing is saved)
    report     called as report(chunks_done, n_chunks, seconds) after every chunk

    Returns a dictionary; tau, tau_err and window are in measurements, that is
    in sweeps for Metropolis and in cluster steps for the cluster algorithm.
    """
    key = {"run": run.__module__, "L": L, "T": T, "chunk": chunk, "column": column,
           "mean": mean, "seed": seed, "n_groups": n_groups}
    if path is not None and path.exists():
        with open(path, "rb") as f:
            state = pickle.load(f)
        if state["key"] != key:
            raise ValueError(f"{path} was saved by a different run; delete it or use another seed")
    else:
        max_lag = chunk // 20
        state = {"key": key, "done": 0, "spins": None, "seconds": 0.0, "blocks": [], "sizes": [],
                 "all": Autocovariance(max_lag, mean),
                 "groups": [Autocovariance(max_lag, mean) for _ in range(n_groups)]}

    while state["done"] < n_chunks:
        start = time.time()
        k = state["done"]
        result = run(L, T, chunk, n_burn=None if k == 0 else 0, seed_value=seed + k,
                     spins=state["spins"], record=True)
        series = result.info["series"][:, column]
        state["all"].add(series)
        state["groups"][k % n_groups].add(series)
        state["blocks"].append(result.blocks)
        state["sizes"].append(result.info.get("mean_cluster_size", float(L * L)))
        state["spins"] = result.spins
        state["done"] = k + 1
        state["seconds"] += time.time() - start
        if path is not None:
            _save(path, state)
        if report is not None:
            report(state["done"], n_chunks, state["seconds"])

    tau, tau_err, W = state["all"].tau_int(c)
    group_taus = []
    for group in state["groups"]:
        if group.n > 0:
            try:
                group_taus.append(group.tau_int(c)[0])
            except WindowNotReached:
                group_taus.append(np.nan)
    scatter = np.std(group_taus, ddof=1) / np.sqrt(len(group_taus)) if len(group_taus) > 1 else np.nan
    n_sites = L * L
    totals = Result(np.vstack(state["blocks"]), 1.0 / T, n_sites, state["spins"])
    e, e_err = totals.energy()
    c_v, c_v_err = totals.specific_heat()
    return {"L": L, "T": T, "chunks": state["done"], "measurements": state["all"].n,
            "tau": tau, "tau_err": tau_err, "window": W, "tau_scatter": float(scatter),
            "sweeps_per_step": float(np.mean(state["sizes"])) / n_sites,
            "e": e, "e_err": e_err, "c": c_v, "c_err": c_v_err, "seconds": state["seconds"]}


def metropolis_tau(L, T, n_chunks, chunk=2_000_000, **options):
    """tau_int of the magnetisation M under local Metropolis, in sweeps.

    The sign of M is the slowest mode of a local algorithm, and <M> = 0 exactly.
    """
    out = measure(metropolis.run, L, T, n_chunks, chunk, column=1, mean=0.0, **options)
    out.update(algorithm="metropolis", observable="M",
               tau_sweeps=out["tau"], tau_sweeps_err=out["tau_err"])
    return out


def wolff_tau(L, T, n_chunks, chunk=256_000, **options):
    """tau_int of the energy E under the cluster algorithm.

    It is measured in cluster steps.  One step flips <|C|> spins on average,
    so tau in sweeps is tau in steps times <|C|> / N.
    """
    out = measure(cluster.run, L, T, n_chunks, chunk, column=0, **options)
    out.update(algorithm="wolff", observable="E",
               tau_sweeps=out["tau"] * out["sweeps_per_step"],
               tau_sweeps_err=out["tau_err"] * out["sweeps_per_step"])
    return out