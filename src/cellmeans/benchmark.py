"""The paired benchmark: every method on the same data, k and seeds."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from . import cluster, metrics

EMEANS_BUDGETS = (1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10)
K_MULTIPLIERS = (0.5, 1, 2, 4)
LLOYD_LONG_ITERATIONS = 100
REFERENCE = "lloyd_faiss_25"
EMEANS_DEFAULT = f"emeans_T{cluster.EMEANS_DEFAULT_EPOCHS:g}"
PP_SUFFIX = "_ppinit"


def emeans_name(budget: float) -> str:
    return f"emeans_T{budget:g}"


def k_grid(n_cell_types: int, multipliers: Iterable[float] = K_MULTIPLIERS) -> list[int]:
    return [max(2, int(round(m * n_cell_types))) for m in multipliers]


def fit_all(x: np.ndarray, k: int, seed: int, budgets=EMEANS_BUDGETS,
            lloyd_long: int | None = LLOYD_LONG_ITERATIONS, kmeanspp_baseline: bool = True,
            seeded_arms: bool = True) -> dict[str, cluster.Fit]:
    """Fit every method once for one (k, seed)."""
    init = cluster.initial_centroids(x, k, seed)
    fits = {REFERENCE: cluster.lloyd_faiss(x, k, seed, init=init)}
    if lloyd_long:
        fits[f"lloyd_faiss_{lloyd_long}"] = cluster.lloyd_faiss(x, k, seed, niter=lloyd_long, init=init)
    fits["lloyd_faiss_25_sub256"] = cluster.lloyd_faiss(x, k, seed, init=init, subsample=True)
    if kmeanspp_baseline:
        fits["kmeanspp_sklearn"] = cluster.kmeanspp_sklearn(x, k, seed)
    fits["minibatch_sklearn"] = cluster.minibatch_sklearn(x, k, seed)
    for budget in budgets:
        fits[emeans_name(budget)] = cluster.emeans_faiss(x, k, seed, nepochs=budget, init=init)
    if seeded_arms:
        # Same algorithms, k-means++ seeds instead of random rows, to separate
        # the effect of the update rule from the effect of initialisation.
        seeded = cluster.kmeanspp_centroids(x, k, seed)
        fits[REFERENCE + PP_SUFFIX] = cluster.lloyd_faiss(x, k, seed, init=seeded)
        fits[EMEANS_DEFAULT + PP_SUFFIX] = cluster.emeans_faiss(x, k, seed, init=seeded)
    return fits


def warm_up(x: np.ndarray) -> None:
    """One throwaway fit per library so that first-call costs are not timed."""
    sample = x[: min(len(x), 2000)]
    fit_all(sample, 4, 0, budgets=(1,), lloyd_long=None)


def run_grid(x: np.ndarray, truth: np.ndarray | None, ks: list[int], seeds: list[int],
             budgets=EMEANS_BUDGETS, lloyd_long: int | None = LLOYD_LONG_ITERATIONS,
             kmeanspp_baseline: bool = True, seeded_arms: bool = True, stability: bool = True,
             log: Callable[[str], None] = lambda _: None):
    """Run the grid and return three tidy tables: runs, Lloyd traces, pairs.

    ``truth`` may be None (resampled scaling sets have no annotation of
    their own); agreement columns are then left empty.
    """
    runs, traces, pairs = [], [], []
    with cluster.single_thread():
        warm_up(x)
        for k in ks:
            kept: dict[str, list[np.ndarray]] = {}
            for seed in seeds:
                for method, fit in fit_all(x, k, seed, budgets, lloyd_long, kmeanspp_baseline, seeded_arms).items():
                    loss, labels = metrics.kmeans_loss(x, fit.centroids)
                    row = {
                        "k": k, "method": method, "seed": seed,
                        "epochs": fit.epochs, "train_seconds": fit.seconds, "loss": loss,
                        "ari": np.nan, "nmi": np.nan,
                        **metrics.cluster_sizes(labels, k),
                        "batch_size": fit.extra.get("batch_size", np.nan),
                        "alpha0": fit.extra.get("alpha0", np.nan),
                        "n_split": fit.extra.get("n_split", np.nan),
                    }
                    if truth is not None:
                        row["ari"] = metrics.adjusted_rand_index(truth, labels)
                        row["nmi"] = metrics.normalised_mutual_information(truth, labels)
                    runs.append(row)
                    if stability:
                        kept.setdefault(method, []).append(labels.astype(np.int32))
                    longest = f"lloyd_faiss_{lloyd_long}" if lloyd_long else REFERENCE
                    if method == longest:
                        trace = np.append(fit.extra["trace"], loss)
                        traces.extend({"k": k, "seed": seed, "iteration": t, "loss": float(v)}
                                      for t, v in enumerate(trace))
            for method, label_sets in kept.items():
                matrix = metrics.pairwise_ari(label_sets)
                for i in range(len(seeds)):
                    for j in range(i + 1, len(seeds)):
                        pairs.append({"k": k, "method": method, "seed_a": seeds[i],
                                      "seed_b": seeds[j], "ari": matrix[i, j]})
            log(f"k={k}: {len(seeds)} seeds done")
    return pd.DataFrame(runs), pd.DataFrame(traces), pd.DataFrame(pairs)


def resample_embedding(x: np.ndarray, n: int, noise: float = 0.05, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A scaling set of n rows drawn from a real embedding. Not real data.

    Rows are drawn uniformly with replacement and independent Gaussian noise
    is added to every coordinate, with standard deviation ``noise`` times the
    standard deviation of that principal component in the real embedding.
    Returns the new matrix and the index of the source row of each new row.
    """
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, len(x), size=n)
    scale = (noise * x.std(axis=0)).astype(np.float32)
    out = np.empty((n, x.shape[1]), dtype=np.float32)
    step = 100_000
    for start in range(0, n, step):
        block = rows[start:start + step]
        out[start:start + step] = x[block] + rng.standard_normal((len(block), x.shape[1]), dtype=np.float32) * scale
    return out, rows
