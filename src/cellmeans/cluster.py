"""Thin wrappers that give the four clustering methods one interface.

Each wrapper returns the final centroids, the number of passes over the data
that training used, and the training time. Labels and loss are never taken
from the method itself; they are recomputed in :mod:`cellmeans.metrics`.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import faiss
import numpy as np
from faiss.contrib.e_means import NumpyEmeans
from sklearn.cluster import KMeans, MiniBatchKMeans, kmeans_plusplus
from threadpoolctl import threadpool_limits

EMEANS_DEFAULT_EPOCHS = 5
LLOYD_ITERATIONS = 25


@dataclass
class Fit:
    centroids: np.ndarray
    epochs: float
    seconds: float
    extra: dict = field(default_factory=dict)


@contextmanager
def single_thread():
    """Run every method on one thread so that timings are comparable."""
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        with threadpool_limits(limits=1):
            yield
    finally:
        faiss.omp_set_num_threads(previous)


def initial_centroids(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    """k distinct rows of x chosen uniformly at random.

    Lloyd (Faiss) and e-means both start from these, so that a difference
    between them within a seed is not a difference in initialisation.
    """
    rows = np.random.default_rng(seed).choice(len(x), size=k, replace=False)
    return np.ascontiguousarray(x[np.sort(rows)], dtype=np.float32)


def kmeanspp_centroids(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    """k-means++ seeding (Arthur and Vassilvitskii 2007) as in scikit-learn."""
    centers, _ = kmeans_plusplus(x, k, random_state=seed)
    return np.ascontiguousarray(centers, dtype=np.float32)


def lloyd_faiss(x, k, seed, niter=LLOYD_ITERATIONS, init=None, subsample=False) -> Fit:
    """Lloyd's algorithm as implemented in faiss.Kmeans.

    Faiss by default trains on at most 256 points per centroid. That turns
    Lloyd into Lloyd-on-a-subsample for every dataset here, so it is switched
    off unless ``subsample`` is set. Faiss also stops before ``niter`` once
    the objective no longer decreases (its default); ``epochs`` reports the
    iterations that were actually run.
    """
    n, d = x.shape
    km = faiss.Kmeans(
        d, k, niter=niter, seed=seed, nredo=1, verbose=False,
        min_points_per_centroid=1,
        max_points_per_centroid=256 if subsample else n,
    )
    if init is None:
        init = initial_centroids(x, k, seed)
    start = time.perf_counter()
    km.train(x, init_centroids=init)
    seconds = time.perf_counter() - start
    used = min(n, 256 * k) if subsample else n
    stats = km.iteration_stats
    # obj[t] is measured during iteration t, before that iteration's update:
    # it is the summed squared distance of the centroids after t updates.
    trace = np.array([s["obj"] for s in stats], dtype=np.float64) / used
    return Fit(
        centroids=km.centroids.copy(),
        epochs=len(stats) * used / n,
        seconds=seconds,
        extra={"trace": trace, "iterations": len(stats), "rows_used": used,
               "n_split": int(sum(s["nsplit"] for s in stats))},
    )


def kmeanspp_sklearn(x, k, seed) -> Fit:
    """scikit-learn KMeans: k-means++ seeding, Lloyd until its own tolerance."""
    km = KMeans(n_clusters=k, init="k-means++", n_init=1, algorithm="lloyd", random_state=seed)
    start = time.perf_counter()
    km.fit(x)
    seconds = time.perf_counter() - start
    return Fit(km.cluster_centers_.astype(np.float32), float(km.n_iter_), seconds)


def minibatch_sklearn(x, k, seed) -> Fit:
    """scikit-learn MiniBatchKMeans with its defaults (Sculley 2010)."""
    km = MiniBatchKMeans(n_clusters=k, random_state=seed)
    start = time.perf_counter()
    km.fit(x)
    seconds = time.perf_counter() - start
    epochs = km.n_steps_ * km.batch_size / len(x)
    return Fit(km.cluster_centers_.astype(np.float32), float(epochs), seconds,
               {"batch_size": int(km.batch_size)})


def emeans_faiss(x, k, seed, nepochs=EMEANS_DEFAULT_EPOCHS, init=None) -> Fit:
    """Faiss e-means (NumPy implementation) with every setting at its default.

    Only the epoch budget is varied. The labels e-means returns come from its
    last moving pass and are not used: the final centroids are scored like
    those of every other method.
    """
    n, d = x.shape
    em = NumpyEmeans(d, k, nepochs=nepochs, seed=seed, capture_assignments=False)
    if init is None:
        init = initial_centroids(x, k, seed)
    start = time.perf_counter()
    em.train(x, init_centroids=init)
    seconds = time.perf_counter() - start
    recipe = em.recipe
    return Fit(
        centroids=em.centroids.copy(),
        epochs=sum(recipe["epoch_rows"]) / n,
        seconds=seconds,
        extra={
            "batch_size": int(recipe["batch_size"]),
            "alpha0": float(recipe["alpha0"]),
            "batch_law": recipe["batch_law"],
            "n_split": int(em.n_splits),
        },
    )
