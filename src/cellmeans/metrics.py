"""Loss, agreement and cluster-size measures shared by every method."""

from __future__ import annotations

import faiss
import numpy as np
from sklearn.metrics import normalized_mutual_info_score

_CHUNK = 65536


def assign(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Index of the nearest centroid (squared Euclidean) for every row."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    centroids = np.ascontiguousarray(centroids, dtype=np.float32)
    labels = np.empty(len(x), dtype=np.int64)
    for start in range(0, len(x), _CHUNK):
        _, idx = faiss.knn(x[start:start + _CHUNK], centroids, 1)
        labels[start:start + _CHUNK] = idx.ravel()
    return labels


def loss_given_labels(x: np.ndarray, centroids: np.ndarray, labels: np.ndarray) -> float:
    """Mean squared distance of each row to the centroid it is assigned to.

    Distances are accumulated in float64 from explicit differences. The
    expanded form ||x||^2 - 2xc + ||c||^2 in float32 loses digits that matter
    when two methods differ by a fraction of a percent.
    """
    centroids = np.asarray(centroids, dtype=np.float64)
    total = 0.0
    for start in range(0, len(x), _CHUNK):
        diff = x[start:start + _CHUNK].astype(np.float64) - centroids[labels[start:start + _CHUNK]]
        total += float(np.einsum("ij,ij->", diff, diff))
    return total / len(x)


def kmeans_loss(x: np.ndarray, centroids: np.ndarray) -> tuple[float, np.ndarray]:
    """k-means loss of a set of centroids on x, and the nearest-centroid labels.

    This is the only loss used in the benchmark. Every method hands over its
    final centroids and is scored here, on all rows, in the same way.
    """
    labels = assign(x, centroids)
    return loss_given_labels(x, centroids, labels), labels


def partition_loss(x: np.ndarray, labels: np.ndarray) -> float:
    """Mean squared distance to the mean of one's own cluster.

    For partitions that do not come from centroids (Leiden). It equals the
    k-means loss only if every cell is also nearest to its own cluster mean.
    """
    labels = np.asarray(labels)
    _, inverse = np.unique(labels, return_inverse=True)
    k = inverse.max() + 1
    sums = np.zeros((k, x.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, x.astype(np.float64))
    counts = np.bincount(inverse, minlength=k)
    return loss_given_labels(x, sums / counts[:, None], inverse)


def _comb2(v: np.ndarray) -> float:
    v = v.astype(np.float64)
    return float((v * (v - 1.0) / 2.0).sum())


def adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    """Adjusted Rand index of Hubert and Arabie (1985)."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise ValueError("label vectors differ in length")
    n = a.size
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    na, nb = ai.max() + 1, bi.max() + 1
    cells = np.bincount(ai.astype(np.int64) * nb + bi, minlength=na * nb)
    sum_cells = _comb2(cells)
    sum_a = _comb2(np.bincount(ai, minlength=na))
    sum_b = _comb2(np.bincount(bi, minlength=nb))
    total = n * (n - 1.0) / 2.0
    expected = sum_a * sum_b / total
    maximum = 0.5 * (sum_a + sum_b)
    if maximum == expected:
        # Both partitions are trivial (one cluster each, or all singletons).
        return 1.0
    return (sum_cells - expected) / (maximum - expected)


def normalised_mutual_information(a: np.ndarray, b: np.ndarray) -> float:
    """NMI with arithmetic-mean normalisation, in [0, 1]."""
    return float(normalized_mutual_info_score(a, b, average_method="arithmetic"))


def cluster_sizes(labels: np.ndarray, k: int, tiny: int = 10) -> dict:
    """Counts of empty and very small clusters among k requested clusters."""
    sizes = np.bincount(labels, minlength=k)
    return {
        "n_empty": int((sizes == 0).sum()),
        "n_tiny": int(((sizes > 0) & (sizes < tiny)).sum()),
        "min_size": int(sizes.min()),
        "max_size": int(sizes.max()),
    }


def pairwise_ari(label_sets: list[np.ndarray]) -> np.ndarray:
    """Symmetric matrix of ARI between every pair of partitions (diagonal 1)."""
    m = len(label_sets)
    out = np.ones((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            out[i, j] = out[j, i] = adjusted_rand_index(label_sets[i], label_sets[j])
    return out
