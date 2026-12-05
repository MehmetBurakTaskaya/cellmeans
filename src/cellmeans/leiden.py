"""Leiden clustering of the kNN graph, as a reference point for k-means.

Leiden (Traag et al. 2019) on a k-nearest-neighbour graph is what scanpy and
Seurat users normally run. It is not a contestant here: it optimises a
different objective, it does not take k as an input, and its resolution is
tuned below to land on the same number of clusters as k-means.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import scanpy as sc

N_NEIGHBORS = 15


def neighbour_graph(x: np.ndarray, n_neighbors: int = N_NEIGHBORS, seed: int = 0) -> ad.AnnData:
    adata = ad.AnnData(np.zeros((len(x), 1), dtype=np.float32))
    adata.obsm["X_pca"] = x
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep="X_pca", random_state=seed)
    return adata


def leiden_labels(adata: ad.AnnData, resolution: float, seed: int = 0) -> np.ndarray:
    sc.tl.leiden(adata, resolution=resolution, random_state=seed, flavor="igraph",
                 n_iterations=2, directed=False, key_added="leiden")
    return adata.obs["leiden"].cat.codes.to_numpy()


def match_resolution(adata: ad.AnnData, k: int, seed: int = 0, low: float = 0.005,
                     high: float = 20.0, steps: int = 16) -> tuple[float, int]:
    """Resolution whose number of clusters is closest to k (bisection in log space).

    The number of clusters is not strictly monotone in the resolution, so the
    best resolution seen is returned and it may miss k by a few clusters.
    """
    best = (np.inf, low, 0)
    for _ in range(steps):
        middle = float(np.sqrt(low * high))
        found = int(leiden_labels(adata, middle, seed).max()) + 1
        if abs(found - k) < best[0]:
            best = (abs(found - k), middle, found)
        if found == k:
            break
        if found < k:
            low = middle
        else:
            high = middle
    return best[1], best[2]
