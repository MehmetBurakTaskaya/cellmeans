"""Counts to a 50-dimensional PCA embedding, the same way for every dataset.

The recipe is the usual scanpy one: ``filter_cells``, ``filter_genes``,
``normalize_total``, ``log1p``, ``highly_variable_genes`` (Seurat flavour),
``scale`` and ``pca``. scanpy's functions copy the count matrix several
times, which exceeds a few GB for the larger datasets, so each step is
re-implemented here to work in place or in chunks. ``tests/test_preprocess.py``
checks every step against the scanpy function it replaces.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

MIN_GENES_PER_CELL = 200
MIN_CELLS_PER_GENE = 3
TARGET_SUM = 1e4
N_HVG = 2000
SCALE_MAX = 10.0
N_PCS = 50


def _bincount_blocks(indices: np.ndarray, size: int, step: int = 1 << 24) -> np.ndarray:
    counts = np.zeros(size, dtype=np.int64)
    for start in range(0, len(indices), step):
        counts += np.bincount(indices[start:start + step], minlength=size)
    return counts


def filter_counts(x, min_genes: int = MIN_GENES_PER_CELL, min_cells: int = MIN_CELLS_PER_GENE):
    """Drop cells with few detected genes, then genes detected in few cells.

    The criteria are those of ``sc.pp.filter_cells(min_genes=...)`` followed
    by ``sc.pp.filter_genes(min_cells=...)``. scanpy's functions and sparse
    fancy indexing both make temporary copies of the whole matrix; here the
    arrays of the CSR or CSC matrix are compacted in place, slice by slice.

    Returns the filtered matrix (same format, sharing memory with the input,
    which must not be used afterwards), the mask of kept cells and the mask
    of kept genes.
    """
    if not (sp.isspmatrix_csr(x) or sp.isspmatrix_csc(x)):
        x = sp.csr_matrix(x)
    x.eliminate_zeros()
    cells_are_major = sp.isspmatrix_csr(x)
    data, indices, indptr = x.data, x.indices, x.indptr
    n_major = len(indptr) - 1
    n_minor = x.shape[1] if cells_are_major else x.shape[0]

    if cells_are_major:
        major_ok = np.diff(indptr) >= min_genes
        per_gene = np.zeros(n_minor, dtype=np.int64)
        for cell in np.flatnonzero(major_ok):
            per_gene[indices[indptr[cell]:indptr[cell + 1]]] += 1
        minor_ok = per_gene >= min_cells
    else:
        minor_ok = _bincount_blocks(indices, n_minor) >= min_genes
        major_ok = np.ones(n_major, dtype=bool)

    remap = np.cumsum(minor_ok, dtype=np.int64) - 1
    new_indptr = [0]
    write = 0
    for major in range(n_major):
        if not major_ok[major]:
            continue
        lo, hi = indptr[major], indptr[major + 1]
        keep = minor_ok[indices[lo:hi]]
        count = int(keep.sum())
        if not cells_are_major and count < min_cells:
            major_ok[major] = False
            continue
        # write <= lo always holds, so entries not yet read are never overwritten.
        data[write:write + count] = data[lo:hi][keep]
        indices[write:write + count] = remap[indices[lo:hi][keep]]
        write += count
        new_indptr.append(write)

    arrays = (data[:write], indices[:write], np.asarray(new_indptr, dtype=np.int64))
    kept_major, kept_minor = int(major_ok.sum()), int(minor_ok.sum())
    if cells_are_major:
        return sp.csr_matrix(arrays, shape=(kept_major, kept_minor)), major_ok, minor_ok
    return sp.csc_matrix(arrays, shape=(kept_minor, kept_major)), minor_ok, major_ok


def _major_ids(indptr: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Major index (row of CSR, column of CSC) of each stored entry lo..hi."""
    first = np.searchsorted(indptr, lo, side="right") - 1
    last = np.searchsorted(indptr, hi, side="left")
    bounds = np.clip(indptr[first:last + 1], lo, hi)
    return np.repeat(np.arange(first, last), np.diff(bounds))


def _sum_by_axis(x, values_of, step: int = 1 << 22) -> tuple[np.ndarray, np.ndarray]:
    """Sums of ``values_of(data)`` per cell and per gene, in float64."""
    cells_are_major = sp.isspmatrix_csr(x)
    per_major = np.zeros(len(x.indptr) - 1)
    per_minor = np.zeros(x.shape[1] if cells_are_major else x.shape[0])
    for lo in range(0, x.nnz, step):
        hi = min(lo + step, x.nnz)
        values = values_of(x.data[lo:hi].astype(np.float64))
        per_major += np.bincount(_major_ids(x.indptr, lo, hi), weights=values, minlength=len(per_major))
        per_minor += np.bincount(x.indices[lo:hi], weights=values, minlength=len(per_minor))
    return (per_major, per_minor) if cells_are_major else (per_minor, per_major)


def normalize_log1p(x, target_sum: float = TARGET_SUM, step: int = 1 << 22) -> None:
    """In place: scale every cell to ``target_sum`` counts, then log(1 + x).

    Same result as ``sc.pp.normalize_total(target_sum=...)`` followed by
    ``sc.pp.log1p``, without the format conversion and copies those make for
    column-compressed input.
    """
    per_cell, _ = _sum_by_axis(x, lambda v: v, step)
    factor = target_sum / per_cell
    cells_are_major = sp.isspmatrix_csr(x)
    for lo in range(0, x.nnz, step):
        hi = min(lo + step, x.nnz)
        cells = _major_ids(x.indptr, lo, hi) if cells_are_major else x.indices[lo:hi]
        x.data[lo:hi] = np.log1p(x.data[lo:hi] * factor[cells])


def seurat_hvg(x, n_top_genes: int = N_HVG, n_bins: int = 20) -> np.ndarray:
    """Mask of highly variable genes, Seurat flavour, from log1p-normalised x.

    Follows ``sc.pp.highly_variable_genes(flavor="seurat", n_top_genes=...)``:
    dispersion (variance / mean) of the back-transformed values, z-scored
    within 20 bins of mean expression, top genes by that score. scanpy copies
    the matrix to do this; here only per-gene sums are accumulated.
    """
    n = x.shape[0]
    _, total = _sum_by_axis(x, np.expm1)
    _, total_sq = _sum_by_axis(x, lambda v: np.expm1(v) ** 2)
    mean = total / n
    var = (total_sq / n - mean**2) * n / (n - 1)
    mean[mean == 0] = 1e-12
    dispersion = var / mean
    dispersion[dispersion == 0] = np.nan
    table = pd.DataFrame({"mean": np.log1p(mean), "dispersion": np.log(dispersion)})
    table["bin"] = pd.cut(table["mean"], bins=n_bins)
    grouped = table.groupby("bin", observed=True)["dispersion"]
    centre, spread = grouped.mean(), grouped.std(ddof=1)
    # A bin that holds a single gene has no spread; scanpy gives such a gene
    # a normalised dispersion of 1.
    alone = spread.isnull()
    spread[alone] = centre[alone]
    centre[alone] = 0
    score = ((table["dispersion"] - table["bin"].map(centre).astype(float))
             / table["bin"].map(spread).astype(float)).to_numpy()
    ranked = np.sort(score[~np.isnan(score)])[::-1]
    cutoff = ranked[min(n_top_genes, len(ranked)) - 1]
    return np.nan_to_num(score, nan=-np.inf) >= cutoff


def scaled_pca(x, n_pcs: int = N_PCS, max_value: float = SCALE_MAX, chunk: int = 20_000) -> tuple[np.ndarray, float]:
    """Scale genes to unit variance, clip, and project on the top components.

    Numerically the same as ``sc.pp.scale(max_value=...)`` followed by
    ``sc.pp.pca`` (up to the sign of each component), but the dense scaled
    matrix is never held in memory: the gene-by-gene covariance is
    accumulated over chunks of cells and diagonalised, then the cells are
    projected chunk by chunk. scanpy's own route needs several dense copies,
    which does not fit in a few GB for 10^5 cells.

    Returns the cells x n_pcs matrix (float32) and the fraction of variance
    of the scaled data that the retained components explain.
    """
    x = sp.csr_matrix(x)
    n, g = x.shape
    mean = np.asarray(x.mean(axis=0), dtype=np.float64).ravel()
    mean_sq = np.asarray(x.multiply(x).mean(axis=0), dtype=np.float64).ravel()
    std = np.sqrt(np.maximum(mean_sq - mean**2, 0.0) * n / (n - 1))
    std[std == 0] = 1.0

    def scaled(start: int) -> np.ndarray:
        block = x[start:start + chunk].toarray().astype(np.float64)
        block -= mean
        block /= std
        np.clip(block, -max_value, max_value, out=block)
        return block

    total = np.zeros(g)
    gram = np.zeros((g, g))
    for start in range(0, n, chunk):
        block = scaled(start)
        total += block.sum(axis=0)
        gram += block.T @ block
    centre = total / n
    covariance = (gram - n * np.outer(centre, centre)) / (n - 1)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1][:n_pcs]
    components = vectors[:, order]
    # eigh leaves the sign of each vector arbitrary; fix it for reproducibility.
    components *= np.sign(components[np.abs(components).argmax(axis=0), np.arange(n_pcs)])

    out = np.empty((n, n_pcs), dtype=np.float32)
    for start in range(0, n, chunk):
        out[start:start + chunk] = (scaled(start) - centre) @ components
    return out, float(values[order].sum() / values.sum())


def preprocess(adata: ad.AnnData, n_hvg: int = N_HVG, n_pcs: int = N_PCS) -> tuple[np.ndarray, np.ndarray, dict]:
    """Filter, normalise, select genes, scale and project.

    Returns the embedding, a boolean mask of the input cells that passed the
    filter, and a dictionary of counts. The count matrix of ``adata`` is
    consumed: it is filtered and normalised in place to save memory.

    The datasets arrive already filtered by their authors and two of them
    carry no gene names, so quality control is limited to thresholds that
    need neither: genes detected per cell and cells per gene.
    """
    info = {"n_cells_raw": int(adata.n_obs), "n_genes_raw": int(adata.n_vars)}
    x, cells_ok, _ = filter_counts(adata.X)
    info.update(n_cells=int(x.shape[0]), n_genes=int(x.shape[1]))
    normalize_log1p(x)
    selected = x[:, seurat_hvg(x, min(n_hvg, x.shape[1]))]
    n_pcs = min(n_pcs, selected.shape[1] - 1, selected.shape[0] - 1)
    embedding, explained = scaled_pca(selected, n_pcs=n_pcs)
    info.update(n_hvg=int(selected.shape[1]), n_pcs=int(n_pcs), variance_ratio=round(explained, 4))
    return embedding, np.asarray(cells_ok), info


def save_embedding(path: Path, x: np.ndarray, cell_types) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, x=x,
        labels=np.asarray(cell_types.codes, dtype=np.int16),
        label_names=np.asarray(cell_types.categories, dtype=str),
    )


def load_embedding(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    with np.load(path) as data:
        return (np.ascontiguousarray(data["x"], dtype=np.float32),
                data["labels"].astype(np.int64), [str(s) for s in data["label_names"]])
