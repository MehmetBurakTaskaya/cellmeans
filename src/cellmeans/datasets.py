"""Download and read the labelled scRNA-seq datasets used in the benchmark.

All files are fetched from the public ``YosefLab/scVI-data`` repository on
GitHub, the data store behind the built-in datasets of scvi-tools. Each file
is checked against a SHA-256 digest recorded here, so a silent change
upstream stops the pipeline instead of changing the results.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

_RAW = "https://raw.githubusercontent.com/YosefLab/scVI-data/master/"
_LFS = "https://media.githubusercontent.com/media/YosefLab/scVI-data/master/"


@dataclass(frozen=True)
class Dataset:
    name: str
    filename: str
    url: str
    sha256: str
    tissue: str
    species: str
    technology: str
    reference: str
    accession: str
    label_origin: str


DATASETS: dict[str, Dataset] = {
    d.name: d
    for d in [
        Dataset(
            "pancreas", "baron.loom", _RAW + "baron.loom",
            "27533e1473bbdc71734c301132a4fab3591a809d1141e43ad5c05d6b79eee499",
            "pancreas", "human", "inDrop", "Baron et al. 2016", "GEO GSE84133",
            "authors' clustering and marker-based annotation",
        ),
        Dataset(
            "heart", "hca_subsampled_20k.h5ad", _RAW + "hca_subsampled_20k.h5ad",
            "4a54acfa72faf108473f8c2705894eea2194b45a2b5e21b7630bdd32eaf1e808",
            "heart", "human", "10x Chromium (cells and nuclei)", "Litvinukova et al. 2020",
            "Heart Cell Atlas (ENA ERP123138); 20,000-cell subsample distributed with scvi-tools",
            "authors' clustering and marker-based annotation",
        ),
        Dataset(
            "retina", "macosko.loom", _LFS + "macosko.loom",
            "3c4b4fa1eeec73d567422bf7aa53e03cd756a6f7b0048e4c4b7224c6c810d588",
            "retina", "mouse", "Drop-seq", "Macosko et al. 2015", "GEO GSE63472",
            "authors' 39 clusters merged into 12 cell classes",
        ),
        Dataset(
            "cortex", "fc-dropseq.loom", _LFS + "fc-dropseq.loom",
            "462d1ec16acc9134cc0e8f8cd5e10134429d4b210496a106bb30d776a9f52fae",
            "frontal cortex", "mouse", "Drop-seq", "Saunders et al. 2018", "GEO GSE116470",
            "authors' clustering and marker-based annotation (cell classes)",
        ),
        Dataset(
            "pbmc", "PurifiedPBMCDataset.h5ad", _LFS + "PurifiedPBMCDataset.h5ad",
            "a12d04b1c36d285a9f039cefe027788bc9c9db88c7858ef49579e2bf7f04381c",
            "peripheral blood", "human", "10x Chromium (GemCode)", "Zheng et al. 2017",
            "10x Genomics single-cell-3prime-paper; SRA SRP073767",
            "antibody-based bead purification before sequencing",
        ),
    ]
}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(name: str, raw_dir: Path) -> Path:
    """Fetch one dataset file unless a verified copy is already present."""
    spec = DATASETS[name]
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / spec.filename
    if not target.exists():
        partial = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(spec.url) as response, open(partial, "wb") as out:
            while block := response.read(1 << 20):
                out.write(block)
        partial.rename(target)
    found = sha256_of(target)
    if found != spec.sha256:
        raise RuntimeError(f"{target} has SHA-256 {found}, expected {spec.sha256}")
    return target


def _read_loom_counts(path: Path, rows_per_chunk: int = 250) -> sp.csc_matrix:
    """Cells x genes counts from a loom file whose matrix is stored dense.

    The dense genes x cells matrix of the larger files does not fit in memory
    as int64, so it is read in slabs of genes, twice: once to count the
    non-zero entries and once to fill arrays of exactly that size. Row-wise
    (CSR) arrays of a genes x cells matrix are the column-wise (CSC) arrays
    of the cells x genes matrix, so no transposed copy is needed.
    """
    with h5py.File(path, "r") as handle:
        matrix = handle["matrix"]
        n_genes, n_cells = matrix.shape
        per_gene = np.zeros(n_genes, dtype=np.int64)
        for start in range(0, n_genes, rows_per_chunk):
            per_gene[start:start + rows_per_chunk] = np.count_nonzero(matrix[start:start + rows_per_chunk], axis=1)
        indptr = np.concatenate([[0], np.cumsum(per_gene)])
        data = np.empty(indptr[-1], dtype=np.float32)
        indices = np.empty(indptr[-1], dtype=np.int32)
        for start in range(0, n_genes, rows_per_chunk):
            genes, cells = np.nonzero(slab := matrix[start:start + rows_per_chunk])
            lo, hi = indptr[start], indptr[min(start + rows_per_chunk, n_genes)]
            data[lo:hi] = slab[genes, cells]
            indices[lo:hi] = cells
    return sp.csc_matrix((data, indices, indptr), shape=(n_cells, n_genes))


def _loom_cell_types(path: Path, column: str) -> pd.Categorical:
    with h5py.File(path, "r") as handle:
        names = [n.decode() for n in handle.attrs["CellTypes"]]
        codes = np.asarray(handle["col_attrs"][column][:]).ravel().astype(int)
    return pd.Categorical.from_codes(codes, categories=names)


def _load_loom(path: Path, column: str) -> ad.AnnData:
    counts = _read_loom_counts(path)
    adata = ad.AnnData(counts)
    adata.obs["cell_type"] = _loom_cell_types(path, column)
    return adata


def _load_heart(path: Path) -> ad.AnnData:
    adata = ad.read_h5ad(path)
    # Cells the original authors could not assign, or flagged as doublets,
    # have no cell type to agree with.
    keep = ~adata.obs["cell_type"].isin(["NotAssigned", "doublets"])
    adata = adata[keep.to_numpy()].copy()
    out = ad.AnnData(sp.csr_matrix(adata.X, dtype=np.float32))
    out.var_names = adata.var_names
    out.obs["cell_type"] = pd.Categorical(adata.obs["cell_type"].astype(str).to_numpy())
    return out


def _load_pbmc(path: Path) -> ad.AnnData:
    adata = ad.read_h5ad(path)
    batch = adata.obs["batch"].to_numpy()
    x = sp.csr_matrix(adata.X, dtype=np.float32)
    # The file carries the CD4+ helper T-cell sample twice (batches 0 and 7).
    first, second = x[batch == 0], x[batch == 7]
    if first.shape != second.shape or (first != second).nnz != 0:
        raise RuntimeError("expected batches 0 and 7 of the PBMC file to be identical")
    keep = batch != 7
    cell_types = adata.obs["cell_types"].astype(str).to_numpy()[keep]
    var_names = adata.var_names.copy()
    del adata, first, second
    out = ad.AnnData(x[keep])
    out.var_names = var_names
    out.obs["cell_type"] = pd.Categorical(cell_types)
    return out


def load_counts(name: str, raw_dir: Path) -> ad.AnnData:
    """Raw counts (cells x genes, sparse) with ``obs['cell_type']``."""
    if name not in DATASETS:
        raise KeyError(name)
    path = raw_dir / DATASETS[name].filename
    if name in ("pancreas", "retina"):
        adata = _load_loom(path, "ClusterID")
    elif name == "cortex":
        adata = _load_loom(path, "Clusters")
    elif name == "heart":
        adata = _load_heart(path)
    else:
        adata = _load_pbmc(path)
    adata.obs_names = [f"{name}_{i}" for i in range(adata.n_obs)]
    return adata
