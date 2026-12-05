"""Turn raw counts into PCA embeddings and write the dataset table."""

import argparse
import gc
import resource
from pathlib import Path

import pandas as pd

from cellmeans.datasets import DATASETS, load_counts
from cellmeans.preprocess import preprocess, save_embedding

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--table", type=Path, default=ROOT / "results" / "datasets.csv")
    args = parser.parse_args()

    rows = []
    for name in args.datasets:
        spec = DATASETS[name]
        adata = load_counts(name, args.raw_dir)
        cell_type = adata.obs["cell_type"]
        x, kept, info = preprocess(adata)
        cell_type = cell_type[kept].cat.remove_unused_categories()
        save_embedding(args.out_dir / f"{name}.npz", x, cell_type.cat)
        counts = cell_type.value_counts()
        rows.append({
            "dataset": name, "tissue": spec.tissue, "species": spec.species,
            "technology": spec.technology, **info,
            "n_cell_types": int(len(counts)),
            "smallest_type": f"{counts.idxmin()} ({counts.min()})",
            "largest_type": f"{counts.idxmax()} ({counts.max()})",
            "largest_type_fraction": round(float(counts.max() / counts.sum()), 4),
            "label_origin": spec.label_origin, "reference": spec.reference,
            "accession": spec.accession, "source_file": spec.filename, "sha256": spec.sha256,
        })
        peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        print(f"{name}: {info['n_cells']} cells, {len(counts)} cell types, peak memory so far {peak_gb:.2f} GB")
        del adata, x
        gc.collect()

    table = pd.DataFrame(rows)
    if args.table.exists():
        old = pd.read_csv(args.table)
        table = pd.concat([old[~old["dataset"].isin(table["dataset"])], table])
    order = {name: i for i, name in enumerate(DATASETS)}
    table = table.sort_values("dataset", key=lambda s: s.map(order))
    args.table.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.table, index=False)


if __name__ == "__main__":
    main()
