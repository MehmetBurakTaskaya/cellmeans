"""Draw the UMAP panels of one dataset: annotation, e-means and Leiden on the same cells."""

import argparse
from pathlib import Path

import numpy as np
import scanpy as sc

from cellmeans import cluster, figures, leiden, metrics
from cellmeans.preprocess import load_embedding

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="pancreas")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()

    x, truth, names = load_embedding(args.processed_dir / f"{args.dataset}.npz")
    k = len(names)
    print(f"{args.dataset}: {len(x)} cells, {k} annotated types")

    adata = leiden.neighbour_graph(x, seed=args.seed)
    sc.tl.umap(adata, random_state=args.seed)
    coords = np.asarray(adata.obsm["X_umap"])

    emeans = metrics.assign(x, cluster.emeans_faiss(x, k, seed=args.seed).centroids)
    lloyd = metrics.assign(x, cluster.lloyd_faiss(x, k, seed=args.seed).centroids)
    resolution, _ = leiden.match_resolution(adata, k, seed=args.seed)
    community = leiden.leiden_labels(adata, resolution, seed=args.seed)

    for label, assignment in (("e-means", emeans), ("Lloyd", lloyd), ("Leiden", community)):
        print(f"  {label}: ARI {metrics.adjusted_rand_index(truth, assignment):.3f}")

    figures.style()
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    figures.embedding_panels(
        coords,
        [
            ("Annotated cell types", np.asarray(names, dtype=object)[truth]),
            (f"Lloyd, k={k} (ARI {metrics.adjusted_rand_index(truth, lloyd):.2f})", lloyd),
            (f"e-means, k={k} (ARI {metrics.adjusted_rand_index(truth, emeans):.2f})", emeans),
            (f"Leiden (ARI {metrics.adjusted_rand_index(truth, community):.2f})", community),
        ],
        args.figures_dir / f"panels-{args.dataset}.png",
    )
    print(f"wrote {args.figures_dir / f'panels-{args.dataset}.png'}")


if __name__ == "__main__":
    main()
