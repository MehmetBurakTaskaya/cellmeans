"""Leiden reference: resolution matched to each k, a few seeds per dataset.

Writes results/leiden_reference.csv. Leiden is a reference point only.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cellmeans import benchmark, leiden, metrics
from cellmeans.datasets import DATASETS
from cellmeans.preprocess import load_embedding

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--k-multipliers", nargs="+", type=float, default=list(benchmark.K_MULTIPLIERS))
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "leiden_reference.csv")
    args = parser.parse_args()

    rows = []
    for name in args.datasets:
        x, truth, label_names = load_embedding(args.processed_dir / f"{name}.npz")
        graph = leiden.neighbour_graph(x)
        for multiplier, k in zip(args.k_multipliers, benchmark.k_grid(len(label_names), args.k_multipliers)):
            resolution, _ = leiden.match_resolution(graph, k)
            partitions = [leiden.leiden_labels(graph, resolution, seed) for seed in range(args.seeds)]
            between = metrics.pairwise_ari(partitions)
            for seed, labels in enumerate(partitions):
                others = np.delete(between[seed], seed)
                rows.append({
                    "dataset": name, "n_cells": len(x), "k_target": k, "k_multiplier": multiplier,
                    "resolution": resolution, "seed": seed, "n_clusters": int(labels.max()) + 1,
                    "ari": metrics.adjusted_rand_index(truth, labels),
                    "nmi": metrics.normalised_mutual_information(truth, labels),
                    "partition_loss": metrics.partition_loss(x, labels),
                    "mean_ari_to_other_seeds": float(others.mean()) if len(others) else np.nan,
                    **{key: value for key, value in metrics.cluster_sizes(labels, int(labels.max()) + 1).items()
                       if key in ("n_tiny", "min_size")},
                })
            print(f"[{name}] k={k}: resolution {resolution:.4f}, "
                  f"{rows[-1]['n_clusters']} clusters, ARI {rows[-1]['ari']:.3f}", flush=True)

    table = pd.DataFrame(rows)
    if args.out.exists():
        old = pd.read_csv(args.out)
        table = pd.concat([old[~old["dataset"].isin(args.datasets)], table], ignore_index=True)
    order = {name: i for i, name in enumerate(DATASETS)}
    table = table.sort_values("dataset", key=lambda s: s.map(order), kind="stable")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
