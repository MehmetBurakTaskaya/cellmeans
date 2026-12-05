"""Run the paired benchmark on the real datasets.

Writes results/runs.csv (one row per dataset, k, method and seed),
results/lloyd_traces.csv (loss of Lloyd's algorithm after every iteration)
and results/stability_pairs.csv (ARI between pairs of seeds).
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from cellmeans import benchmark
from cellmeans.datasets import DATASETS
from cellmeans.preprocess import load_embedding

ROOT = Path(__file__).resolve().parents[1]


def merge_into(path: Path, new: pd.DataFrame, datasets: list[str]) -> None:
    """Replace the rows of the datasets just run and keep the others."""
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["dataset"].isin(datasets)], new], ignore_index=True)
    order = {name: i for i, name in enumerate(DATASETS)}
    new = new.sort_values("dataset", key=lambda s: s.map(order), kind="stable")
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False, float_format="%.9g")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--seeds", type=int, default=20, help="number of seeds (0 .. seeds-1)")
    parser.add_argument("--k-multipliers", nargs="+", type=float, default=list(benchmark.K_MULTIPLIERS))
    parser.add_argument("--budgets", nargs="+", type=float, default=list(benchmark.EMEANS_BUDGETS))
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    seeds = list(range(args.seeds))
    for name in args.datasets:
        x, truth, label_names = load_embedding(args.processed_dir / f"{name}.npz")
        ks = benchmark.k_grid(len(label_names), args.k_multipliers)
        start = time.perf_counter()
        runs, traces, pairs = benchmark.run_grid(
            x, truth, ks, seeds, budgets=tuple(args.budgets),
            log=lambda msg, name=name: print(f"[{name}] {msg}", flush=True))
        multiplier = dict(zip(ks, args.k_multipliers))
        for table in (runs, traces, pairs):
            table.insert(0, "dataset", name)
            table.insert(1, "n_cells", len(x))
            table.insert(3, "k_multiplier", table["k"].map(multiplier))
        merge_into(args.out_dir / "runs.csv", runs, [name])
        merge_into(args.out_dir / "lloyd_traces.csv", traces, [name])
        merge_into(args.out_dir / "stability_pairs.csv", pairs, [name])
        print(f"[{name}] finished in {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
