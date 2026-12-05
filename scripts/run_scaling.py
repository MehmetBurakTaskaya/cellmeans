"""Scaling experiment for H6 on RESAMPLED data.

The largest real dataset available here has about 95,000 cells. Larger sets
are built by drawing rows of its PCA embedding with replacement and adding
Gaussian noise (see cellmeans.benchmark.resample_embedding). They keep the
cluster structure of the source but are not new cells; every row written by
this script is marked ``data = resampled``.
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from cellmeans import benchmark
from cellmeans.preprocess import load_embedding

ROOT = Path(__file__).resolve().parents[1]
SIZES = (10_000, 30_000, 100_000, 300_000, 1_000_000)
KS = (10, 40, 160)
BUDGETS = (1, 1.5, 2, 3, 5)
NOISE = 0.05


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="pbmc")
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    parser.add_argument("--ks", nargs="+", type=int, default=list(KS))
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--budgets", nargs="+", type=float, default=list(BUDGETS))
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "scaling_runs.csv")
    args = parser.parse_args()

    source, _, _ = load_embedding(args.processed_dir / f"{args.source}.npz")
    tables = []
    for n in args.sizes:
        x, _ = benchmark.resample_embedding(source, n, noise=NOISE, seed=n)
        start = time.perf_counter()
        # scikit-learn's KMeans is left out: run to convergence it dominates
        # the running time at a million cells and is not part of H6.
        runs, _, _ = benchmark.run_grid(
            x, None, list(args.ks), list(range(args.seeds)), budgets=tuple(args.budgets),
            lloyd_long=None, kmeanspp_baseline=False, seeded_arms=False, stability=False,
            log=lambda msg, n=n: print(f"[n={n}] {msg}", flush=True))
        runs.insert(0, "data", "resampled")
        runs.insert(1, "source", args.source)
        runs.insert(2, "noise", NOISE)
        runs.insert(3, "n_cells", n)
        tables.append(runs.drop(columns=["ari", "nmi"]))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(tables).to_csv(args.out, index=False, float_format="%.9g")
        print(f"[n={n}] finished in {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
