"""Turn the raw result tables into the summary tables and figures of the README."""

import argparse
from pathlib import Path

import pandas as pd

from cellmeans import figures, summary

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()

    out = args.results_dir / "summary"
    out.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    runs = pd.read_csv(args.results_dir / "runs.csv")
    pairs = pd.read_csv(args.results_dir / "stability_pairs.csv")
    traces = pd.read_csv(args.results_dir / "lloyd_traces.csv")

    methods = summary.method_summary(runs, pairs)
    replication = summary.replication(runs)
    h4 = summary.h4_table(methods, runs)
    h5 = summary.h5_table(methods)
    for name, table in (("methods", methods), ("replication", replication), ("h4", h4), ("h5", h5)):
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")

    figures.style()
    figures.epochs_to_target(replication, args.figures_dir / "epochs-to-target.png")
    figures.loss_versus_agreement(runs, args.figures_dir / "loss-versus-ari.png")
    figures.stability(h5, args.figures_dir / "stability.png")
    first = runs.iloc[0]
    one = runs[(runs["dataset"] == first["dataset"]) & (runs["k_multiplier"] == 1)]
    figures.convergence(traces, runs, first["dataset"], int(one["k"].iloc[0]),
                        args.figures_dir / "convergence.png")

    scaling_path = args.results_dir / "scaling_runs.csv"
    if scaling_path.exists():
        scaling_runs = pd.read_csv(scaling_path)
        summary.h6_table(scaling_runs).to_csv(out / "h6.csv", index=False, float_format="%.6g")
        figures.scaling(scaling_runs, args.figures_dir / "scaling.png")

    leiden_path = args.results_dir / "leiden_reference.csv"
    if leiden_path.exists():
        leiden = pd.read_csv(leiden_path)
        summary.leiden_summary(leiden).to_csv(out / "leiden.csv", index=False, float_format="%.6g")

    print(f"wrote {out} and {args.figures_dir}")


if __name__ == "__main__":
    main()
