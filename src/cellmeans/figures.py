"""Figures for the README, drawn from the result tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .benchmark import EMEANS_DEFAULT, REFERENCE  # noqa: E402

INK = "#1d2430"
MUTED = "#5d6b80"
GRID = "#dfe4ec"
EMEANS = "#c2410c"
LLOYD = "#1b5fd0"
MINIBATCH = "#6b7280"
OTHER = "#9aa3b2"
METHOD_COLOURS = {REFERENCE: LLOYD, EMEANS_DEFAULT: EMEANS, "minibatch_sklearn": MINIBATCH}
METHOD_LABELS = {REFERENCE: "Lloyd, 25 iterations", EMEANS_DEFAULT: "e-means, 5 epochs",
                 "minibatch_sklearn": "mini-batch k-means"}
DATASET_LABELS = {"pancreas": "pancreas", "heart": "heart", "retina": "retina",
                  "cortex": "cortex", "pbmc": "PBMC"}


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 160, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def _ds_order(frame: pd.DataFrame) -> list[str]:
    return [d for d in DATASET_LABELS if d in set(frame["dataset"])]


def epochs_to_target(replication: pd.DataFrame, path: Path) -> None:
    """Median epochs e-means needs to reach Lloyd-25's loss, per dataset and k."""
    datasets = _ds_order(replication)
    fig, axes = plt.subplots(1, len(datasets), figsize=(1.95 * len(datasets), 2.7), sharey=True)
    axes = np.atleast_1d(axes)
    ceiling = 30.0
    for ax, name in zip(axes, datasets):
        sub = replication[replication["dataset"] == name].sort_values("k")
        x = np.arange(len(sub))
        median = sub["epochs_to_target_median"].to_numpy(dtype=float)
        finite = np.isfinite(median)
        lo = np.maximum(median - sub["epochs_to_target_median_lo"].to_numpy(dtype=float), 0)
        hi = np.maximum(sub["epochs_to_target_median_hi"].to_numpy(dtype=float) - median, 0)
        hi = np.where(np.isfinite(hi), hi, 0)
        ax.errorbar(x[finite], median[finite], yerr=[lo[finite], hi[finite]], fmt="o", ms=6,
                    color=EMEANS, ecolor=EMEANS, elinewidth=1.2, capsize=3, zorder=4)
        ax.plot(x, sub["lloyd_iterations_mean"], "o", ms=5, color=LLOYD, zorder=3)
        for xi in x[~finite]:
            ax.plot([xi], [ceiling], marker="^", ms=6, color=EMEANS, mfc="white", mew=1.2, zorder=4)
        for xi, share in zip(x, sub["share_reaching_target"]):
            ax.text(xi, 0.62, f"{share:.0%}", ha="center", va="center", fontsize=6.5, color=MUTED)
        ax.set_xticks(x, [f"k={int(v)}" for v in sub["k"]], fontsize=7.5)
        ax.set_xlim(-0.6, len(sub) - 0.4)
        ax.set_title(DATASET_LABELS[name])
        ax.set_yscale("log")
        ax.set_ylim(0.5, 45)
        ax.set_yticks([1, 2, 5, 10, 25], ["1", "2", "5", "10", "25"])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("epochs over the data (log scale)")
    handles = [
        Line2D([], [], color=EMEANS, marker="o", ls="", ms=6,
               label="e-means: median epochs to Lloyd's loss"),
        Line2D([], [], color=LLOYD, marker="o", ls="", ms=5,
               label="Lloyd: iterations it actually ran"),
        Line2D([], [], color=EMEANS, marker="^", ls="", ms=6, mfc="white", mew=1.2,
               label="never reached within 10 epochs"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.09), fontsize=7.5)
    fig.text(0.5, -0.15, "grey percentages: share of seeds that reached the target at all",
             ha="center", fontsize=7, color=MUTED)
    fig.savefig(path)
    plt.close(fig)


def loss_versus_agreement(runs: pd.DataFrame, path: Path) -> None:
    """How far a lower loss moves the agreement with the annotation, per dataset."""
    datasets = _ds_order(runs)
    fig, axes = plt.subplots(1, len(datasets), figsize=(2.05 * len(datasets), 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, datasets):
        sub = runs[(runs["dataset"] == name) & (runs["k_multiplier"] == 1)].copy()
        if sub.empty:
            continue
        # Loss as a percentage above the lowest any run of this configuration reached, so the
        # five panels share one x axis and the spread is readable.
        floor = sub["loss"].min()
        sub["excess"] = 100 * (sub["loss"] / floor - 1)
        others = sub[~sub["method"].isin(METHOD_COLOURS)]
        ax.scatter(others["excess"], others["ari"], s=9, alpha=0.45, linewidths=0,
                   color=OTHER, zorder=2)
        for method, colour in METHOD_COLOURS.items():
            group = sub[sub["method"] == method]
            ax.scatter(group["excess"], group["ari"], s=13, alpha=0.9, linewidths=0,
                       color=colour, zorder=3)
        rho = sub["loss"].corr(sub["ari"], method="spearman")
        ax.set_title(DATASET_LABELS[name])
        ax.text(0.95, 0.06, f"ρ = {rho:+.2f}", transform=ax.transAxes, ha="right",
                fontsize=8, color=MUTED)
        ax.set_xlim(-0.4, max(6.0, float(sub["excess"].quantile(0.98))))
        ax.tick_params(labelsize=7.5)
    axes[len(axes) // 2].set_xlabel("k-means loss, % above the lowest any run of that dataset reached")
    axes[0].set_ylabel("ARI with annotation")
    axes[0].set_ylim(0, 1)
    handles = [Line2D([], [], color=c, marker="o", ls="", ms=5, label=METHOD_LABELS[m])
               for m, c in METHOD_COLOURS.items()]
    handles.append(Line2D([], [], color=OTHER, marker="o", ls="", ms=5, label="other methods"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.14), fontsize=7.5)
    fig.suptitle("k = one centroid per annotated cell type · ρ is Spearman between loss and ARI",
                 y=1.03, fontsize=8.5, color=MUTED)
    fig.savefig(path)
    plt.close(fig)


def stability(h5: pd.DataFrame, path: Path) -> None:
    """Mean pairwise ARI between seeds: e-means against Lloyd."""
    frame = h5.sort_values(["dataset", "k"])
    datasets = _ds_order(frame)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    low = min(frame["stability_lloyd"].min(), frame["stability_emeans"].min()) - 0.04
    high = max(frame["stability_lloyd"].max(), frame["stability_emeans"].max()) + 0.04
    ax.plot([low, high], [low, high], color=MUTED, lw=0.8, ls="--", zorder=1)
    markers = ["o", "s", "^", "D", "v"]
    for marker, name in zip(markers, datasets):
        sub = frame[frame["dataset"] == name]
        ax.scatter(sub["stability_lloyd"], sub["stability_emeans"], s=26, marker=marker,
                   color=EMEANS, alpha=0.85, linewidths=0, label=DATASET_LABELS[name], zorder=3)
    ax.set_xlabel("Lloyd, 25 iterations")
    ax.set_ylabel("e-means, 5 epochs")
    ax.set_title("Agreement between runs from different seeds (mean pairwise ARI)")
    ax.text(0.03, 0.95, "above the line: e-means more stable", transform=ax.transAxes,
            fontsize=7.5, color=MUTED, va="top")
    ax.legend(loc="lower right", fontsize=7.5)
    fig.savefig(path)
    plt.close(fig)


def scaling(scaling_runs: pd.DataFrame, path: Path) -> None:
    """Training time against number of cells, Lloyd and e-means."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ks = sorted(scaling_runs["k"].unique())
    shades = [0.45, 0.7, 1.0]
    for method, colour, ax in ((REFERENCE, LLOYD, axes[0]), (EMEANS_DEFAULT, EMEANS, axes[0])):
        for k, shade in zip(ks, shades):
            sub = scaling_runs[(scaling_runs["method"] == method) & (scaling_runs["k"] == k)]
            grouped = sub.groupby("n_cells")["train_seconds"].median()
            ax.plot(grouped.index, grouped.values, marker="o", ms=3.5, lw=1.4,
                    color=colour, alpha=shade, label=f"{METHOD_LABELS[method]}, k={k}")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("cells (resampled)")
    axes[0].set_ylabel("training time (s)")
    axes[0].set_title("Time to train")
    axes[0].legend(fontsize=6.5, ncol=2, loc="lower right")

    for k, shade in zip(ks, shades):
        sub = scaling_runs[scaling_runs["k"] == k]
        ratio = (sub[sub["method"] == REFERENCE].groupby("n_cells")["train_seconds"].median()
                 / sub[sub["method"] == EMEANS_DEFAULT].groupby("n_cells")["train_seconds"].median())
        axes[1].plot(ratio.index, ratio.values, marker="o", ms=3.5, lw=1.4,
                     color=EMEANS, alpha=shade, label=f"k={k}")
    axes[1].axhline(1, color=MUTED, lw=0.8, ls="--")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("cells (resampled)")
    axes[1].set_ylabel("Lloyd time / e-means time")
    axes[1].set_title("Speed-up at the default budget")
    axes[1].legend(fontsize=7)
    fig.savefig(path)
    plt.close(fig)


def convergence(traces: pd.DataFrame, runs: pd.DataFrame, dataset: str, k: int, path: Path) -> None:
    """Lloyd's loss after every iteration, with where each e-means budget lands."""
    from .cluster import LLOYD_ITERATIONS

    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    sub = traces[(traces["dataset"] == dataset) & (traces["k"] == k)
                 & (traces["iteration"] <= LLOYD_ITERATIONS)]
    for _, group in sub.groupby("seed"):
        ax.plot(group["iteration"], group["loss"], color=LLOYD, lw=0.7, alpha=0.25, zorder=2)
    median = sub.groupby("iteration")["loss"].median()
    ax.plot(median.index, median.values, color=LLOYD, lw=2.0, zorder=3,
            label=f"Lloyd, {LLOYD_ITERATIONS} iterations (median of seeds)")
    final = median.loc[median.index.max()]
    ax.axhline(final, color=MUTED, lw=0.8, ls="--", zorder=1)

    points = runs[(runs["dataset"] == dataset) & (runs["k"] == k)
                  & runs["method"].str.startswith("emeans_T")
                  & ~runs["method"].str.endswith("_ppinit")]
    grouped = points.groupby("method").agg(epochs=("epochs", "median"), loss=("loss", "median"))
    grouped = grouped.sort_values("epochs")
    ax.plot(grouped["epochs"], grouped["loss"], marker="o", ms=5, lw=1.4, color=EMEANS,
            zorder=4, label="e-means (median of seeds, one run per budget)")

    top = float(median.loc[1]) if 1 in median.index else float(median.iloc[1])
    bottom = min(float(median.min()), float(grouped["loss"].min()))
    ax.set_ylim(bottom - 0.04 * (top - bottom), top)
    ax.set_xlim(-0.4, LLOYD_ITERATIONS + 0.4)
    ax.text(LLOYD_ITERATIONS, final, f"  Lloyd after {LLOYD_ITERATIONS}", va="bottom", ha="right",
            fontsize=7.5, color=MUTED)
    ax.set_xlabel("epochs of work over the data")
    ax.set_ylabel("k-means loss")
    ax.set_title(f"{DATASET_LABELS.get(dataset, dataset)}, k={k}")
    ax.legend(fontsize=7.5, loc="upper right")
    fig.savefig(path)
    plt.close(fig)


def agreement_against_k(runs: pd.DataFrame, leiden: pd.DataFrame, path: Path) -> None:
    """Agreement with the annotation as k changes, for every method and for Leiden."""
    datasets = _ds_order(runs)
    fig, axes = plt.subplots(1, len(datasets), figsize=(2.05 * len(datasets), 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, datasets):
        sub = runs[runs["dataset"] == name]
        for method in (REFERENCE, EMEANS_DEFAULT, "minibatch_sklearn", "kmeanspp_sklearn"):
            group = sub[sub["method"] == method].groupby("k")["ari"].median()
            if group.empty:
                continue
            colour = METHOD_COLOURS.get(method, OTHER)
            ax.plot(group.index, group.values, marker="o", ms=3.5, lw=1.3, color=colour,
                    zorder=3 if method in METHOD_COLOURS else 2)
        ref = leiden[leiden["dataset"] == name].groupby("k_target")["ari"].median()
        if not ref.empty:
            ax.plot(ref.index, ref.values, marker="s", ms=3.5, lw=1.3, ls="--", color="#117a5e", zorder=4)
        truth = sub[sub["k_multiplier"] == 1]["k"]
        if not truth.empty:
            ax.axvline(float(truth.iloc[0]), color=MUTED, lw=0.7, ls=":", zorder=1)
        ax.set_xscale("log")
        ax.set_xticks(sorted(sub["k"].unique()), [str(int(v)) for v in sorted(sub["k"].unique())],
                      fontsize=7)
        ax.minorticks_off()
        ax.set_title(DATASET_LABELS[name])
        ax.set_xlabel("k")
    axes[0].set_ylabel("ARI with annotation")
    axes[0].set_ylim(0, 1)
    handles = [Line2D([], [], color=METHOD_COLOURS[m], marker="o", ls="-", ms=4, label=METHOD_LABELS[m])
               for m in (REFERENCE, EMEANS_DEFAULT, "minibatch_sklearn")]
    handles.append(Line2D([], [], color=OTHER, marker="o", ls="-", ms=4, label="k-means++ (scikit-learn)"))
    handles.append(Line2D([], [], color="#117a5e", marker="s", ls="--", ms=4, label="Leiden at the same k"))
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.17), fontsize=7.5)
    fig.text(0.5, -0.24, "dotted line: one centroid per annotated cell type", ha="center",
             fontsize=7, color=MUTED)
    fig.savefig(path)
    plt.close(fig)


def embedding_panels(coords: np.ndarray, panels: list[tuple[str, np.ndarray]], path: Path) -> None:
    """One scatter of the same cells per panel, coloured by the labels of that panel."""
    fig, axes = plt.subplots(1, len(panels), figsize=(2.5 * len(panels), 2.7))
    axes = np.atleast_1d(axes)
    order = np.random.default_rng(0).permutation(len(coords))
    for ax, (title, labels) in zip(axes, panels):
        values = np.asarray(labels)[order]
        codes = pd.factorize(values)[0]
        palette = plt.get_cmap("tab20")(np.linspace(0, 1, 20))
        ax.scatter(coords[order, 0], coords[order, 1], s=1.1, linewidths=0,
                   c=palette[codes % 20], rasterized=True)
        ax.set_title(f"{title}\n{len(set(values))} groups", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(visible=False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(GRID)
    fig.savefig(path)
    plt.close(fig)
