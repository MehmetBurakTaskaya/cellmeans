"""Turn the run tables into the summary tables reported in the README."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import stats
from .benchmark import EMEANS_DEFAULT, PP_SUFFIX, REFERENCE
from .cluster import LLOYD_ITERATIONS

KEYS = ["dataset", "n_cells", "k", "k_multiplier"]


def _with_ci(prefix: str, triple) -> dict:
    estimate, low, high = triple
    return {prefix: estimate, f"{prefix}_lo": low, f"{prefix}_hi": high}


def stability_matrix(pairs: pd.DataFrame) -> np.ndarray:
    """Square ARI matrix from the long table of seed pairs of one method."""
    seeds = np.unique(pairs[["seed_a", "seed_b"]].to_numpy())
    position = {seed: i for i, seed in enumerate(seeds)}
    matrix = np.ones((len(seeds), len(seeds)))
    for a, b, ari in pairs[["seed_a", "seed_b", "ari"]].itertuples(index=False):
        matrix[position[a], position[b]] = matrix[position[b], position[a]] = ari
    return matrix


def method_summary(runs: pd.DataFrame, pairs: pd.DataFrame | None = None, keys=KEYS) -> pd.DataFrame:
    """One row per configuration and method; differences are against Lloyd-25.

    Differences are paired by seed. Relative loss is in percent of the
    reference loss of the same seed.
    """
    has_truth = "ari" in runs and runs["ari"].notna().any()
    rows = []
    for key, group in runs.groupby(keys, sort=False):
        wide = group.pivot(index="seed", columns="method")
        ref = wide.xs(REFERENCE, axis=1, level="method")
        if pairs is not None:
            sel = np.logical_and.reduce([pairs[c] == v for c, v in zip(keys, key)])
            matrices = {m: stability_matrix(p) for m, p in pairs[sel].groupby("method")}
        for method in group["method"].unique():
            own = wide.xs(method, axis=1, level="method")
            row = dict(zip(keys, key), method=method, n_seeds=len(own))
            row.update(_with_ci("loss", stats.bootstrap_ci(own["loss"])))
            row.update(_with_ci("loss_rel_diff_pct",
                                stats.bootstrap_ci(100 * (own["loss"] - ref["loss"]) / ref["loss"])))
            if has_truth:
                for measure in ("ari", "nmi"):
                    row.update(_with_ci(measure, stats.bootstrap_ci(own[measure])))
                    row.update(_with_ci(f"{measure}_diff", stats.paired_diff_ci(own[measure], ref[measure])))
            row["epochs"] = own["epochs"].mean()
            row.update(_with_ci("train_seconds", stats.bootstrap_ci(own["train_seconds"])))
            row.update(_with_ci("time_ratio", stats.paired_ratio_ci(own["train_seconds"], ref["train_seconds"])))
            row["n_empty_mean"] = own["n_empty"].mean()
            row["n_tiny_mean"] = own["n_tiny"].mean()
            row["runs_with_empty"] = int((own["n_empty"] > 0).sum())
            row["min_size_min"] = int(own["min_size"].min())
            if pairs is not None and method in matrices:
                row.update(_with_ci("stability", stats.stability_ci(matrices[method])))
                row.update(_with_ci("stability_diff",
                                    stats.stability_diff_ci(matrices[method], matrices[REFERENCE])))
            rows.append(row)
    return pd.DataFrame(rows)


def _budget(method: str) -> float | None:
    if method.startswith("emeans_T") and not method.endswith(PP_SUFFIX):
        return float(method.removeprefix("emeans_T"))
    return None


def replication(runs: pd.DataFrame, keys=KEYS) -> pd.DataFrame:
    """Epochs and time e-means needs to get to Lloyd-25's loss, per configuration.

    T* is, per seed, the smallest budget in the grid whose final loss is at
    or below the loss of Lloyd from the same initial centroids; seeds that
    never get there count as infinity in the median. Speed-ups are geometric
    means over the seeds that reach the target.
    """
    budgets = sorted(b for b in map(_budget, runs["method"].unique()) if b is not None)
    names = [f"emeans_T{b:g}" for b in budgets]
    rows = []
    for key, group in runs.groupby(keys, sort=False):
        loss = group.pivot(index="seed", columns="method", values="loss")
        seconds = group.pivot(index="seed", columns="method", values="train_seconds")
        epochs = group.pivot(index="seed", columns="method", values="epochs")
        target = loss[REFERENCE].to_numpy()
        table = loss[names].to_numpy()
        first = np.array([stats.first_budget_reaching(budgets, table[i], target[i]) for i in range(len(target))])
        reached = np.isfinite(first)
        row = dict(zip(keys, key), n_seeds=len(target), max_budget=budgets[-1])
        row.update(_with_ci("epochs_to_target_median", stats.bootstrap_ci(first, np.median)))
        row["share_reaching_target"] = reached.mean()
        row["lloyd_iterations_mean"] = epochs[REFERENCE].mean()
        row["epoch_ratio_nominal"] = LLOYD_ITERATIONS / np.median(first)
        row["epoch_ratio_actual"] = epochs[REFERENCE].mean() / np.median(first)
        if reached.any():
            at_target = np.array([seconds[f"emeans_T{first[i]:g}"].iloc[i] for i in np.flatnonzero(reached)])
            row.update(_with_ci("speedup_to_target",
                                stats.paired_ratio_ci(seconds[REFERENCE].to_numpy()[reached], at_target)))
        else:
            row.update(_with_ci("speedup_to_target", (np.nan, np.nan, np.nan)))
        if EMEANS_DEFAULT in loss:
            row.update(_with_ci("speedup_default_budget",
                                stats.paired_ratio_ci(seconds[REFERENCE], seconds[EMEANS_DEFAULT])))
            row["share_default_at_or_below_target"] = float((loss[EMEANS_DEFAULT].to_numpy() <= target).mean())
        for budget, name in zip(budgets, names):
            row[f"share_T{budget:g}"] = float((loss[name].to_numpy() <= target).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _excludes_zero(low: float, high: float) -> int:
    return int(np.sign(low)) if low * high > 0 else 0


def biology_table(methods: pd.DataFrame, runs: pd.DataFrame, keys=KEYS) -> pd.DataFrame:
    """Loss against agreement: default e-means minus Lloyd-25, per configuration."""
    rows = []
    default = methods[methods["method"] == EMEANS_DEFAULT]
    for _, m in default.iterrows():
        group = runs[np.logical_and.reduce([runs[c] == m[c] for c in keys])]
        loss_sign = _excludes_zero(m["loss_rel_diff_pct_lo"], m["loss_rel_diff_pct_hi"])
        ari_sign = _excludes_zero(m["ari_diff_lo"], m["ari_diff_hi"])
        if loss_sign >= 0:
            verdict = "not informative (loss not lower)"
        elif ari_sign > 0:
            verdict = "contradicted"
        else:
            verdict = "supported"
        row = {c: m[c] for c in keys} | {"n_seeds": m["n_seeds"]}
        for column in ("loss_rel_diff_pct", "ari_diff", "nmi_diff"):
            row.update({name: m[name] for name in (column, f"{column}_lo", f"{column}_hi")})
        row["verdict"] = verdict
        row["n_runs_all_methods"] = len(group)
        row.update(_with_ci("spearman_loss_ari", stats.spearman_ci(group["loss"], group["ari"])))
        rows.append(row)
    return pd.DataFrame(rows)


def stability_table(methods: pd.DataFrame, keys=KEYS) -> pd.DataFrame:
    """Seed-to-seed stability: default e-means against Lloyd-25."""
    reference = methods[methods["method"] == REFERENCE].set_index(keys)
    rows = []
    for _, m in methods[methods["method"] == EMEANS_DEFAULT].iterrows():
        ref = reference.loc[tuple(m[c] for c in keys)]
        sign = _excludes_zero(m["stability_diff_lo"], m["stability_diff_hi"])
        rows.append({
            **{c: m[c] for c in keys}, "n_seeds": m["n_seeds"],
            "stability_lloyd": ref["stability"], "stability_lloyd_lo": ref["stability_lo"],
            "stability_lloyd_hi": ref["stability_hi"],
            "stability_emeans": m["stability"], "stability_emeans_lo": m["stability_lo"],
            "stability_emeans_hi": m["stability_hi"],
            "stability_diff": m["stability_diff"], "stability_diff_lo": m["stability_diff_lo"],
            "stability_diff_hi": m["stability_diff_hi"],
            "verdict": {-1: "supported", 0: "undecided", 1: "contradicted"}[sign],
        })
    return pd.DataFrame(rows)


def scaling_table(scaling_runs: pd.DataFrame, n_boot: int = stats.N_BOOT, seed: int = 0) -> pd.DataFrame:
    """Does the speed-up grow from the smallest to the largest size? Per k.

    Seeds at different sizes are different data, so the two sizes are
    resampled independently.
    """
    rng = np.random.default_rng(seed)
    rows = []
    small, large = scaling_runs["n_cells"].min(), scaling_runs["n_cells"].max()

    def log_speedups(group: pd.DataFrame, to_target: bool) -> np.ndarray:
        loss = group.pivot(index="seed", columns="method", values="loss")
        seconds = group.pivot(index="seed", columns="method", values="train_seconds")
        if not to_target:
            return np.log(seconds[REFERENCE] / seconds[EMEANS_DEFAULT]).to_numpy()
        budgets = sorted(b for b in map(_budget, loss.columns) if b is not None)
        out = []
        for s in loss.index:
            first = stats.first_budget_reaching(
                budgets, loss.loc[s, [f"emeans_T{b:g}" for b in budgets]].to_numpy(), loss.loc[s, REFERENCE])
            if np.isfinite(first):
                out.append(np.log(seconds.loc[s, REFERENCE] / seconds.loc[s, f"emeans_T{first:g}"]))
        return np.array(out)

    for k, group in scaling_runs.groupby("k"):
        row = {"k": k, "n_small": small, "n_large": large}
        for label, to_target in (("to_target", True), ("default_budget", False)):
            a = log_speedups(group[group["n_cells"] == small], to_target)
            b = log_speedups(group[group["n_cells"] == large], to_target)
            row[f"n_seeds_{label}_small"], row[f"n_seeds_{label}_large"] = len(a), len(b)
            if len(a) == 0 or len(b) == 0:
                row.update(_with_ci(f"speedup_ratio_{label}", (np.nan, np.nan, np.nan)))
                continue
            boot = np.array([rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(n_boot)])
            low, high = np.quantile(boot, [0.025, 0.975])
            row.update(_with_ci(f"speedup_ratio_{label}",
                                (float(np.exp(b.mean() - a.mean())), float(np.exp(low)), float(np.exp(high)))))
        low = row["speedup_ratio_to_target_lo"]
        high = row["speedup_ratio_to_target_hi"]
        if np.isnan(low):
            row["verdict"] = "not evaluable (target not reached at one of the sizes)"
        else:
            row["verdict"] = "supported" if low > 1 else ("contradicted" if high < 1 else "undecided")
        rows.append(row)
    return pd.DataFrame(rows)


def leiden_summary(leiden: pd.DataFrame) -> pd.DataFrame:
    grouped = leiden.groupby(["dataset", "n_cells", "k_target", "k_multiplier"], sort=False)
    return grouped.agg(
        n_seeds=("seed", "size"), resolution=("resolution", "first"),
        n_clusters_min=("n_clusters", "min"), n_clusters_max=("n_clusters", "max"),
        ari_mean=("ari", "mean"), ari_min=("ari", "min"), ari_max=("ari", "max"),
        nmi_mean=("nmi", "mean"), partition_loss_mean=("partition_loss", "mean"),
        stability=("mean_ari_to_other_seeds", "mean"),
    ).reset_index()
