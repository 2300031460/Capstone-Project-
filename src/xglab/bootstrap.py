"""Uncertainty for model comparisons.

A table reporting Brier 0.07042 against 0.06993 invites the obvious question:
is that difference real, or noise? Point estimates alone cannot answer it, and
it is the first thing a referee asks.

Two things are provided.

**Clustered bootstrap.** Shots are resampled by *match*, not individually.
Shots within a match share conditions, teams and passages of play, so an
i.i.d. shot-level bootstrap understates the true variance. Resampling whole
matches respects that clustering.

**Paired comparison.** Both models are scored on the identical resampled data
in every replicate, so the shared difficulty of each bootstrap sample cancels.
Testing the *difference* directly is far more powerful than comparing two
separately-computed intervals, which is the usual mistake -- overlapping
marginal intervals do not imply a non-significant difference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

EPS = 1e-15


def _metric(y, p, name: str) -> float:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    if len(np.unique(y)) < 2:
        return float("nan")
    if name == "brier":
        return float(brier_score_loss(y, p))
    if name == "log_loss":
        return float(log_loss(y, p, labels=[0, 1]))
    if name == "auc":
        return float(roc_auc_score(y, p))
    raise ValueError(f"unknown metric: {name}")


def _match_indices(groups: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    uniq = np.unique(groups)
    order = np.argsort(groups, kind="stable")
    sorted_groups = groups[order]
    bounds = np.searchsorted(sorted_groups, uniq, side="left")
    ends = np.searchsorted(sorted_groups, uniq, side="right")
    return uniq, [order[b:e] for b, e in zip(bounds, ends)]


def bootstrap_ci(
    y, p, groups, metric: str = "brier", n_boot: int = 1000,
    alpha: float = 0.05, seed: int = 42,
) -> dict:
    """Percentile confidence interval for one model's metric."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    groups = np.asarray(groups)
    _, idx_by_match = _match_indices(groups)
    n = len(idx_by_match)
    rng = np.random.default_rng(seed)

    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, n, n)
        sel = np.concatenate([idx_by_match[i] for i in pick])
        stats[b] = _metric(y[sel], p[sel], metric)

    stats = stats[np.isfinite(stats)]
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "metric": metric,
        "point": _metric(y, p, metric),
        "lo": float(lo),
        "hi": float(hi),
        "se": float(stats.std(ddof=1)),
        "n_boot": int(len(stats)),
        "n_matches": int(n),
    }


def paired_bootstrap(
    y, p_a, p_b, groups, metric: str = "brier", n_boot: int = 1000,
    alpha: float = 0.05, seed: int = 42, label_a: str = "A", label_b: str = "B",
) -> dict:
    """Test whether model A differs from model B on the same shots.

    Returns the distribution of (metric_a - metric_b). For Brier and log loss
    a negative difference means A is better; for AUC, positive means A is
    better. The interval excluding zero is the significance test.
    """
    y = np.asarray(y, dtype=int)
    p_a = np.asarray(p_a, dtype=float)
    p_b = np.asarray(p_b, dtype=float)
    groups = np.asarray(groups)
    _, idx_by_match = _match_indices(groups)
    n = len(idx_by_match)
    rng = np.random.default_rng(seed)

    diffs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, n, n)
        sel = np.concatenate([idx_by_match[i] for i in pick])
        diffs[b] = _metric(y[sel], p_a[sel], metric) - _metric(y[sel], p_b[sel], metric)

    diffs = diffs[np.isfinite(diffs)]
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    obs = _metric(y, p_a, metric) - _metric(y, p_b, metric)
    # Two-sided bootstrap p-value: how often the difference changes sign.
    p_value = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())

    better = "A" if ((metric in {"brier", "log_loss"}) == (obs < 0)) else "B"
    return {
        "metric": metric,
        "model_a": label_a,
        "model_b": label_b,
        "diff": float(obs),
        "lo": float(lo),
        "hi": float(hi),
        "p_value": float(min(1.0, p_value)),
        "significant": bool(lo > 0 or hi < 0),
        "better": better if (lo > 0 or hi < 0) else "tie",
        "n_boot": int(len(diffs)),
    }


def compare_all(
    y, preds: dict, groups, reference: str, metric: str = "brier",
    n_boot: int = 1000, seed: int = 42,
) -> pd.DataFrame:
    """Every model against one reference, as a tidy table."""
    rows = []
    for name, p in preds.items():
        if name == reference:
            continue
        r = paired_bootstrap(y, p, preds[reference], groups, metric=metric,
                             n_boot=n_boot, seed=seed, label_a=name,
                             label_b=reference)
        ci = bootstrap_ci(y, p, groups, metric=metric, n_boot=n_boot, seed=seed)
        rows.append({
            "model": name,
            metric: ci["point"],
            f"{metric}_lo": ci["lo"],
            f"{metric}_hi": ci["hi"],
            f"vs_{reference}": r["diff"],
            "diff_lo": r["lo"],
            "diff_hi": r["hi"],
            "p_value": r["p_value"],
            "significant": r["significant"],
        })
    return pd.DataFrame(rows).sort_values(metric).reset_index(drop=True)


def seed_stability(fit_predict_fn, n_seeds: int = 5) -> pd.DataFrame:
    """Refit under several random seeds to show the results are not a fluke.

    `fit_predict_fn(seed)` must return a dict of metrics.
    """
    rows = []
    for s in range(n_seeds):
        m = fit_predict_fn(s)
        m["seed"] = s
        rows.append(m)
    df = pd.DataFrame(rows)
    summary = df.drop(columns="seed").agg(["mean", "std", "min", "max"]).T
    summary.columns = ["mean", "std", "min", "max"]
    return summary.reset_index().rename(columns={"index": "metric"})
