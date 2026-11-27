"""Player finishing ratings, with the variance taken seriously.

The naive metric is goals minus expected goals (GAX). It is close to useless at
small sample sizes: a striker with 20 shots and +2.0 GAX is indistinguishable
from an average finisher having a good month. Davis and Robberechts (2024)
show this bias is severe enough to invalidate most published finishing claims.

Two corrections are applied here.

**Exact noise floor.** Under the null hypothesis that a player finishes exactly
as well as the model expects, their goal count is Poisson-binomial with
variance

    V = sum_j p_j (1 - p_j)

over their shots. That is the precise amount of GAX a perfectly average player
would accumulate by luck alone, and it is computable, not estimated.

**Empirical-Bayes shrinkage.** Treating observed GAX as true skill plus noise,
the population variance of true finishing skill is recovered by method of
moments:

    Var(observed per-shot GAX) = tau^2 + E[V / n^2]
    tau^2 = max(0, Var(observed) - E[V / n^2])

Each player is then shrunk toward zero in proportion to how noisy their own
sample is:

    shrunk = raw * tau^2 / (tau^2 + V / n^2)

A player with 400 shots keeps most of their signal; a player with 20 loses
nearly all of it, which is the correct answer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _agg(df: pd.DataFrame, xg_col: str, by: list[str]) -> pd.DataFrame:
    """Per-player totals plus the exact Poisson-binomial variance."""
    df = df.copy()
    df["_var"] = df[xg_col] * (1.0 - df[xg_col])
    out = df.groupby(by, as_index=False).agg(
        shots=("is_goal", "size"),
        goals=("is_goal", "sum"),
        xg=(xg_col, "sum"),
        var=("_var", "sum"),
        team=("team", "first"),
        competition=("competition", "first"),
    )
    out["gax"] = out["goals"] - out["xg"]
    out["xg_per_shot"] = out["xg"] / out["shots"]
    return out


def finishing_ratings(
    shots: pd.DataFrame,
    xg_col: str = "xg",
    min_shots: int = 20,
    by: list[str] | None = None,
) -> pd.DataFrame:
    """Raw and shrunk finishing ratings with confidence intervals.

    Only non-penalty shots should be passed in: penalties are a different
    skill and would otherwise dominate a striker's total.
    """
    by = by or ["player_id", "player"]
    t = _agg(shots, xg_col, by)
    t = t[t["shots"] >= min_shots].copy()
    if t.empty:
        return t

    # Per-shot rates, so players of different volume are comparable.
    rate = t["gax"] / t["shots"]
    noise_var = t["var"] / (t["shots"] ** 2)

    # Method of moments for the population variance of true skill.
    tau2 = max(0.0, float(np.var(rate, ddof=1) - noise_var.mean()))
    shrink = tau2 / (tau2 + noise_var) if tau2 > 0 else pd.Series(0.0, index=t.index)

    # Diagnostic: how much of the observed spread is pure binomial luck?
    # A ratio near 1.0 means finishing differences in this sample are
    # indistinguishable from chance.
    t["variance_ratio"] = float(np.var(rate, ddof=1) / noise_var.mean())
    t["tau2"] = tau2
    t["shrink_factor"] = shrink
    t["gax_per_shot"] = rate
    t["gax_per_shot_shrunk"] = rate * shrink
    t["gax_shrunk"] = t["gax_per_shot_shrunk"] * t["shots"]

    # 95% interval for GAX under the null of average finishing.
    sd = np.sqrt(t["var"])
    t["gax_se"] = sd
    t["gax_lo95"] = t["gax"] - 1.96 * sd
    t["gax_hi95"] = t["gax"] + 1.96 * sd
    # Standardised effect: how many SDs from average this player sits.
    t["z_score"] = t["gax"] / sd.replace(0, np.nan)
    t["significant"] = (t["gax_lo95"] > 0) | (t["gax_hi95"] < 0)

    # With hundreds of players tested at once, an uncorrected 5% threshold
    # produces roughly 5% false positives by construction. Benjamini-Hochberg
    # controls the false discovery rate across the whole player pool, which is
    # the honest test of whether ANY player is a demonstrably better finisher.
    from scipy import stats

    t["p_value"] = 2 * (1 - stats.norm.cdf(t["z_score"].abs().fillna(0)))
    order = t["p_value"].rank(method="first")
    t["bh_threshold"] = 0.05 * order / len(t)
    t["significant_fdr"] = t["p_value"] <= t["bh_threshold"]
    # Bonferroni is the strictest alternative, reported for completeness.
    t["significant_bonferroni"] = t["p_value"] <= 0.05 / len(t)

    return t.sort_values("gax_shrunk", ascending=False).reset_index(drop=True)


def split_half_reliability(
    shots: pd.DataFrame, xg_col: str = "xg", min_shots_per_half: int = 15, seed: int = 42
) -> dict:
    """Correlate a player's finishing across two random halves of their shots.

    This is the empirical test of whether finishing is a repeatable skill at
    all in this sample. A correlation near zero means GAX is measuring luck,
    and any ranking built on it is a ranking of luck.
    """
    rng = np.random.default_rng(seed)
    df = shots.copy()
    df["_half"] = rng.integers(0, 2, len(df))

    halves = []
    for h in (0, 1):
        sub = df[df["_half"] == h]
        a = _agg(sub, xg_col, ["player_id"])
        a = a[a["shots"] >= min_shots_per_half]
        halves.append(a.set_index("player_id")[["gax", "shots"]].add_suffix(f"_{h}"))

    m = halves[0].join(halves[1], how="inner")
    if len(m) < 10:
        return {"n_players": len(m), "correlation": float("nan"), "spearman": float("nan")}

    r = float(np.corrcoef(m["gax_0"], m["gax_1"])[0, 1])
    sp = float(pd.Series(m["gax_0"]).corr(pd.Series(m["gax_1"]), method="spearman"))
    # Spearman-Brown steps the split-half correlation up to full-sample reliability.
    sb = 2 * r / (1 + r) if r > -1 else float("nan")
    return {
        "n_players": int(len(m)),
        "correlation": r,
        "spearman": sp,
        "spearman_brown": float(sb),
    }


def team_ratings(shots: pd.DataFrame, xg_col: str = "xg") -> pd.DataFrame:
    """Attacking output per team: goals against expected goals."""
    t = shots.groupby(["competition", "team"], as_index=False).agg(
        shots=("is_goal", "size"),
        goals=("is_goal", "sum"),
        xg=(xg_col, "sum"),
    )
    t["gax"] = t["goals"] - t["xg"]
    t["xg_per_shot"] = t["xg"] / t["shots"]
    return t.sort_values("xg", ascending=False).reset_index(drop=True)
