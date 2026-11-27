"""Game state: does pressure change conversion, or shot selection?

The intuitive claim is that a chance in the 89th minute with the team a goal
down is somehow harder to convert than the same chance at 0-0. That is a
testable claim, and this module tests it rather than assuming it.

The design separates two things that are easy to confuse:

*   **Selection** -- does game state change the *quality of chances taken*?
*   **Conversion** -- does game state change the *probability a chance of given
    quality is scored*?

Only the second would justify adding a "pressure" term to an xG model. The
first is a description of how teams behave, which is interesting in its own
right but belongs in the analysis, not in the model.

The test for conversion is calibration-based: within a game state, compare
goals actually scored against goals the model expected. Under the null that
pressure does not affect conversion, that difference is centred on zero with
the exact Poisson-binomial standard deviation of the shots involved. No
arbitrary index is invented, because there would be nothing to validate it
against.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def add_state(shots: pd.DataFrame, late_minute: int = 75) -> pd.DataFrame:
    """Label each shot with its game state."""
    d = shots.copy()
    d["state"] = np.select(
        [d["score_diff"] < 0, d["score_diff"] == 0, d["score_diff"] > 0],
        ["losing", "level", "winning"], default="level",
    )
    d["late"] = (d["minute"] >= late_minute).astype(int)
    d["desperation"] = ((d["score_diff"] < 0) & (d["minute"] >= 80)).astype(int)
    return d


def _bucket_test(d: pd.DataFrame, xg_col: str) -> dict:
    """Observed minus expected goals, against the exact luck-only spread."""
    exp = float(d[xg_col].sum())
    obs = int(d["is_goal"].sum())
    var = float((d[xg_col] * (1 - d[xg_col])).sum())
    sd = np.sqrt(var) if var > 0 else np.nan
    z = (obs - exp) / sd if sd and np.isfinite(sd) and sd > 0 else np.nan
    return {
        "shots": int(len(d)),
        "xg_per_shot": float(d[xg_col].mean()),
        "conversion": float(d["is_goal"].mean()),
        "expected_goals": exp,
        "actual_goals": obs,
        "obs_minus_exp": obs - exp,
        "z": float(z),
        "ratio": obs / exp if exp > 0 else np.nan,
    }


def conversion_by_state(shots: pd.DataFrame, xg_col: str = "xg") -> pd.DataFrame:
    """Is a chance of given quality converted differently under pressure?"""
    d = add_state(shots)
    rows = []
    for state, g in d.groupby("state"):
        rows.append({"split": "score state", "bucket": state, **_bucket_test(g, xg_col)})
    for late, g in d.groupby("late"):
        rows.append({"split": "clock", "bucket": "late (75+)" if late else "early",
                     **_bucket_test(g, xg_col)})
    for desp, g in d.groupby("desperation"):
        rows.append({"split": "high pressure",
                     "bucket": "losing and 80+" if desp else "everything else",
                     **_bucket_test(g, xg_col)})
    for (state, late), g in d.groupby(["state", "late"]):
        rows.append({"split": "state x clock",
                     "bucket": f"{state}, {'late' if late else 'early'}",
                     **_bucket_test(g, xg_col)})
    return pd.DataFrame(rows)


def selection_by_state(shots: pd.DataFrame, xg_col: str = "xg") -> pd.DataFrame:
    """Does game state change the *quality* of chances a team takes?"""
    d = add_state(shots)
    out = d.groupby("state", as_index=False).agg(
        shots=("is_goal", "size"),
        xg_per_shot=(xg_col, "mean"),
        median_distance=("distance", "median"),
        mean_defenders=("opponents_in_cone", "mean"),
        pct_from_18plus=("distance", lambda s: float((s >= 18).mean())),
        conversion=("is_goal", "mean"),
    )
    ref = out.loc[out["state"] == "level", "xg_per_shot"]
    base = float(ref.iloc[0]) if len(ref) else float(d[xg_col].mean())
    out["xg_vs_level_pct"] = 100 * (out["xg_per_shot"] / base - 1)
    return out


def shot_rate_by_state(shots: pd.DataFrame) -> pd.DataFrame:
    """How often teams shoot in each state, per match-state minute.

    Losing teams shoot more and shoot worse; this quantifies the first half of
    that sentence, which the per-shot tables above cannot see.
    """
    d = add_state(shots)
    return d.groupby("state", as_index=False).agg(
        shots=("is_goal", "size"),
        matches=("match_id", "nunique"),
    ).assign(shots_per_match=lambda t: t["shots"] / t["matches"])


def summarise(shots: pd.DataFrame, xg_col: str = "xg") -> dict:
    """The finding, reduced to the numbers that go in the paper."""
    conv = conversion_by_state(shots, xg_col)
    sel = selection_by_state(shots, xg_col)

    hp = conv[(conv["split"] == "high pressure")
              & (conv["bucket"] == "losing and 80+")]
    winning = sel[sel["state"] == "winning"]
    losing = sel[sel["state"] == "losing"]

    # Thirteen buckets are tested at once, so an uncorrected 5% threshold
    # flags roughly one of them by chance alone -- the same multiple-comparison
    # trap the finishing analysis corrects for. Bonferroni is applied here.
    n_tests = int(conv["z"].notna().sum())
    crit = float(stats.norm.ppf(1 - 0.025 / max(n_tests, 1)))
    out = {
        "n_buckets_tested": n_tests,
        "max_abs_z_across_states": float(conv["z"].abs().max()),
        "bonferroni_critical_z": crit,
        "any_state_significant_uncorrected": bool((conv["z"].abs() > 1.96).any()),
        "any_state_significant": bool((conv["z"].abs() > crit).any()),
    }
    if len(hp):
        out["high_pressure_shots"] = int(hp["shots"].iloc[0])
        out["high_pressure_z"] = float(hp["z"].iloc[0])
        out["high_pressure_obs_minus_exp"] = float(hp["obs_minus_exp"].iloc[0])
    if len(winning) and len(losing):
        w = float(winning["xg_per_shot"].iloc[0])
        l = float(losing["xg_per_shot"].iloc[0])
        out["xg_per_shot_winning"] = w
        out["xg_per_shot_losing"] = l
        out["selection_gap_pct"] = 100 * (w / l - 1)
    return out
