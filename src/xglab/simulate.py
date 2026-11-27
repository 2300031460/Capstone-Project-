"""Match outcome probabilities from shot-level xG.

A team's goal count in a match is the number of successes in a series of
independent Bernoulli trials with *different* success probabilities -- one per
shot. That is a Poisson-binomial distribution.

Rather than Monte Carlo sampling, this module convolves the per-shot
probabilities directly, which gives the exact distribution in O(n^2) with no
sampling error. With roughly a dozen shots per team it costs microseconds, so
there is no reason to approximate it.

    P(team scores exactly k) = poisson_binomial(shot_xgs)[k]

Match outcome probabilities then follow from the outer product of the two
teams' goal distributions, under the standard assumption that the two teams'
shot outcomes are conditionally independent given their chance quality.

Expected points ("deserved points") is the headline output:

    xPts = 3 * P(win) + 1 * P(draw)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def poisson_binomial(probs) -> np.ndarray:
    """Exact PMF of the number of successes for independent, unequal p.

    Returns an array of length n+1 where element k is P(exactly k goals).
    """
    probs = np.asarray([p for p in probs if np.isfinite(p)], dtype=float)
    probs = np.clip(probs, 0.0, 1.0)
    pmf = np.array([1.0])
    for p in probs:
        # new[k] = old[k] * (1 - p) + old[k - 1] * p
        pmf = np.concatenate([pmf * (1 - p), [0.0]]) + np.concatenate([[0.0], pmf * p])
    return pmf


def outcome_probabilities(home_xgs, away_xgs) -> dict:
    """Win / draw / loss probabilities for one match."""
    ph = poisson_binomial(home_xgs)
    pa = poisson_binomial(away_xgs)
    joint = np.outer(ph, pa)

    idx_h = np.arange(len(ph))[:, None]
    idx_a = np.arange(len(pa))[None, :]

    p_home = float(joint[idx_h > idx_a].sum())
    p_draw = float(joint[idx_h == idx_a].sum())
    p_away = float(joint[idx_h < idx_a].sum())

    return {
        "p_home_win": p_home,
        "p_draw": p_draw,
        "p_away_win": p_away,
        "home_xg": float(np.sum(home_xgs)),
        "away_xg": float(np.sum(away_xgs)),
        "home_xpts": 3 * p_home + p_draw,
        "away_xpts": 3 * p_away + p_draw,
        "most_likely_home_goals": int(np.argmax(ph)),
        "most_likely_away_goals": int(np.argmax(pa)),
    }


def match_table(shots: pd.DataFrame, xg_col: str = "xg") -> pd.DataFrame:
    """One row per match with xG, outcome probabilities and actual result."""
    rows = []
    for match_id, g in shots.groupby("match_id"):
        home_team = g.loc[g["is_home"] == 1, "team"]
        away_team = g.loc[g["is_home"] == 0, "team"]
        if home_team.empty or away_team.empty:
            continue
        home, away = home_team.iloc[0], away_team.iloc[0]

        hs = g[g["team"] == home]
        as_ = g[g["team"] == away]
        res = outcome_probabilities(hs[xg_col].to_numpy(), as_[xg_col].to_numpy())

        hg, ag = int(hs["is_goal"].sum()), int(as_["is_goal"].sum())
        rows.append(
            {
                "match_id": match_id,
                "competition": g["competition"].iloc[0],
                "date": g["match_date"].iloc[0],
                "home_team": home,
                "away_team": away,
                "home_goals": hg,
                "away_goals": ag,
                "home_shots": len(hs),
                "away_shots": len(as_),
                **res,
                "actual_home_pts": 3 if hg > ag else (1 if hg == ag else 0),
                "actual_away_pts": 3 if ag > hg else (1 if hg == ag else 0),
            }
        )
    out = pd.DataFrame(rows)
    if len(out):
        # Positive means the team scored more than the chances deserved.
        out["home_luck"] = out["home_goals"] - out["home_xg"]
        out["away_luck"] = out["away_goals"] - out["away_xg"]
        out["result_deserved"] = np.where(
            out["home_goals"] > out["away_goals"],
            out["p_home_win"],
            np.where(out["home_goals"] < out["away_goals"], out["p_away_win"], out["p_draw"]),
        )
    return out


def league_table(matches: pd.DataFrame) -> pd.DataFrame:
    """Actual league table beside the deserved one.

    The gap between actual points and expected points is the part of a season
    attributable to finishing variance rather than chance creation.
    """
    rows = []
    for _, m in matches.iterrows():
        rows.append(
            {
                "team": m["home_team"], "competition": m["competition"],
                "pts": m["actual_home_pts"], "xpts": m["home_xpts"],
                "gf": m["home_goals"], "ga": m["away_goals"],
                "xgf": m["home_xg"], "xga": m["away_xg"], "played": 1,
            }
        )
        rows.append(
            {
                "team": m["away_team"], "competition": m["competition"],
                "pts": m["actual_away_pts"], "xpts": m["away_xpts"],
                "gf": m["away_goals"], "ga": m["home_goals"],
                "xgf": m["away_xg"], "xga": m["home_xg"], "played": 1,
            }
        )

    t = pd.DataFrame(rows).groupby(["competition", "team"], as_index=False).sum(numeric_only=True)
    t["pts_over_xpts"] = t["pts"] - t["xpts"]
    t["xgd"] = t["xgf"] - t["xga"]
    t["gd"] = t["gf"] - t["ga"]

    t["actual_rank"] = t.groupby("competition")["pts"].rank(ascending=False, method="min")
    t["deserved_rank"] = t.groupby("competition")["xpts"].rank(ascending=False, method="min")
    t["rank_delta"] = t["actual_rank"] - t["deserved_rank"]

    return t.sort_values(["competition", "xpts"], ascending=[True, False]).reset_index(drop=True)
