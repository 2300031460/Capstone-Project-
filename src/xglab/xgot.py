"""Post-shot expected goals (xGOT) and goalkeeper shot-stopping.

Standard xG asks: *how good was this chance?* -- everything known the instant
before the ball is struck. xGOT asks a different question: *given the shot was
on target, how well was it placed?* -- which additionally uses where in the
goal mouth the ball actually arrived.

Two shots from identical positions with identical xG can have very different
xGOT: one drilled at the goalkeeper's chest, one bent inside the far post.
That difference is shot execution, isolated from chance quality.

Chaining the two gives a three-stage decomposition of every goal:

    chance creation  ->  xG
    shot execution   ->  xGOT - xG   (positive means better placed than the
                                      chance deserved; off-target shots score
                                      zero xGOT, so wild finishing is penalised)
    goalkeeping      ->  xGOT faced - goals conceded  ("goals prevented")

The goal mouth in StatsBomb coordinates spans y in [36, 44] and z in
[0, 2.67]; the model is trained only on shots that reached it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GOAL_Y_MIN, GOAL_Y_MAX = 36.0, 44.0
GOAL_Y_CENTRE = 40.0
CROSSBAR_Z = 2.67

# Outcomes where the ball was heading into the goal mouth. "Saved Off Target"
# is excluded: the keeper touched it, but it was missing anyway.
ON_TARGET_OUTCOMES = {"Goal", "Saved", "Saved to Post"}

XGOT_FEATURES = [
    "placement_y_offset", "placement_z", "placement_corner_dist",
    "placement_post_dist", "placement_in_corner", "placement_height_band",
    "xg", "distance", "angle", "is_header", "first_time",
    "gk_dist_off_line", "gk_dist_to_shot_line",
]


def is_on_target(df: pd.DataFrame) -> pd.Series:
    """Shots that reached the goal mouth, with a recorded end location."""
    return df["outcome"].isin(ON_TARGET_OUTCOMES) & df["end_y"].notna() & df["end_z"].notna()


def placement_features(df: pd.DataFrame) -> pd.DataFrame:
    """Where in the goal mouth the ball arrived."""
    out = df.copy()
    y = out["end_y"].astype(float)
    z = out["end_z"].astype(float).clip(lower=0.0)

    out["placement_y_offset"] = (y - GOAL_Y_CENTRE).abs()
    out["placement_z"] = z
    # Distance to the nearer post, along the goal line.
    out["placement_post_dist"] = np.minimum(
        (y - GOAL_Y_MIN).abs(), (y - GOAL_Y_MAX).abs()
    )
    # Distance to the nearest top corner -- the hardest place to save.
    dy = out["placement_post_dist"]
    dz = (CROSSBAR_Z - z).abs()
    out["placement_corner_dist"] = np.hypot(dy, dz)
    out["placement_in_corner"] = (
        (out["placement_post_dist"] <= 1.5) & ((z >= 1.2) | (z <= 0.4))
    ).astype(int)
    out["placement_height_band"] = pd.cut(
        z, [-0.01, 0.4, 1.2, 2.0, 99], labels=False
    ).astype(float)
    return out


def train_xgot_model(shots: pd.DataFrame, xg_col: str = "xg"):
    """Fit P(goal | on target, placement, chance quality).

    Returns (fitted_pipeline, feature_columns).
    """
    from xgboost import XGBClassifier
    from sklearn.pipeline import Pipeline

    from . import config as C

    d = placement_features(shots).rename(columns={xg_col: "xg"})
    feats = [f for f in XGOT_FEATURES if f in d.columns]

    model = Pipeline(
        [
            (
                "clf",
                XGBClassifier(
                    n_estimators=400,
                    learning_rate=0.04,
                    max_depth=4,
                    min_child_weight=15,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_lambda=2.0,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=C.RANDOM_STATE,
                    n_jobs=-1,
                ),
            )
        ]
    )
    model.fit(d[feats], d["is_goal"].to_numpy())
    return model, feats


def add_xgot(shots: pd.DataFrame, model, feats, xg_col: str = "xg") -> pd.DataFrame:
    """Attach an xgot column to every shot.

    Off-target and blocked shots are assigned xGOT = 0: the ball never
    threatened the goal, which is precisely the information that makes xGOT a
    fair measure of execution rather than of luck.
    """
    out = shots.copy()
    ot = is_on_target(out)
    out["on_target"] = ot.astype(int)
    out["xgot"] = 0.0

    if ot.any():
        d = placement_features(out.loc[ot]).rename(columns={xg_col: "xg"})
        out.loc[ot, "xgot"] = model.predict_proba(d[feats])[:, 1]

    # Execution: how much better (or worse) the placement was than the chance.
    out["execution"] = out["xgot"] - out[xg_col]
    return out


def goalkeeper_ratings(shots: pd.DataFrame, min_shots: int = 20) -> pd.DataFrame:
    """Goals prevented, per goalkeeper.

    The keeper facing each shot is identified from the freeze frame, so credit
    lands on the player rather than on the club. Only on-target shots count --
    a keeper deserves neither credit nor blame for a shot flying into the stand.
    """
    ot = shots[(shots["on_target"] == 1) & shots["gk_name"].notna()].copy()
    if ot.empty:
        return pd.DataFrame()

    g = ot.groupby(["gk_id", "gk_name"], as_index=False).agg(
        team=("opponent", "first"),
        competition=("competition", "first"),
        shots_faced=("is_goal", "size"),
        goals_conceded=("is_goal", "sum"),
        xgot_faced=("xgot", "sum"),
        xg_faced=("xg", "sum"),
        var=("xgot", lambda s: float((s * (1 - s)).sum())),
    )
    g = g[g["shots_faced"] >= min_shots].copy()
    if g.empty:
        return g

    # Positive means the keeper saved more than the shots faced deserved.
    g["goals_prevented"] = g["xgot_faced"] - g["goals_conceded"]
    g["save_pct"] = 1 - g["goals_conceded"] / g["shots_faced"]
    g["prevented_per_shot"] = g["goals_prevented"] / g["shots_faced"]

    # Same exact Poisson-binomial noise floor used for finishing.
    sd = np.sqrt(g["var"].clip(lower=1e-9))
    g["prevented_se"] = sd
    g["prevented_lo95"] = g["goals_prevented"] - 1.96 * sd
    g["prevented_hi95"] = g["goals_prevented"] + 1.96 * sd
    g["z_score"] = g["goals_prevented"] / sd
    g["significant"] = (g["prevented_lo95"] > 0) | (g["prevented_hi95"] < 0)

    return g.sort_values("goals_prevented", ascending=False).reset_index(drop=True)


def finishing_with_execution(shots: pd.DataFrame, min_shots: int = 20) -> pd.DataFrame:
    """Per-player decomposition into chance quality, execution and outcome."""
    t = shots.groupby(["player_id", "player"], as_index=False).agg(
        team=("team", "first"),
        competition=("competition", "first"),
        shots=("is_goal", "size"),
        goals=("is_goal", "sum"),
        xg=("xg", "sum"),
        xgot=("xgot", "sum"),
        on_target=("on_target", "sum"),
    )
    t = t[t["shots"] >= min_shots].copy()
    t["gax"] = t["goals"] - t["xg"]
    t["execution"] = t["xgot"] - t["xg"]     # placement quality vs chance quality
    t["conversion"] = t["goals"] - t["xgot"]  # beating the keeper once on target
    t["on_target_pct"] = t["on_target"] / t["shots"]
    return t.sort_values("execution", ascending=False).reset_index(drop=True)
