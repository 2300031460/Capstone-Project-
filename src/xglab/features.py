"""Shot feature engineering.

Three families of features:

1. Geometry      -- distance and the angle subtended by the goalposts.
2. Freeze frame  -- who was standing where at the instant of the shot. This is
                    the family most student xG models omit, and the one that
                    separates "penalty spot into an empty net" from "penalty
                    spot into a crowded box".
3. Context       -- body part, play pattern, and game state (score, clock).

StatsBomb pitch coordinates: 120 x 80, attacking towards x = 120.
The goal spans y = 36 to y = 44.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from . import config as C

GOAL_X = C.PITCH_LENGTH
POST_A = (GOAL_X, 36.0)
POST_B = (GOAL_X, 44.0)
GOAL_WIDTH = 8.0

BOOL_COLS = [
    "first_time", "one_on_one", "open_goal", "deflected",
    "redirect", "follows_dribble", "under_pressure", "aerial_won", "is_home",
]
CAT_COLS = ["body_part", "shot_type", "technique", "play_pattern", "position"]


def shot_angle(x: float, y: float) -> float:
    """Angle in radians subtended at (x, y) by the two goalposts.

    Uses the cosine rule, which stays well defined for shots from any position
    including behind the goal line, unlike the common arctan2 shortcut.
    """
    a = math.hypot(GOAL_X - x, y - POST_A[1])
    b = math.hypot(GOAL_X - x, y - POST_B[1])
    if a == 0 or b == 0:
        return 0.0
    cos_c = (a * a + b * b - GOAL_WIDTH * GOAL_WIDTH) / (2 * a * b)
    return math.acos(max(-1.0, min(1.0, cos_c)))


def _in_cone(px: float, py: float, sx: float, sy: float) -> bool:
    """Is (px, py) inside the triangle formed by the shot and both posts?

    Barycentric sign test. A defender inside this triangle is physically
    between the ball and some part of the goal mouth.
    """
    def sign(ax, ay, bx, by, cx, cy):
        return (ax - cx) * (by - cy) - (bx - cx) * (ay - cy)

    d1 = sign(px, py, sx, sy, POST_A[0], POST_A[1])
    d2 = sign(px, py, POST_A[0], POST_A[1], POST_B[0], POST_B[1])
    d3 = sign(px, py, POST_B[0], POST_B[1], sx, sy)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def _point_to_segment(px, py, ax, ay, bx, by) -> float:
    """Shortest distance from a point to a line segment."""
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def freeze_frame_features(ff_json, sx: float, sy: float) -> dict:
    """Derive defensive-pressure and goalkeeper features from a freeze frame."""
    blank = {
        "ff_available": 0,
        "opponents_in_cone": np.nan,
        "teammates_in_cone": np.nan,
        "opponents_within_2": np.nan,
        "opponents_within_5": np.nan,
        "nearest_opponent_dist": np.nan,
        "gk_present": 0,
        "gk_dist_to_shot": np.nan,
        "gk_dist_off_line": np.nan,
        "gk_lateral_offset": np.nan,
        "gk_in_cone": np.nan,
        "gk_dist_to_shot_line": np.nan,
        "gk_id": np.nan,
        "gk_name": None,
    }
    if ff_json is None or (isinstance(ff_json, float) and pd.isna(ff_json)):
        return blank
    try:
        frame = json.loads(ff_json)
    except (TypeError, ValueError):
        return blank
    if not frame:
        return blank

    opp_cone = tm_cone = w2 = w5 = 0
    nearest = math.inf
    out = dict(blank)
    out["ff_available"] = 1

    for p in frame:
        loc = p.get("location") or []
        if len(loc) < 2:
            continue
        px, py = float(loc[0]), float(loc[1])
        is_mate = bool(p.get("teammate"))
        pos = ((p.get("position") or {}).get("name")) or ""
        in_cone = _in_cone(px, py, sx, sy)

        if is_mate:
            tm_cone += int(in_cone)
            continue

        opp_cone += int(in_cone)
        d = math.hypot(px - sx, py - sy)
        nearest = min(nearest, d)
        w2 += int(d <= 2.0)
        w5 += int(d <= 5.0)

        if pos == "Goalkeeper":
            out["gk_present"] = 1
            # Identity of the keeper facing the shot, so shot-stopping can be
            # attributed to a player rather than to a team.
            out["gk_id"] = (p.get("player") or {}).get("id", np.nan)
            out["gk_name"] = (p.get("player") or {}).get("name")
            out["gk_dist_to_shot"] = d
            out["gk_dist_off_line"] = GOAL_X - px
            out["gk_lateral_offset"] = abs(py - C.GOAL_Y)
            out["gk_in_cone"] = int(in_cone)
            # How far the keeper stands from the straight ball-to-goal-centre line.
            out["gk_dist_to_shot_line"] = _point_to_segment(
                px, py, sx, sy, GOAL_X, C.GOAL_Y
            )

    out["opponents_in_cone"] = opp_cone
    out["teammates_in_cone"] = tm_cone
    out["opponents_within_2"] = w2
    out["opponents_within_5"] = w5
    out["nearest_opponent_dist"] = nearest if math.isfinite(nearest) else np.nan
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return `df` with all model features attached."""
    df = df.copy()
    df = df[df["x"].notna() & df["y"].notna()].reset_index(drop=True)

    # --- geometry -------------------------------------------------------
    df["distance"] = np.hypot(GOAL_X - df["x"], df["y"] - C.GOAL_Y)
    df["angle"] = [shot_angle(x, y) for x, y in zip(df["x"], df["y"])]
    df["angle_deg"] = np.degrees(df["angle"])
    df["x_dist"] = GOAL_X - df["x"]
    df["y_offset"] = (df["y"] - C.GOAL_Y).abs()
    df["dist_x_angle"] = df["distance"] * df["angle"]
    df["inv_distance"] = 1.0 / df["distance"].clip(lower=0.5)
    df["log_distance"] = np.log1p(df["distance"])
    df["is_central"] = (df["y_offset"] <= 8).astype(int)

    # --- freeze frame ---------------------------------------------------
    ff = pd.DataFrame(
        [
            freeze_frame_features(f, x, y)
            for f, x, y in zip(df["freeze_frame"], df["x"], df["y"])
        ]
    )
    df = pd.concat([df, ff], axis=1)

    # Defensive traffic relative to how open the shooting angle already is.
    df["cone_congestion"] = df["opponents_in_cone"] / df["angle_deg"].clip(lower=1.0)

    # --- context --------------------------------------------------------
    df["score_diff"] = df["goals_for_before"] - df["goals_against_before"]
    df["is_losing"] = (df["score_diff"] < 0).astype(int)
    df["is_winning"] = (df["score_diff"] > 0).astype(int)
    df["match_minute"] = df["minute"].fillna(0)
    df["is_late"] = (df["match_minute"] >= 75).astype(int)
    df["is_second_half"] = (df["period"].fillna(1) >= 2).astype(int)

    for c in BOOL_COLS:
        if c in df.columns:
            df[c] = df[c].fillna(False).astype(int)

    for c in CAT_COLS:
        if c in df.columns:
            df[c] = df[c].fillna("Unknown").astype(str)

    df["is_penalty"] = (df["shot_type"] == "Penalty").astype(int)
    df["is_free_kick"] = (df["shot_type"] == "Free Kick").astype(int)
    df["is_header"] = (df["body_part"] == "Head").astype(int)

    return df


NUMERIC_FEATURES = [
    "distance", "angle", "angle_deg", "x_dist", "y_offset", "dist_x_angle",
    "inv_distance", "log_distance", "is_central",
    "opponents_in_cone", "teammates_in_cone", "opponents_within_2",
    "opponents_within_5", "nearest_opponent_dist", "cone_congestion",
    "gk_present", "gk_dist_to_shot", "gk_dist_off_line", "gk_lateral_offset",
    "gk_in_cone", "gk_dist_to_shot_line",
    "score_diff", "is_losing", "is_winning", "match_minute", "is_late",
    "is_second_half",
    "first_time", "one_on_one", "open_goal", "follows_dribble",
    "under_pressure", "aerial_won", "is_home", "is_header", "is_free_kick",
]

# The two features every xG model since Pollard (2004) has used.
BASELINE_FEATURES = ["distance", "angle"]

# Ablation set: everything except the freeze-frame family, used to measure
# exactly how much the player-position data is worth.
FREEZE_PREFIXES = ("opponents_", "teammates_", "gk_", "nearest_opponent", "cone_")
NO_FREEZE_FEATURES = [
    f for f in NUMERIC_FEATURES if not f.startswith(FREEZE_PREFIXES)
]

# Game-state features, held out separately to test whether score and clock
# genuinely carry signal beyond geometry.
GAME_STATE_FEATURES = ["score_diff", "is_losing", "is_winning", "match_minute", "is_late"]

CATEGORICAL_FEATURES = ["body_part", "shot_type", "technique", "play_pattern"]
