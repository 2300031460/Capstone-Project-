"""Possession chains and Expected Threat.

Everything else in this project is shot-centric: it can say who shot and who
saved, but the through-ball that split the defence receives no credit at all.
This module values what happens *before* the shot.

Two pieces:

**SPADL conversion.** Raw StatsBomb events are reshaped into the schema
`socceraction` expects and converted to SPADL, the common action format of
Decroos et al. (2019). Using the published library rather than a bespoke
parser means the action definitions are the ones the literature uses.

**Expected Threat (xT).** Karun Singh's grid model, fitted here on the corpus
rather than borrowed pre-trained. Each pitch cell carries a value equal to the
probability that possession there eventually becomes a goal:

    xT(z) = s(z)·g(z) + m(z)·Σ_z' T(z→z')·xT(z')

where s and m are the probabilities of shooting or moving from cell z, g is
the probability a shot from z scores, and T is the move transition matrix.
The recursion is solved by iteration to a fixed point.

A move's value is then the change in threat between where it started and where
it ended, which is what lets a chain be decomposed action by action.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

# Top-level keys every StatsBomb event carries; anything else that is a dict is
# the type-specific payload socceraction expects in an "extra" column.
_STANDARD_KEYS = {
    "id", "index", "period", "timestamp", "minute", "second", "type",
    "possession", "possession_team", "play_pattern", "team", "player",
    "position", "location", "duration", "under_pressure", "related_events",
    "tactics", "off_camera", "out", "counterpress",
}


def _nm(d: Any, *keys: str, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
        if cur is None:
            return default
    return cur


def to_socceraction_frame(events: list[dict], match_id: int) -> pd.DataFrame:
    """Reshape raw StatsBomb JSON into the frame socceraction's loader returns.

    socceraction's converter expects its own loader schema rather than raw
    event JSON, so this adapter bridges the two. The type-specific payload is
    bundled into `extra` exactly as the library expects.
    """
    rows = []
    for e in events:
        extra = {
            k: v for k, v in e.items()
            if k not in _STANDARD_KEYS and isinstance(v, dict)
        }
        rows.append({
            "game_id": match_id,
            "event_id": e.get("id"),
            "index": e.get("index"),
            "period_id": e.get("period"),
            "timestamp": e.get("timestamp"),
            "minute": e.get("minute"),
            "second": e.get("second"),
            "type_id": _nm(e, "type", "id"),
            "type_name": _nm(e, "type", "name"),
            "team_id": _nm(e, "team", "id"),
            "team_name": _nm(e, "team", "name"),
            "player_id": _nm(e, "player", "id"),
            "player_name": _nm(e, "player", "name"),
            "possession": e.get("possession"),
            "possession_team_id": _nm(e, "possession_team", "id"),
            "play_pattern_name": _nm(e, "play_pattern", "name"),
            "location": e.get("location"),
            "duration": e.get("duration"),
            "under_pressure": e.get("under_pressure"),
            "related_events": e.get("related_events"),
            "extra": extra,
        })
    return pd.DataFrame(rows)


def to_spadl(events: list[dict], match_id: int, home_team_id: int) -> pd.DataFrame:
    """Convert one match to SPADL actions, keeping possession ids attached."""
    import socceraction.spadl as spadl
    import socceraction.spadl.statsbomb as sbc

    frame = to_socceraction_frame(events, match_id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actions = sbc.convert_to_actions(frame, home_team_id=home_team_id)
        actions = spadl.add_names(actions)
        # SPADL keeps each team's original attacking direction. Without this
        # every away-team action is mirrored and the xT grid is meaningless.
        actions = spadl.play_left_to_right(actions, home_team_id=home_team_id)

    # Carry possession id and player name across. Names cannot be recovered
    # later from the shot table alone: a pure creator who never shoots would
    # have no name at all.
    idx = frame.set_index("event_id")
    actions["possession"] = actions["original_event_id"].map(idx["possession"])
    actions["player_name"] = actions["original_event_id"].map(idx["player_name"])
    actions["team_name"] = actions["original_event_id"].map(idx["team_name"])
    actions["game_id"] = match_id
    return actions


# --------------------------------------------------------------- xT model
class ExpectedThreat:
    """Grid-based Expected Threat, fitted on SPADL actions.

    Deliberately implemented here rather than loaded pre-trained: a borrowed
    grid encodes another competition's shooting rates, and one of this
    project's findings is that those rates differ between competitions.
    """

    def __init__(self, n_x: int = 16, n_y: int = 12, n_iter: int = 20):
        self.n_x, self.n_y, self.n_iter = n_x, n_y, n_iter
        self.xt: np.ndarray | None = None
        self.shot_prob: np.ndarray | None = None
        self.move_prob: np.ndarray | None = None
        self.goal_prob: np.ndarray | None = None

    def _cell(self, x, y, length=105.0, width=68.0):
        """Map SPADL pitch coordinates to grid indices."""
        xi = np.clip((np.asarray(x, dtype=float) / length * self.n_x).astype(int),
                     0, self.n_x - 1)
        yi = np.clip((np.asarray(y, dtype=float) / width * self.n_y).astype(int),
                     0, self.n_y - 1)
        return xi, yi

    def fit(self, actions: pd.DataFrame) -> "ExpectedThreat":
        move_types = {"pass", "cross", "dribble", "take_on"}
        a = actions[actions["type_name"].isin(move_types | {"shot"})].copy()
        a = a.dropna(subset=["start_x", "start_y"])

        sx, sy = self._cell(a["start_x"], a["start_y"])
        a["_sx"], a["_sy"] = sx, sy
        a["_is_shot"] = (a["type_name"] == "shot").astype(int)
        a["_is_goal"] = ((a["type_name"] == "shot")
                         & (a["result_name"] == "success")).astype(int)
        a["_is_move"] = a["type_name"].isin(move_types).astype(int)
        # Only successful moves keep possession, so only those transition.
        a["_move_ok"] = (a["_is_move"] & (a["result_name"] == "success")).astype(int)

        shape = (self.n_x, self.n_y)
        counts = np.zeros(shape)
        shots = np.zeros(shape)
        goals = np.zeros(shape)
        moves = np.zeros(shape)
        trans = np.zeros((self.n_x, self.n_y, self.n_x, self.n_y))

        np.add.at(counts, (a["_sx"], a["_sy"]), 1)
        np.add.at(shots, (a["_sx"], a["_sy"]), a["_is_shot"])
        np.add.at(goals, (a["_sx"], a["_sy"]), a["_is_goal"])
        np.add.at(moves, (a["_sx"], a["_sy"]), a["_is_move"])

        mv = a[a["_move_ok"] == 1].dropna(subset=["end_x", "end_y"])
        ex, ey = self._cell(mv["end_x"], mv["end_y"])
        np.add.at(trans, (mv["_sx"], mv["_sy"], ex, ey), 1)

        with np.errstate(invalid="ignore", divide="ignore"):
            self.shot_prob = np.nan_to_num(shots / counts)
            self.move_prob = np.nan_to_num(moves / counts)
            self.goal_prob = np.nan_to_num(goals / np.where(shots > 0, shots, np.nan))
            tot = trans.sum(axis=(2, 3), keepdims=True)
            self.trans = np.nan_to_num(trans / np.where(tot > 0, tot, np.nan))

        # Fixed-point iteration; converges in a handful of passes.
        xt = np.zeros(shape)
        for _ in range(self.n_iter):
            moved = np.einsum("ijkl,kl->ij", self.trans, xt)
            xt = self.shot_prob * self.goal_prob + self.move_prob * moved
        self.xt = xt
        return self

    def value(self, x, y) -> np.ndarray:
        """Threat of holding the ball at a location."""
        if self.xt is None:
            raise RuntimeError("fit() must be called first")
        xi, yi = self._cell(x, y)
        return self.xt[xi, yi]

    def rate(self, actions: pd.DataFrame) -> pd.Series:
        """Threat added by each action: value at the end minus at the start.

        Only successful moves are credited. Shots are valued separately by the
        xG model, so they receive no xT here and the two never double-count.
        """
        move_types = {"pass", "cross", "dribble", "take_on"}
        ok = (actions["type_name"].isin(move_types)
              & (actions["result_name"] == "success")
              & actions["start_x"].notna() & actions["end_x"].notna())
        out = pd.Series(0.0, index=actions.index)
        if ok.any():
            sub = actions.loc[ok]
            out.loc[ok] = (self.value(sub["end_x"], sub["end_y"])
                           - self.value(sub["start_x"], sub["start_y"]))
        return out


def build_chains(actions: pd.DataFrame, xt_model: ExpectedThreat) -> pd.DataFrame:
    """Attach xT deltas and chain positions to every action."""
    a = actions.copy()
    a["xt_delta"] = xt_model.rate(a)
    a["xt_start"] = np.where(a["start_x"].notna(),
                             xt_model.value(a["start_x"].fillna(0),
                                            a["start_y"].fillna(0)), np.nan)
    a = a.sort_values(["game_id", "period_id", "time_seconds"]).reset_index(drop=True)
    a["action_in_chain"] = a.groupby(["game_id", "possession"]).cumcount()
    return a


def chain_summary(chains: pd.DataFrame) -> pd.DataFrame:
    """One row per possession: length, threat generated, and how it ended."""
    g = chains.groupby(["game_id", "possession"], as_index=False).agg(
        team_id=("team_id", "first"),
        n_actions=("type_name", "size"),
        xt_total=("xt_delta", "sum"),
        ended_in_shot=("type_name", lambda s: int((s == "shot").any()),),
        ended_in_goal=("result_name", lambda s: 0),
        start_time=("time_seconds", "min"),
        period_id=("period_id", "first"),
    )
    goals = (chains[(chains["type_name"] == "shot")
                    & (chains["result_name"] == "success")]
             .groupby(["game_id", "possession"]).size().rename("goals"))
    g = g.merge(goals, on=["game_id", "possession"], how="left")
    g["goals"] = g["goals"].fillna(0).astype(int)
    g["ended_in_goal"] = (g["goals"] > 0).astype(int)
    return g


def key_action(chain: pd.DataFrame) -> pd.Series | None:
    """The action that raised scoring probability most in one possession.

    Reported as the largest measured increase in threat, not as a causal
    claim about what "caused" the goal.
    """
    moves = chain[chain["xt_delta"] > 0]
    if moves.empty:
        return None
    return moves.loc[moves["xt_delta"].idxmax()]
