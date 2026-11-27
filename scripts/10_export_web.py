"""Stage 10: compact assets for the static website.

The dashboard exports from stage 5 are fine for Streamlit, which reads them
locally. A public site downloads them, so size matters.

The big win is dropping the JSON key repetition: 37,888 shot objects each
repeating nine field names costs 7.6 MB, while the same data as parallel
arrays plus one schema line costs a fraction of that. Coordinates are rounded
to one decimal (the pitch is 120 units long, so that is well past the
precision of the underlying annotation) and probabilities to three.

Usage:  python scripts/10_export_web.py
Output: web/data/*.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xglab import config as C

WEB = Path(__file__).resolve().parents[1] / "frontend" / "public" / "data"


def columnar(df: pd.DataFrame, cols: list[str], rounding: dict) -> dict:
    """Parallel arrays instead of a list of objects."""
    out = {"columns": cols, "rows": []}
    d = df[cols].copy()
    for c, n in rounding.items():
        if c in d.columns:
            d[c] = d[c].round(n)
    for c in cols:
        if d[c].dtype == object:
            d[c] = d[c].fillna("")
    out["rows"] = d.where(pd.notna(d), None).values.tolist()
    return out


def main() -> None:
    WEB.mkdir(parents=True, exist_ok=True)
    shots = pd.read_parquet(C.PROCESSED / "shots_scored.parquet")
    big4 = shots[shots["group"] == "big4"].copy()

    # ---------------------------------------------------------- shot maps
    cols = ["match_id", "team", "player", "minute", "x", "y", "xg", "xgot",
            "is_goal", "outcome", "body_part"]
    payload = columnar(big4, cols, {"x": 1, "y": 1, "xg": 3, "xgot": 3})
    (WEB / "shots.json").write_text(json.dumps(payload, separators=(",", ":")),
                                    encoding="utf-8")

    # ------------------------------------------------------------ matches
    m = pd.read_csv(C.REPORTS / "match_outcomes.csv")
    mcols = ["match_id", "competition", "date", "home_team", "away_team",
             "home_goals", "away_goals", "home_xg", "away_xg",
             "p_home_win", "p_draw", "p_away_win", "result_deserved"]
    mp = columnar(m, [c for c in mcols if c in m.columns],
                  {"home_xg": 2, "away_xg": 2, "p_home_win": 3,
                   "p_draw": 3, "p_away_win": 3, "result_deserved": 3})
    (WEB / "matches.json").write_text(json.dumps(mp, separators=(",", ":")),
                                      encoding="utf-8")

    # ------------------------------------------------------------- tables
    t = pd.read_csv(C.REPORTS / "league_tables.csv")
    tcols = ["competition", "team", "played", "pts", "xpts", "pts_over_xpts",
             "gf", "ga", "xgf", "xga", "actual_rank", "deserved_rank"]
    tp = columnar(t, [c for c in tcols if c in t.columns],
                  {"xpts": 1, "pts_over_xpts": 1, "xgf": 1, "xga": 1})
    (WEB / "tables.json").write_text(json.dumps(tp, separators=(",", ":")),
                                     encoding="utf-8")

    # ------------------------------------------- goal reconstructions
    chains = pd.read_parquet(C.PROCESSED / "chains.parquet")
    sizes = chains.groupby(["game_id", "possession"]).size().rename("n")
    goals = chains[(chains["type_name"] == "shot")
                   & (chains["result_name"] == "success")].join(
        sizes, on=["game_id", "possession"])
    goals = goals[goals["n"].between(6, 18)].copy()

    tot = (chains.groupby(["game_id", "possession"])["xt_delta"].sum()
           .rename("xt_total"))
    goals = goals.join(tot, on=["game_id", "possession"])
    goals = goals.nlargest(300, "xt_total")

    recon = []
    for _, g in goals.iterrows():
        ch = chains[(chains["game_id"] == g["game_id"])
                    & (chains["possession"] == g["possession"])]
        recon.append({
            "id": f"{int(g['game_id'])}-{int(g['possession'])}",
            "scorer": str(g["player_name"]),
            "team": str(g["team_name"]),
            "competition": str(g["competition"]),
            "total": round(float(g["xt_total"]), 4),
            "actions": [
                {
                    "t": str(a["type_name"]),
                    "p": str(a["player_name"]) if pd.notna(a["player_name"]) else "",
                    "x": round(float(a["start_x"]), 1) if pd.notna(a["start_x"]) else None,
                    "y": round(float(a["start_y"]), 1) if pd.notna(a["start_y"]) else None,
                    "ex": round(float(a["end_x"]), 1) if pd.notna(a["end_x"]) else None,
                    "ey": round(float(a["end_y"]), 1) if pd.notna(a["end_y"]) else None,
                    "d": round(float(a["xt_delta"]), 4),
                }
                for _, a in ch.iterrows()
            ],
        })
    (WEB / "goals.json").write_text(json.dumps(recon, separators=(",", ":")),
                                    encoding="utf-8")

    # ------------------------------------------------- model and summary
    model_src = C.MODELS / "xg_compact_trees.json"
    (WEB / "model.json").write_text(model_src.read_text(encoding="utf-8"),
                                    encoding="utf-8")

    metrics = json.loads((C.REPORTS / "metrics.json").read_text(encoding="utf-8"))
    findings = json.loads((C.REPORTS / "findings.json").read_text(encoding="utf-8"))
    try:
        experiments = json.loads(
            (C.REPORTS / "experiments.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        experiments = {}

    summary = {
        "n_shots": int(len(shots)),
        "n_matches": int(shots["match_id"].nunique()),
        "n_competitions": int(shots["competition"].nunique()),
        "n_goals": int(shots["is_goal"].sum()),
        "models": metrics.get("models", []),
        "threshold_demo": metrics.get("threshold_demo", {}),
        "finishing": findings.get("finishing", {}),
        "pressure": experiments.get("pressure", {}),
        "learning_curve": experiments.get("learning_curve", {}),
        "curve": (pd.read_csv(C.REPORTS / "learning_curve.csv")
                  .groupby(["n_train", "features"])["brier"].mean().unstack()
                  .round(5).reset_index().to_dict("records")
                  if (C.REPORTS / "learning_curve.csv").exists() else []),
        "competitions": sorted(shots["competition"].unique().tolist()),
    }
    (WEB / "summary.json").write_text(json.dumps(summary, indent=1),
                                      encoding="utf-8")

    total = sum(f.stat().st_size for f in WEB.glob("*.json"))
    print(f"web assets -> {WEB}")
    for f in sorted(WEB.glob("*.json")):
        print(f"  {f.stat().st_size / 1024:8.1f} KB  {f.name}")
    print(f"  {total / 1024:8.1f} KB  total")


if __name__ == "__main__":
    main()
