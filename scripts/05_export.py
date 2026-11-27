"""Stage 5: export artefacts for the web app.

Two things are produced.

**A compact model the browser can run.** The full model uses around forty
features, most of which a website visitor cannot supply. The interactive tool
only needs what a person can actually set by clicking a pitch, so a smaller
model is trained on exactly those inputs and exported as a flat JSON tree
dump.

ONNX was the obvious route and is deliberately not used: onnxruntime-web costs
roughly 10 MB of WebAssembly to evaluate a few hundred shallow trees, and the
xgboost-to-ONNX converter is fragile across versions. Walking the trees
directly is about forty lines of JavaScript, ships in a fraction of the size,
and has no runtime dependency at all. The exported values are verified against
scikit-learn before being written.

**Precomputed JSON.** Every league table, match result and shot map is static
once the season is over, so nothing needs to be computed on request. Serving
these files from a CDN is what makes the deployment scale for free.

Usage:  python scripts/05_export.py
Output: models/xg_compact_trees.json, app/static/*.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xglab import config as C

# Inputs a visitor can genuinely specify on an interactive pitch.
COMPACT_FEATURES = [
    "distance", "angle", "y_offset",
    "opponents_in_cone", "nearest_opponent_dist", "gk_dist_off_line",
    "is_header", "first_time", "under_pressure",
]

STATIC = C.MODELS


def train_compact(shots: pd.DataFrame):
    """Small, self-contained model for the browser."""
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from xgboost import XGBClassifier

    d = shots[(shots["group"] == "big4") & (shots["is_penalty"] == 0)].copy()
    X = d[COMPACT_FEATURES].astype("float32")
    y = d["is_goal"].to_numpy()

    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", XGBClassifier(
            n_estimators=250, learning_rate=0.05, max_depth=4,
            min_child_weight=25, subsample=0.85, colsample_bytree=0.85,
            reg_lambda=2.0, objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", random_state=C.RANDOM_STATE, n_jobs=-1,
        )),
    ])
    model.fit(X, y)
    return model, X, y


def export_tree_json(model, X) -> Path:
    """Flatten the booster into arrays a browser can walk without a library.

    XGBoost's native JSON model format is used rather than the text dump: the
    dump prints thresholds at reduced precision, and XGBoost compares splits in
    float32, so borderline shots take the wrong branch and the exported model
    silently disagrees with the original. The native format stores the exact
    float32 values.

    Each tree becomes parallel arrays indexed by node:
      f[i] -- feature index, -1 at a leaf
      t[i] -- split threshold, or the leaf value when f[i] is -1
      l/r[i] -- child indices
      d[i] -- 1 if missing values go left
    """
    booster = model.named_steps["clf"].get_booster()
    tmp = C.MODELS / "_booster.json"
    booster.save_model(str(tmp))
    raw = json.loads(tmp.read_text(encoding="utf-8"))
    tmp.unlink(missing_ok=True)

    gb = raw["learner"]["gradient_booster"]["model"]
    trees = []
    for t in gb["trees"]:
        left = [int(v) for v in t["left_children"]]
        trees.append({
            "f": [-1 if left[i] == -1 else int(v)
                  for i, v in enumerate(t["split_indices"])],
            "t": [float(v) for v in t["split_conditions"]],
            "l": left,
            "r": [int(v) for v in t["right_children"]],
            "d": [int(v) for v in t["default_left"]],
        })

    base_score = float(raw["learner"]["learner_model_param"].get("base_score", 0.5))
    # Trees sum in margin (log-odds) space, so the base rate enters as a logit.
    base_margin = (float(np.log(base_score / (1 - base_score)))
                   if 0.0 < base_score < 1.0 else 0.0)

    imputer = model.named_steps["impute"]
    payload = {
        "features": COMPACT_FEATURES,
        "medians": [float(v) for v in imputer.statistics_],
        "base_margin": base_margin,
        "trees": trees,
    }
    blob = json.dumps(payload, separators=(",", ":"))

    out = C.MODELS / "xg_compact_trees.json"
    out.write_text(blob, encoding="utf-8")
    STATIC.mkdir(parents=True, exist_ok=True)
    (STATIC / "xg_model.json").write_text(blob, encoding="utf-8")

    # Verify the flattened form reproduces scikit-learn, comparing in float32
    # exactly as XGBoost does internally.
    def score(row):
        margin = base_margin
        for tree in trees:
            i = 0
            while tree["f"][i] != -1:
                v = row[tree["f"][i]]
                if v is None or np.isnan(v):
                    i = tree["l"][i] if tree["d"][i] else tree["r"][i]
                elif np.float32(v) < np.float32(tree["t"][i]):
                    i = tree["l"][i]
                else:
                    i = tree["r"][i]
            margin += tree["t"][i]
        return 1.0 / (1.0 + np.exp(-margin))

    sample = X.head(500)
    imputed = imputer.transform(sample).astype(np.float32)
    mine = np.array([score(r) for r in imputed])
    sk = model.predict_proba(sample)[:, 1]
    diff = float(np.abs(mine - sk).max())
    print(f"  tree walk verified: max |json - sklearn| = {diff:.2e}")
    if diff > 1e-5:
        raise SystemExit(
            f"exported browser model disagrees with scikit-learn by {diff:.2e} "
            "-- refusing to ship it"
        )
    print(f"  wrote {out.name} ({out.stat().st_size / 1024:.0f} KB, "
          f"{len(trees)} trees)")
    return out


def export_static(shots: pd.DataFrame) -> None:
    """Precompute everything the front end needs."""
    STATIC.mkdir(parents=True, exist_ok=True)

    tables = pd.read_csv(C.REPORTS / "league_tables.csv")
    tables.round(3).to_json(STATIC / "league_tables.json", orient="records")

    matches = pd.read_csv(C.REPORTS / "match_outcomes.csv")
    keep = ["match_id", "competition", "date", "home_team", "away_team",
            "home_goals", "away_goals", "home_xg", "away_xg",
            "p_home_win", "p_draw", "p_away_win", "home_xpts", "away_xpts",
            "result_deserved"]
    matches[[c for c in keep if c in matches.columns]].round(4).to_json(
        STATIC / "matches.json", orient="records")

    big4 = shots[shots["group"] == "big4"]
    shot_cols = ["match_id", "team", "player", "minute", "x", "y", "xg", "xgot",
                 "is_goal", "shot_type", "body_part", "outcome"]
    big4[shot_cols].round(4).to_json(STATIC / "shots.json", orient="records")

    for name, path in [("goalkeeper_ratings", "goalkeepers"),
                       ("player_finishing", "players")]:
        f = C.REPORTS / f"{name}.csv"
        if f.exists():
            pd.read_csv(f).round(4).to_json(STATIC / f"{path}.json", orient="records")

    meta = {
        "n_shots": int(len(shots)),
        "n_matches": int(shots["match_id"].nunique()),
        "competitions": sorted(shots["competition"].unique().tolist()),
        "compact_features": COMPACT_FEATURES,
    }
    (STATIC / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    total = sum(f.stat().st_size for f in STATIC.glob("*.json"))
    print(f"  wrote {len(list(STATIC.glob('*.json')))} JSON files "
          f"({total / 1e6:.1f} MB total) -> {STATIC}")


def main() -> None:
    shots = pd.read_parquet(C.PROCESSED / "shots_scored.parquet")
    print(f"loaded {len(shots):,} scored shots")

    print("\ntraining compact browser model ...")
    model, X, y = train_compact(shots)
    joblib.dump({"model": model, "features": COMPACT_FEATURES},
                C.MODELS / "xg_compact.joblib")

    from xglab import evaluate as E
    from xglab import models as M

    d = shots[(shots["group"] == "big4") & (shots["is_penalty"] == 0)]
    oof = M.fit_predict_grouped(model, d, COMPACT_FEATURES, n_splits=5)
    res = E.evaluate(d["is_goal"].to_numpy(), oof, label="compact (browser)")
    print(f"  compact model: brier={res['brier']:.5f} auc={res['auc']:.4f} "
          f"ece={res['ece']:.4f} ({len(COMPACT_FEATURES)} features)")

    print("\nexporting browser model ...")
    export_tree_json(model, X)

    print("\nexporting static JSON ...")
    export_static(shots)
    print("\ndone")


if __name__ == "__main__":
    main()
