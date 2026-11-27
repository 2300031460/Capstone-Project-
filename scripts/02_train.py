"""Stage 2: build features, train the xG models, and evaluate them properly.

All reported metrics are out-of-fold under a match-grouped split, so no shot
is ever scored by a model that saw another shot from the same match.

Usage:  python scripts/02_train.py
Output: data/processed/shots_scored.parquet, models/xg_model.joblib,
        reports/model_comparison.csv, reports/metrics.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

# Player names contain non-ASCII characters; Windows consoles default to cp1252.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xglab import config as C
from xglab import evaluate as E
from xglab import features as F
from xglab import models as M


def load_all() -> pd.DataFrame:
    frames = []
    for group in ("big4", "intl", "womens"):
        p = C.RAW / f"shots_{group}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
    if not frames:
        raise SystemExit("no raw data -- run scripts/01_ingest.py first")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    t0 = time.time()
    raw = load_all()
    print(f"loaded {len(raw):,} shots from {raw['match_id'].nunique():,} matches")

    print("building features ...")
    fe = F.build_features(raw)
    fe.to_parquet(C.PROCESSED / "shots_features.parquet", index=False)

    # Training population: the four men's leagues from 2015/16, penalties removed.
    train_pool = fe[fe["group"] == "big4"].copy()
    open_shots, pens = M.split_penalties(train_pool)
    pen_xg = M.empirical_penalty_xg(pens)
    print(f"\ntraining pool: {len(open_shots):,} non-penalty shots "
          f"({open_shots['is_goal'].mean():.4f} conversion)")
    print(f"penalties held out: {len(pens)} at empirical xG {pen_xg:.4f}")

    y = open_shots["is_goal"].to_numpy()

    specs = [
        ("baseline (distance+angle)", "baseline", F.BASELINE_FEATURES, []),
        ("logistic regression", "logreg", F.NUMERIC_FEATURES, F.CATEGORICAL_FEATURES),
        ("xgboost (no freeze frame)", "xgb", F.NO_FREEZE_FEATURES, F.CATEGORICAL_FEATURES),
        ("xgboost (full)", "xgb", F.NUMERIC_FEATURES, F.CATEGORICAL_FEATURES),
        ("lightgbm (full)", "lgbm", F.NUMERIC_FEATURES, F.CATEGORICAL_FEATURES),
        ("xgboost + isotonic", "xgb_cal", F.NUMERIC_FEATURES, F.CATEGORICAL_FEATURES),
    ]

    results = []
    preds = {}
    for label, kind, num, cat in specs:
        t = time.time()
        model = M.make_model(kind, numeric=num, categorical=cat)
        cols = list(num) + list(cat)
        oof = M.fit_predict_grouped(model, open_shots, cols, n_splits=5)
        preds[label] = oof
        res = E.evaluate(y, oof, label=label)
        res["fit_seconds"] = round(time.time() - t, 1)
        results.append(res)
        print(f"  {label:30s} brier={res['brier']:.5f} "
              f"logloss={res['log_loss']:.5f} ece={res['ece']:.4f} auc={res['auc']:.4f} "
              f"({res['fit_seconds']}s)")

    # Independent reference point: StatsBomb's own shipped xG values.
    sb = open_shots["statsbomb_xg"].astype(float)
    ok = sb.notna()
    if ok.any():
        res = E.evaluate(y[ok.to_numpy()], sb[ok].to_numpy(), label="StatsBomb xG (reference)")
        results.append(res)
        print(f"  {'StatsBomb xG (reference)':30s} brier={res['brier']:.5f} "
              f"logloss={res['log_loss']:.5f} ece={res['ece']:.4f} auc={res['auc']:.4f}")

    table = E.compare(results)
    print("\n=== model comparison (out-of-fold, grouped by match) ===")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    table.to_csv(C.REPORTS / "model_comparison.csv", index=False)

    # Document why the conventional classification metrics do not apply.
    best_label = table.iloc[0]["model"]
    best = preds.get(best_label, preds["xgboost + isotonic"])
    demo = E.threshold_metrics_demonstration(y, best)
    print("\n=== why precision/recall/F1 are the wrong metrics ===")
    print(f"  at threshold 0.5 the model predicts 'goal' for {demo['n_predicted_positive']} "
          f"of {len(y):,} shots")
    print(f"  accuracy={demo['accuracy']:.4f}  precision={demo['precision']:.4f}  "
          f"recall={demo['recall']:.4f}  f1={demo['f1']:.4f}")
    print("  the model is not broken; a 0.5 threshold simply does not apply to a "
          "9% base-rate forecast")

    # Fit the production model on the full training pool and score everything.
    print("\nfitting production model on all non-penalty big4 shots ...")
    prod = M.make_model("xgb_cal")
    cols = M.all_feature_cols()
    prod.fit(open_shots[cols], y)
    joblib.dump({"model": prod, "features": cols, "penalty_xg": pen_xg},
                C.MODELS / "xg_model.joblib")

    scored = fe.copy()
    scored["xg"] = prod.predict_proba(scored[cols])[:, 1]
    scored.loc[scored["is_penalty"] == 1, "xg"] = pen_xg
    # Within the training pool, use the honest out-of-fold values instead.
    oof_full = pd.Series(preds["xgboost + isotonic"], index=open_shots.index)
    scored.loc[oof_full.index, "xg"] = oof_full
    scored.loc[scored["is_penalty"] == 1, "xg"] = pen_xg
    scored.to_parquet(C.PROCESSED / "shots_scored.parquet", index=False)
    print(f"wrote {len(scored):,} scored shots -> data/processed/shots_scored.parquet")

    with open(C.REPORTS / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "n_shots_total": int(len(fe)),
                "n_matches": int(fe["match_id"].nunique()),
                "training_pool": int(len(open_shots)),
                "penalty_xg": pen_xg,
                "models": results,
                "threshold_demo": demo,
            },
            fh,
            indent=2,
        )
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
