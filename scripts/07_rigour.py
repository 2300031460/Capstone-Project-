"""Stage 7: statistical rigour for the write-up.

Three things a referee will ask for that point estimates cannot answer:

1. **Are the differences real?** Clustered paired bootstrap over matches for
   every headline comparison, including against StatsBomb's own xG.
2. **Are they stable?** The full pipeline refit under several seeds.
3. **Do specialist models help?** Headers, free kicks and open-play footed
   shots are different problems; Anzer and Bauer model them separately. This
   tests whether splitting actually improves anything on this data.

Also records the benchmark landscape, including which published package could
not be installed and why -- a reproducibility fact worth stating plainly
rather than omitting.

Usage:  python scripts/07_rigour.py
Output: reports/bootstrap_*.csv, reports/seed_stability.csv,
        reports/specialist_models.csv, reports/rigour.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xglab import bootstrap as B
from xglab import config as C
from xglab import evaluate as E
from xglab import features as F
from xglab import models as M

N_BOOT = 1000


def main() -> None:
    t0 = time.time()
    fe = pd.read_parquet(C.PROCESSED / "shots_features.parquet")
    pool = fe[fe["group"] == "big4"]
    shots, _ = M.split_penalties(pool)
    y = shots["is_goal"].to_numpy()
    groups = shots["match_id"].to_numpy()
    out: dict = {}

    print(f"{len(shots):,} non-penalty shots from {shots['match_id'].nunique():,} matches")

    # ------------------------------------------------ 1. predictions
    print("\n[1] refitting models for out-of-fold predictions ...")
    specs = [
        ("baseline (distance+angle)", "baseline", F.BASELINE_FEATURES, []),
        ("event-data only (no freeze frame)", "xgb", F.NO_FREEZE_FEATURES, F.CATEGORICAL_FEATURES),
        ("logistic regression", "logreg", F.NUMERIC_FEATURES, F.CATEGORICAL_FEATURES),
        ("xgboost + isotonic", "xgb_cal", F.NUMERIC_FEATURES, F.CATEGORICAL_FEATURES),
    ]
    preds = {}
    for label, kind, num, cat in specs:
        model = M.make_model(kind, numeric=num, categorical=cat)
        preds[label] = M.fit_predict_grouped(model, shots, list(num) + list(cat))
        print(f"  {label}")
    preds["StatsBomb xG"] = shots["statsbomb_xg"].astype(float).to_numpy()

    # ------------------------------------------------ 2. bootstrap CIs
    print(f"\n[2] clustered bootstrap over matches ({N_BOOT} replicates)")
    for metric in ("brier", "log_loss", "auc"):
        rows = []
        for name, p in preds.items():
            ok = ~np.isnan(p)
            ci = B.bootstrap_ci(y[ok], p[ok], groups[ok], metric=metric,
                                n_boot=N_BOOT)
            rows.append({"model": name, "point": ci["point"],
                         "lo": ci["lo"], "hi": ci["hi"], "se": ci["se"]})
        df = pd.DataFrame(rows).sort_values("point",
                                            ascending=metric != "auc")
        df.to_csv(C.REPORTS / f"bootstrap_{metric}.csv", index=False)
        print(f"\n  {metric} with 95% CI:")
        print(df.to_string(index=False, float_format=lambda v: f"{v:.5f}"))

    # ------------------------------------------------ 3. paired tests
    print("\n[3] paired comparisons (same shots, same resamples)")
    pairs = [
        ("xgboost + isotonic", "StatsBomb xG",
         "does our model differ from the commercial reference?"),
        ("xgboost + isotonic", "event-data only (no freeze frame)",
         "are freeze-frame features worth anything?"),
        ("xgboost + isotonic", "baseline (distance+angle)",
         "does the full model beat distance and angle?"),
        ("logistic regression", "xgboost + isotonic",
         "does gradient boosting beat logistic regression here?"),
    ]
    rows = []
    for a, b, question in pairs:
        ok = ~np.isnan(preds[a]) & ~np.isnan(preds[b])
        r = B.paired_bootstrap(y[ok], preds[a][ok], preds[b][ok], groups[ok],
                               metric="brier", n_boot=N_BOOT,
                               label_a=a, label_b=b)
        r["question"] = question
        rows.append(r)
        verdict = ("SIGNIFICANT" if r["significant"] else "not significant")
        print(f"\n  {question}")
        print(f"    {a}\n      minus {b}")
        print(f"    Brier difference {r['diff']:+.5f} "
              f"[{r['lo']:+.5f}, {r['hi']:+.5f}]  p={r['p_value']:.3f}  -> {verdict}")
    pd.DataFrame(rows).to_csv(C.REPORTS / "bootstrap_paired.csv", index=False)
    out["paired"] = rows

    # ------------------------------------------------ 4. seed stability
    print("\n[4] seed stability (5 seeds, full refit)")

    def run_seed(seed: int) -> dict:
        model = M.make_model("xgb", random_state=seed)
        cols = M.all_feature_cols()
        p = M.fit_predict_grouped(model, shots, cols)
        r = E.evaluate(y, p)
        return {"brier": r["brier"], "log_loss": r["log_loss"],
                "ece": r["ece"], "auc": r["auc"], "cal_slope": r["cal_slope"]}

    stab = B.seed_stability(run_seed, n_seeds=5)
    stab.to_csv(C.REPORTS / "seed_stability.csv", index=False)
    print(stab.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    out["seed_stability"] = stab.to_dict("records")

    # ------------------------------------- 5. specialist vs unified
    print("\n[5] specialist models: headers, free kicks, open-play footed")
    shots = shots.copy()
    shots["shot_class"] = np.select(
        [shots["is_header"] == 1, shots["is_free_kick"] == 1],
        ["header", "free_kick"], default="open_play_foot",
    )
    print(shots.groupby("shot_class").agg(
        shots=("is_goal", "size"), conversion=("is_goal", "mean")
    ).round(4).to_string())

    cols = M.all_feature_cols()
    unified = preds["xgboost + isotonic"]
    specialist = np.full(len(shots), np.nan)
    for cls, g in shots.groupby("shot_class"):
        if len(g) < 800:
            print(f"  {cls}: only {len(g)} shots, too few for a separate model")
            specialist[shots["shot_class"].to_numpy() == cls] = unified[
                shots["shot_class"].to_numpy() == cls]
            continue
        p = M.fit_predict_grouped(M.make_model("xgb_cal"), g, cols)
        specialist[shots["shot_class"].to_numpy() == cls] = p
        print(f"  {cls}: trained on {len(g):,} shots")

    r = B.paired_bootstrap(y, specialist, unified, groups, metric="brier",
                           n_boot=N_BOOT, label_a="specialist ensemble",
                           label_b="unified model")
    res_uni = E.evaluate(y, unified, label="unified")
    res_spec = E.evaluate(y, specialist, label="specialist ensemble")
    print(f"\n  unified            brier={res_uni['brier']:.5f} auc={res_uni['auc']:.4f}")
    print(f"  specialist         brier={res_spec['brier']:.5f} auc={res_spec['auc']:.4f}")
    print(f"  difference {r['diff']:+.5f} [{r['lo']:+.5f}, {r['hi']:+.5f}] "
          f"p={r['p_value']:.3f} -> "
          f"{'SIGNIFICANT' if r['significant'] else 'not significant'}")
    if not r["significant"]:
        print("  Splitting by shot type does not help on this data. Reported as a")
        print("  negative result rather than silently dropped.")
    pd.DataFrame([{**res_uni}, {**res_spec}]).to_csv(
        C.REPORTS / "specialist_models.csv", index=False)
    out["specialist"] = r

    # ------------------------------------------------ 6. benchmarks
    out["benchmarks"] = {
        "statsbomb_xg": "production commercial model, shipped with the data",
        "event_data_only_ablation": (
            "the same architecture without freeze-frame features -- the "
            "information position of published event-data xG models"
        ),
        "soccer_xg_package": (
            "NOT USED: the KU Leuven soccer_xg package pins a scikit-learn "
            "release with no Python 3.10 wheels, and building it from source "
            "fails on Windows. Installing it would require downgrading "
            "scikit-learn and breaking the rest of the pipeline. The "
            "event-data-only ablation occupies the same information position "
            "and is reported in its place."
        ),
    }
    print("\n[6] benchmark landscape recorded in reports/rigour.json")

    with open(C.REPORTS / "rigour.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
