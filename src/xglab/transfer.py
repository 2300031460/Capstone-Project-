"""Cross-domain generalisation: does an xG model travel?

Most xG papers train and test inside one competition and report a single AUC.
That says nothing about whether the model is learning football or learning a
league. This module runs the experiment properly.

Three transfer axes are tested, in increasing order of domain shift:

1. **League to league.** All four men's leagues are from the same 2015/16
   season, so era, data provider and annotation standard are held fixed and
   the only thing that varies is the league. This is the cleanest possible
   cross-league comparison and is rarely available.
2. **Club to international.** Tournament football, different squads.
3. **Men's to women's football.** The largest shift, and the one where a
   naively transferred model is most likely to be miscalibrated.

For each pair the source model is compared against a model trained *inside*
the target domain, which bounds how much of the error is domain shift rather
than plain difficulty. Calibration slope is reported alongside Brier because a
model can transfer its ranking ability while losing its probability scale --
and only the second failure mode matters for aggregating xG into match totals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import evaluate as E
from . import features as F
from . import models as M


def _fit_eval(train: pd.DataFrame, test: pd.DataFrame, cols, kind: str, label: str,
              numeric=None, categorical=None) -> dict:
    # The model must be built over the SAME feature subset it is handed, or the
    # preprocessor asks for columns that were never passed in.
    model = M.make_model(kind, numeric=numeric, categorical=categorical)
    model.fit(train[cols], train["is_goal"].to_numpy())
    p = model.predict_proba(test[cols])[:, 1]
    res = E.evaluate(test["is_goal"].to_numpy(), p, label=label)
    res["n_train"] = int(len(train))
    return res


def leave_one_league_out(shots: pd.DataFrame, kind: str = "xgb_cal") -> pd.DataFrame:
    """Train on every league but one, test on the league held out."""
    cols = M.all_feature_cols()
    rows = []
    leagues = sorted(shots["competition"].unique())

    for held in leagues:
        train = shots[shots["competition"] != held]
        test = shots[shots["competition"] == held]
        if len(test) < 500:
            continue

        out = _fit_eval(train, test, cols, kind, f"trained elsewhere -> {held}")
        out["target"] = held
        out["setting"] = "cross-league"

        # Reference: a model trained on the target league itself, scored
        # out-of-fold so the comparison is fair.
        within = M.fit_predict_grouped(M.make_model(kind), test, cols, n_splits=5)
        ref = E.evaluate(test["is_goal"].to_numpy(), within, label=f"within {held}")
        out["within_brier"] = ref["brier"]
        out["within_ece"] = ref["ece"]
        out["within_auc"] = ref["auc"]
        out["brier_penalty"] = out["brier"] - ref["brier"]
        out["brier_penalty_pct"] = 100 * (out["brier"] - ref["brier"]) / ref["brier"]
        rows.append(out)

    return pd.DataFrame(rows)


def domain_transfer(shots: pd.DataFrame, kind: str = "xgb_cal") -> pd.DataFrame:
    """Train on one group of competitions, test on another."""
    cols = M.all_feature_cols()
    pairs = [
        ("big4", "intl", "men's club -> international"),
        ("big4", "womens", "men's club -> women's"),
        ("womens", "big4", "women's -> men's club"),
        ("womens", "intl", "women's -> men's international"),
    ]
    rows = []
    for src, tgt, label in pairs:
        train = shots[shots["group"] == src]
        test = shots[shots["group"] == tgt]
        if len(train) < 1000 or len(test) < 500:
            continue

        out = _fit_eval(train, test, cols, kind, label)
        out["source"] = src
        out["target"] = tgt
        out["setting"] = "domain-transfer"

        within = M.fit_predict_grouped(M.make_model(kind), test, cols, n_splits=5)
        ref = E.evaluate(test["is_goal"].to_numpy(), within, label=f"within {tgt}")
        out["within_brier"] = ref["brier"]
        out["within_ece"] = ref["ece"]
        out["within_auc"] = ref["auc"]
        out["brier_penalty"] = out["brier"] - ref["brier"]
        out["brier_penalty_pct"] = 100 * (out["brier"] - ref["brier"]) / ref["brier"]
        rows.append(out)

    return pd.DataFrame(rows)


def recalibration_gain(shots: pd.DataFrame, source: str, target: str,
                       kind: str = "xgb_cal") -> dict:
    """Can a transferred model be rescued by recalibration alone?

    If the ranking transfers but the probability scale does not, fitting a
    single-parameter logistic recalibration on a small slice of the target
    domain should recover most of the loss -- a far cheaper fix than
    retraining, and a practical recommendation for anyone deploying an xG
    model into a new league.
    """
    from sklearn.linear_model import LogisticRegression

    cols = M.all_feature_cols()
    train = shots[shots["group"] == source]
    test = shots[shots["group"] == target].copy()
    if len(train) < 1000 or len(test) < 1000:
        return {}

    model = M.make_model(kind)
    model.fit(train[cols], train["is_goal"].to_numpy())
    p = model.predict_proba(test[cols])[:, 1]
    y = test["is_goal"].to_numpy()

    before = E.evaluate(y, p, label=f"{source}->{target} raw")

    # Split the target domain by match so recalibration never sees the shots
    # it is later scored on.
    matches = test["match_id"].unique()
    rng = np.random.default_rng(0)
    rng.shuffle(matches)
    cal_ids = set(matches[: max(1, len(matches) // 5)])  # 20% for recalibration
    cal = test["match_id"].isin(cal_ids).to_numpy()

    eps = 1e-15
    logit = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps))).reshape(-1, 1)
    lr = LogisticRegression(max_iter=1000, C=1e6)
    lr.fit(logit[cal], y[cal])
    p_rec = lr.predict_proba(logit[~cal])[:, 1]

    after = E.evaluate(y[~cal], p_rec, label=f"{source}->{target} recalibrated")
    raw_holdout = E.evaluate(y[~cal], p[~cal], label=f"{source}->{target} raw (holdout)")

    return {
        "source": source,
        "target": target,
        "n_recalibration_matches": int(len(cal_ids)),
        "brier_raw": raw_holdout["brier"],
        "brier_recalibrated": after["brier"],
        "brier_recovered_pct": 100 * (raw_holdout["brier"] - after["brier"]) / raw_holdout["brier"],
        "slope_raw": raw_holdout["cal_slope"],
        "slope_recalibrated": after["cal_slope"],
        "ece_raw": raw_holdout["ece"],
        "ece_recalibrated": after["ece"],
        "full_sample_before": before,
    }


def _sample_shots(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Sample n shots by whole match, so clustering is preserved."""
    rng = np.random.default_rng(seed)
    matches = df["match_id"].unique()
    rng.shuffle(matches)
    picked, total = [], 0
    for m in matches:
        picked.append(m)
        total += int((df["match_id"] == m).sum())
        if total >= n:
            break
    return df[df["match_id"].isin(picked)]


def matched_size_transfer(shots: pd.DataFrame, kind: str = "xgb_cal",
                          n_train: int = 9000, seeds=(0, 1, 2)) -> pd.DataFrame:
    """Cross-league transfer with the training-set size held constant.

    The naive leave-one-league-out comparison is confounded: the model trained
    "elsewhere" sees three leagues and roughly three times as many shots as the
    within-league model. Any advantage could be data volume rather than
    anything about domains.

    Here both sides train on the same number of shots. What differs is only
    where those shots come from, which is the actual research question.
    """
    cols = M.all_feature_cols()
    rows = []
    leagues = sorted(shots["competition"].unique())

    for held in leagues:
        target = shots[shots["competition"] == held]
        others = shots[shots["competition"] != held]
        # A third of the target league is reserved for testing, so the
        # within-league training pool is only two thirds of it.
        if len(target) * 2 // 3 < n_train:
            print(f"  skipping {held}: only {len(target)} shots, "
                  f"cannot train on {n_train} within-league")
            continue

        for seed in seeds:
            # Held-out test matches, never used for training on either side.
            rng = np.random.default_rng(1000 + seed)
            tm = target["match_id"].unique()
            rng.shuffle(tm)
            test_ids = set(tm[: len(tm) // 3])
            test = target[target["match_id"].isin(test_ids)]
            pool_within = target[~target["match_id"].isin(test_ids)]

            train_within = _sample_shots(pool_within, n_train, seed)
            train_other = _sample_shots(others, n_train, seed)

            a = _fit_eval(train_other, test, cols, kind, f"other leagues -> {held}")
            b = _fit_eval(train_within, test, cols, kind, f"within {held}")
            rows.append({
                "target": held, "seed": seed, "n_train_matched": n_train,
                "n_test": len(test),
                "brier_other": a["brier"], "brier_within": b["brier"],
                "brier_diff": a["brier"] - b["brier"],
                "auc_other": a["auc"], "auc_within": b["auc"],
                "ece_other": a["ece"], "ece_within": b["ece"],
                "slope_other": a["cal_slope"], "slope_within": b["cal_slope"],
            })
    return pd.DataFrame(rows)


def learning_curve(shots: pd.DataFrame, sizes=(2000, 5000, 10000, 20000, 30000),
                   kind: str = "xgb_cal", seeds=(0, 1, 2)) -> pd.DataFrame:
    """How much does another season of data buy, compared with better features?

    Run alongside the freeze-frame ablation, this answers the practical
    question directly: is it cheaper to buy more matches or richer data?
    """
    cols_full = M.all_feature_cols()
    cols_event = list(F.NO_FREEZE_FEATURES) + list(F.CATEGORICAL_FEATURES)
    rows = []

    rng = np.random.default_rng(7)
    matches = shots["match_id"].unique()
    rng.shuffle(matches)
    test_ids = set(matches[: len(matches) // 4])
    test = shots[shots["match_id"].isin(test_ids)]
    pool = shots[~shots["match_id"].isin(test_ids)]

    for n in sizes:
        if n > len(pool):
            continue
        for seed in seeds:
            train = _sample_shots(pool, n, seed)
            for tag, cols, num in [
                ("full (with freeze frame)", cols_full, F.NUMERIC_FEATURES),
                ("event data only", cols_event, F.NO_FREEZE_FEATURES),
            ]:
                r = _fit_eval(train, test, cols, kind, tag,
                              numeric=num, categorical=F.CATEGORICAL_FEATURES)
                rows.append({
                    "n_train": n, "seed": seed, "features": tag,
                    "brier": r["brier"], "auc": r["auc"], "ece": r["ece"],
                    "n_test": len(test),
                })
    return pd.DataFrame(rows)


def era_matched_gender(shots: pd.DataFrame, kind: str = "xgb_cal") -> pd.DataFrame:
    """Gender transfer without the era confound.

    The men's club corpus is 2015/16 while the women's corpus is 2018-2025, so
    a direct men's-club to women's comparison confounds gender with a three-
    to nine-year gap in tactics and data collection.

    Restricting both sides to international tournaments over an overlapping
    period holds era *and* competition type fixed, leaving gender as the only
    varying factor. Samples are smaller, but the comparison is interpretable.
    """
    womens_intl = shots["competition"].str.contains(
        "Women's World Cup|Women's Euro", regex=True, na=False)
    mens_intl = shots["group"] == "intl"

    w = shots[womens_intl]
    m = shots[mens_intl]
    if len(w) < 1000 or len(m) < 1000:
        return pd.DataFrame()

    cols = M.all_feature_cols()
    rows = []
    for src, tgt, src_df, tgt_df, label in [
        ("men's international", "women's international", m, w,
         "men's intl -> women's intl"),
        ("women's international", "men's international", w, m,
         "women's intl -> men's intl"),
    ]:
        r = _fit_eval(src_df, tgt_df, cols, kind, label)
        within = M.fit_predict_grouped(M.make_model(kind), tgt_df, cols, n_splits=5)
        ref = E.evaluate(tgt_df["is_goal"].to_numpy(), within, label=f"within {tgt}")
        rows.append({
            "comparison": label,
            "source": src, "target": tgt,
            "n_source": len(src_df), "n_target": len(tgt_df),
            "source_years": f"{src_df['match_date'].min()[:4]}-{src_df['match_date'].max()[:4]}",
            "target_years": f"{tgt_df['match_date'].min()[:4]}-{tgt_df['match_date'].max()[:4]}",
            "brier": r["brier"], "within_brier": ref["brier"],
            "brier_penalty_pct": 100 * (r["brier"] - ref["brier"]) / ref["brier"],
            "ece": r["ece"], "cal_slope": r["cal_slope"],
            "auc": r["auc"], "within_auc": ref["auc"],
        })
    return pd.DataFrame(rows)
