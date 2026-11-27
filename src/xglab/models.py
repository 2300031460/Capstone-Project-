"""Model construction and training.

Design decisions that differ from the typical student xG project, and why:

*   **Penalties are excluded from training.** They are a fixed, well-understood
    conversion problem with no meaningful geometry, and at roughly a 0.76 base
    rate they otherwise dominate the entire high-xG region and flatter every
    calibration statistic. They are scored separately from the empirical rate.

*   **Splits are grouped by match.** Two shots from the same match share
    conditions, teams and often the same passage of play. A random row split
    leaks that information across the train/test boundary and inflates every
    reported score.

*   **No resampling.** SMOTE and class weighting both distort predicted
    probabilities, and calibration is the primary metric here. The class
    imbalance is real and the model is meant to reproduce it.

*   **XGBoost keeps NaN.** Freeze frames are absent for a minority of shots.
    XGBoost routes missing values natively, which is strictly better than
    imputing a defender count that was never observed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from . import features as F

try:  # scikit-learn renamed this argument in 1.2
    OneHotEncoder(sparse_output=False)
    _OHE_KW = {"sparse_output": False}
except TypeError:  # pragma: no cover - older sklearn
    _OHE_KW = {"sparse": False}


def _numeric_branch(impute: bool):
    if not impute:
        return "passthrough"
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )


def build_preprocessor(numeric, categorical, impute: bool):
    return ColumnTransformer(
        [
            ("num", _numeric_branch(impute), list(numeric)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=25, **_OHE_KW),
                list(categorical),
            ),
        ],
        remainder="drop",
    )


def make_model(kind: str, numeric=None, categorical=None, **kwargs) -> Pipeline:
    """Return an unfitted pipeline.

    kind: 'baseline' | 'logreg' | 'xgb' | 'lgbm'
    """
    numeric = list(F.NUMERIC_FEATURES if numeric is None else numeric)
    categorical = list(F.CATEGORICAL_FEATURES if categorical is None else categorical)

    if kind == "baseline":
        # Distance and angle only -- the reference every xG model must beat.
        pre = build_preprocessor(F.BASELINE_FEATURES, [], impute=True)
        est = LogisticRegression(max_iter=2000, C=1.0)

    elif kind == "logreg":
        pre = build_preprocessor(numeric, categorical, impute=True)
        est = LogisticRegression(max_iter=4000, C=0.5)

    elif kind == "xgb":
        from xgboost import XGBClassifier

        pre = build_preprocessor(numeric, categorical, impute=False)
        params = dict(
            n_estimators=600,
            learning_rate=0.03,
            max_depth=5,
            min_child_weight=20,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=C.RANDOM_STATE,
            n_jobs=-1,
        )
        params.update(kwargs)
        est = XGBClassifier(**params)

    elif kind == "lgbm":
        from lightgbm import LGBMClassifier

        pre = build_preprocessor(numeric, categorical, impute=False)
        params = dict(
            n_estimators=700,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            random_state=C.RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
        params.update(kwargs)
        est = LGBMClassifier(**params)

    elif kind == "xgb_cal":
        # Gradient boosting is a strong ranker but is not calibrated by
        # construction: measured slope on this data is ~0.93, meaning the
        # probabilities are slightly too extreme. Isotonic regression fitted on
        # held-out folds *inside* the training set corrects that without
        # touching the evaluation fold.
        from sklearn.calibration import CalibratedClassifierCV

        base = make_model("xgb", numeric=numeric, categorical=categorical, **kwargs)
        return Pipeline(
            [("cal", CalibratedClassifierCV(base, method="isotonic", cv=3))]
        )

    else:
        raise ValueError(f"unknown model kind: {kind!r}")

    return Pipeline([("pre", pre), ("clf", est)])


def split_penalties(df: pd.DataFrame):
    """Separate penalties from open-play/set-piece shots.

    Returns (non_penalties, penalties).
    """
    pens = df["shot_type"] == "Penalty"
    return df.loc[~pens].copy(), df.loc[pens].copy()


def empirical_penalty_xg(pens: pd.DataFrame) -> float:
    """Conversion rate for penalties, measured rather than assumed."""
    if len(pens) == 0:
        return C.PENALTY_XG
    return float(pens["is_goal"].mean())


def fit_predict_grouped(model, df: pd.DataFrame, feature_cols, n_splits: int = 5):
    """Out-of-fold predictions with matches kept whole.

    Every shot receives a prediction from a model that never saw any shot from
    that match, which is what makes the reported metrics honest.
    """
    from sklearn.base import clone
    from sklearn.model_selection import GroupKFold

    X = df[feature_cols]
    y = df["is_goal"].to_numpy()
    groups = df["match_id"].to_numpy()

    oof = np.zeros(len(df), dtype=float)
    gkf = GroupKFold(n_splits=n_splits)
    for train_idx, test_idx in gkf.split(X, y, groups):
        m = clone(model)
        m.fit(X.iloc[train_idx], y[train_idx])
        oof[test_idx] = m.predict_proba(X.iloc[test_idx])[:, 1]
    return oof


def all_feature_cols(numeric=None, categorical=None):
    numeric = list(F.NUMERIC_FEATURES if numeric is None else numeric)
    categorical = list(F.CATEGORICAL_FEATURES if categorical is None else categorical)
    return numeric + categorical
