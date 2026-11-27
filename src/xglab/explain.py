"""Model explanation with SHAP.

A number without a reason is not insight. SHAP decomposes an individual
prediction into per-feature contributions that sum exactly to the model
output, so a 0.72 xG can be read as an itemised account:

    base rate            0.09
    close to goal       +0.35
    open shooting angle +0.15
    only one defender   +0.14
    weaker foot         -0.02
    -------------------------
    total                0.72

The same values aggregated over the whole dataset give global importance,
and grouped by team or player they give the "glocal" explanations of
Cavus and Biecek (2022).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _feature_names(pipeline) -> list[str]:
    """Recover output column names from the fitted ColumnTransformer."""
    pre = pipeline.named_steps["pre"]
    try:
        return list(pre.get_feature_names_out())
    except Exception:  # noqa: BLE001 - older sklearn / custom transformers
        return [f"f{i}" for i in range(pre.transform(pre._df_sample).shape[1])]


def shap_values(pipeline, X: pd.DataFrame, max_rows: int = 5000, seed: int = 42):
    """SHAP values for the tree model inside a fitted pipeline.

    Returns (values, transformed_frame, feature_names).
    """
    import shap

    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=seed)

    pre = pipeline.named_steps["pre"]
    clf = pipeline.named_steps["clf"]
    Xt = pre.transform(X)
    names = _feature_names(pipeline)
    Xt = pd.DataFrame(np.asarray(Xt), columns=names, index=X.index)

    explainer = shap.TreeExplainer(clf)
    vals = explainer.shap_values(Xt)
    if isinstance(vals, list):  # some versions return one array per class
        vals = vals[1]
    return np.asarray(vals), Xt, names


def global_importance(vals, names) -> pd.DataFrame:
    """Mean absolute SHAP contribution per feature, in log-odds."""
    imp = np.abs(vals).mean(axis=0)
    return (
        pd.DataFrame({"feature": names, "mean_abs_shap": imp})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def explain_shot(pipeline, row: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """Itemised explanation for a single shot, largest contributions first."""
    vals, Xt, names = shap_values(pipeline, row, max_rows=1)
    contrib = pd.DataFrame(
        {
            "feature": names,
            "value": Xt.iloc[0].to_numpy(),
            "shap_log_odds": vals[0],
        }
    )
    contrib["abs"] = contrib["shap_log_odds"].abs()
    return (
        contrib.sort_values("abs", ascending=False)
        .drop(columns="abs")
        .head(top_n)
        .reset_index(drop=True)
    )


def grouped_importance(vals, names, groups: pd.Series) -> pd.DataFrame:
    """Mean SHAP contribution per feature, split by team or competition.

    Differences here describe *how* teams generate chance quality: one side
    may live on proximity to goal, another on shooting into space.
    """
    df = pd.DataFrame(vals, columns=names)
    df["_group"] = groups.to_numpy()
    return df.groupby("_group").mean().T
