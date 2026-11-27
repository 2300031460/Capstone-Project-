"""Evaluation metrics for probability forecasts.

An xG model estimates a probability, so it is scored as a probability
forecast. Precision, recall and F-score all require thresholding at 0.5, and
since only a few percent of shots ever exceed 0.5, a thresholded model
predicts "no goal" for effectively every shot: about 90% accuracy and an
F1 near zero. Those numbers describe the threshold, not the model.

The metrics used here instead:

*   **Brier score** -- mean squared error of the probabilities. Lower is better.
*   **Log loss** -- penalises confident mistakes far more sharply.
*   **ECE / MCE** -- expected and maximum calibration error across bins: of the
    shots this model called 0.30, did roughly 30% actually go in?
*   **Calibration slope and intercept** -- a logistic regression of outcomes on
    the predicted log-odds. Slope 1.0 and intercept 0.0 is perfect; slope below
    1 means the model is over-confident at the extremes.
*   **Brier skill score** -- improvement over always predicting the base rate.
    This is the number that says whether the model is worth anything at all.
*   **AUC** -- kept as a secondary ranking check only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

EPS = 1e-15


def expected_calibration_error(y_true, y_prob, n_bins: int = 10, strategy: str = "quantile"):
    """Return (ECE, MCE, per-bin table).

    Quantile binning is the default because uniform bins leave the high-xG
    bins nearly empty, which makes uniform-bin ECE unstable for football data.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)

    if strategy == "quantile":
        edges = np.unique(np.quantile(y_prob, np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 3:
            edges = np.linspace(0, 1, n_bins + 1)
    else:
        edges = np.linspace(0, 1, n_bins + 1)

    idx = np.clip(np.digitize(y_prob, edges[1:-1], right=True), 0, len(edges) - 2)
    rows = []
    ece = 0.0
    mce = 0.0
    n = len(y_true)

    for b in range(len(edges) - 1):
        m = idx == b
        if not m.any():
            continue
        conf = float(y_prob[m].mean())
        acc = float(y_true[m].mean())
        w = int(m.sum())
        gap = abs(acc - conf)
        ece += (w / n) * gap
        mce = max(mce, gap)
        rows.append(
            {
                "bin": b,
                "lo": float(edges[b]),
                "hi": float(edges[b + 1]),
                "n_shots": w,
                "mean_predicted": conf,
                "observed_rate": acc,
                "gap": acc - conf,
            }
        )

    return float(ece), float(mce), pd.DataFrame(rows)


def calibration_slope_intercept(y_true, y_prob):
    """Fit outcomes against predicted log-odds.

    Slope 1 / intercept 0 is a perfectly calibrated forecast. Slope < 1 means
    the predictions are too extreme; intercept != 0 means a systematic bias.
    """
    from sklearn.linear_model import LogisticRegression

    p = np.clip(np.asarray(y_prob, dtype=float), EPS, 1 - EPS)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    y = np.asarray(y_true)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    lr = LogisticRegression(max_iter=1000, C=1e6)
    lr.fit(logit, y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def evaluate(y_true, y_prob, label: str = "model", n_bins: int = 10) -> dict:
    """Full metric bundle for one set of predictions."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), EPS, 1 - EPS)

    base = float(y_true.mean())
    brier = float(brier_score_loss(y_true, y_prob))
    brier_base = float(np.mean((y_true - base) ** 2))
    ece, mce, _ = expected_calibration_error(y_true, y_prob, n_bins=n_bins)
    slope, intercept = calibration_slope_intercept(y_true, y_prob)

    return {
        "model": label,
        "n_shots": int(len(y_true)),
        "base_rate": base,
        "brier": brier,
        "brier_skill": float(1 - brier / brier_base) if brier_base > 0 else float("nan"),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "ece": ece,
        "mce": mce,
        "cal_slope": slope,
        "cal_intercept": intercept,
        "auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "mean_predicted": float(y_prob.mean()),
        "total_predicted_goals": float(y_prob.sum()),
        "actual_goals": int(y_true.sum()),
    }


def compare(results: list[dict]) -> pd.DataFrame:
    """Tidy comparison table, best Brier first."""
    df = pd.DataFrame(results)
    cols = [
        "model", "n_shots", "brier", "brier_skill", "log_loss", "ece",
        "cal_slope", "cal_intercept", "auc", "total_predicted_goals", "actual_goals",
    ]
    cols = [c for c in cols if c in df.columns]
    return df[cols].sort_values("brier").reset_index(drop=True)


def threshold_metrics_demonstration(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Deliberately compute the WRONG metrics, to document why they are wrong.

    Reported in the write-up to show concretely that precision/recall/F1 at a
    0.5 threshold collapse on this task -- the model is not broken, the metric
    simply does not apply to a low-base-rate probability forecast.
    """
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    y_true = np.asarray(y_true, dtype=int)
    pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    return {
        "threshold": threshold,
        "n_predicted_positive": int(pred.sum()),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }
