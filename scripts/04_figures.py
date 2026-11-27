"""Stage 4: figures and SHAP explanations.

Usage:  python scripts/04_figures.py
Output: reports/figures/*.png, reports/shap_importance.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xglab import config as C
from xglab import evaluate as E
from xglab import explain as EX
from xglab import models as M

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 130,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
GREEN = "#0f7a4d"
ORANGE = "#c9821e"


def fig_calibration(shots: pd.DataFrame) -> None:
    """Reliability diagram: the headline chart for a probability model."""
    d = shots[(shots["group"] == "big4") & (shots["is_penalty"] == 0)]
    y, p = d["is_goal"].to_numpy(), d["xg"].to_numpy()
    sb = d["statsbomb_xg"].astype(float)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    hi = 0.0
    for probs, name, col in [(p, "xg-lab", GREEN), (sb.to_numpy(), "StatsBomb xG", ORANGE)]:
        ok = ~pd.isna(probs)
        # Uniform bins reach the sparse high-xG region that quantile bins
        # collapse; bins with too few shots to be meaningful are dropped.
        _, _, tbl = E.expected_calibration_error(
            y[ok], probs[ok], n_bins=20, strategy="uniform"
        )
        tbl = tbl[tbl["n_shots"] >= 40]
        ax.plot(tbl["mean_predicted"], tbl["observed_rate"], "o-", color=col,
                lw=1.6, ms=4, label=name)
        hi = max(hi, float(tbl["mean_predicted"].max()))
    lim = min(1.0, hi + 0.06)
    ax.plot([0, lim], [0, lim], "k--", lw=1, zorder=0, label="perfect calibration")
    ax.set_xlabel("predicted xG")
    ax.set_ylabel("observed goal rate")
    ax.set_title("Calibration (uniform bins, n>=40)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)

    ax = axes[1]
    ax.hist(p, bins=60, color=GREEN, alpha=0.85)
    ax.set_yscale("log")
    ax.set_xlabel("predicted xG")
    ax.set_ylabel("shots (log scale)")
    ax.set_title(f"xG distribution -- {(p > 0.5).mean() * 100:.1f}% of shots exceed 0.5")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "calibration.png", bbox_inches="tight")
    plt.close(fig)
    print("  calibration.png")


def fig_pitch_xg(shots: pd.DataFrame) -> None:
    """Where chance quality actually comes from."""
    from mplsoccer import Pitch

    d = shots[(shots["group"] == "big4") & (shots["is_penalty"] == 0)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    pitch = Pitch(pitch_type="statsbomb", half=True, line_color="#666", pitch_color="white")
    for ax, (col, title, cmap) in zip(
        axes,
        [("xg", "Mean predicted xG by location", "viridis"),
         ("is_goal", "Observed goal rate by location", "viridis")],
    ):
        pitch.draw(ax=ax)
        bs = pitch.bin_statistic(d["x"], d["y"], values=d[col], statistic="mean", bins=(24, 18))
        # Suppress cells with too few shots to mean anything.
        counts = pitch.bin_statistic(d["x"], d["y"], statistic="count", bins=(24, 18))
        bs["statistic"] = np.where(counts["statistic"] < 15, np.nan, bs["statistic"])
        pitch.heatmap(bs, ax=ax, cmap=cmap, edgecolors="white", linewidth=0.15)
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "pitch_xg.png", bbox_inches="tight")
    plt.close(fig)
    print("  pitch_xg.png")


def fig_freeze_frame_effect(shots: pd.DataFrame) -> None:
    """The single clearest argument for using player-position data."""
    d = shots[(shots["group"] == "big4") & (shots["is_penalty"] == 0)].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    ax = axes[0]
    g = d[d["opponents_in_cone"].notna()].copy()
    g["cone"] = g["opponents_in_cone"].clip(upper=5)
    agg = g.groupby("cone").agg(rate=("is_goal", "mean"), n=("is_goal", "size"))
    ax.bar(agg.index, agg["rate"], color=GREEN, alpha=0.85)
    for i, (r, n) in enumerate(zip(agg["rate"], agg["n"])):
        ax.text(agg.index[i], r + 0.008, f"n={n:,}", ha="center", fontsize=6.5, color="#555")
    ax.set_xlabel("opponents between ball and goal")
    ax.set_ylabel("goal rate")
    ax.set_title("Defensive traffic vs conversion")

    ax = axes[1]
    band = pd.cut(d["distance"], [0, 6, 12, 18, 25, 40, 200])
    agg = d.groupby(band, observed=True).agg(rate=("is_goal", "mean"), xg=("xg", "mean"))
    x = np.arange(len(agg))
    ax.bar(x - 0.2, agg["rate"], 0.4, label="observed", color=GREEN, alpha=0.85)
    ax.bar(x + 0.2, agg["xg"], 0.4, label="predicted", color=ORANGE, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in agg.index], rotation=30, fontsize=7)
    ax.set_xlabel("distance to goal")
    ax.set_ylabel("goal rate")
    ax.set_title("Predicted vs observed by distance")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "freeze_frame_effect.png", bbox_inches="tight")
    plt.close(fig)
    print("  freeze_frame_effect.png")


def fig_shap(shots: pd.DataFrame) -> None:
    """Global feature importance in log-odds."""
    bundle = joblib.load(C.MODELS / "xg_model.joblib")
    cols = bundle["features"]
    d = shots[(shots["group"] == "big4") & (shots["is_penalty"] == 0)]

    # SHAP needs the raw tree model, so refit the uncalibrated pipeline.
    raw = M.make_model("xgb")
    raw.fit(d[cols], d["is_goal"].to_numpy())

    vals, Xt, names = EX.shap_values(raw, d[cols], max_rows=6000)
    imp = EX.global_importance(vals, names)
    imp.to_csv(C.REPORTS / "shap_importance.csv", index=False)

    top = imp.head(16).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    labels = [n.split("__")[-1] for n in top["feature"]]
    ax.barh(labels, top["mean_abs_shap"], color=GREEN, alpha=0.85)
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.set_title("What the model actually uses")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "shap_importance.png", bbox_inches="tight")
    plt.close(fig)
    print("  shap_importance.png")
    print("\n  top 10 features by SHAP:")
    for _, r in imp.head(10).iterrows():
        print(f"    {r['feature'].split('__')[-1]:28s} {r['mean_abs_shap']:.4f}")


def fig_deserved_table(shots: pd.DataFrame) -> None:
    """Actual points against deserved points."""
    t = pd.read_csv(C.REPORTS / "league_tables.csv")
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.scatter(t["xpts"], t["pts"], s=26, color=GREEN, alpha=0.75)
    lim = [min(t["xpts"].min(), t["pts"].min()) - 4, max(t["xpts"].max(), t["pts"].max()) + 4]
    ax.plot(lim, lim, "k--", lw=1, label="deserved = actual")

    extreme = t.reindex(t["pts_over_xpts"].abs().sort_values(ascending=False).index).head(7)
    for _, r in extreme.iterrows():
        ax.annotate(r["team"][:16], (r["xpts"], r["pts"]), fontsize=6.5,
                    xytext=(4, 3), textcoords="offset points", color="#333")
    ax.set_xlabel("deserved points (from xG)")
    ax.set_ylabel("actual points")
    ax.set_title("Where the table lied, 2015/16")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "deserved_table.png", bbox_inches="tight")
    plt.close(fig)
    print("  deserved_table.png")


def fig_transfer() -> None:
    """Cross-league and cross-domain transfer penalties."""
    try:
        lolo = pd.read_csv(C.REPORTS / "transfer_cross_league.csv")
        dom = pd.read_csv(C.REPORTS / "transfer_domain.csv")
    except FileNotFoundError:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    x = np.arange(len(lolo))
    ax.bar(x - 0.2, lolo["brier"], 0.4, label="trained on other leagues", color=GREEN, alpha=0.85)
    ax.bar(x + 0.2, lolo["within_brier"], 0.4, label="trained within league", color=ORANGE, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace(" 2015/16", "") for t in lolo["target"]], rotation=20, fontsize=7.5)
    ax.set_ylabel("Brier score (lower is better)")
    ax.set_title("Cross-league transfer")
    ax.legend(frameon=False, fontsize=7.5)

    ax = axes[1]
    y = np.arange(len(dom))
    ax.barh(y, dom["cal_slope"], color=GREEN, alpha=0.85)
    ax.axvline(1.0, color="k", ls="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([m.replace(" -> ", "\n-> ") for m in dom["model"]], fontsize=7)
    ax.set_xlabel("calibration slope (1.0 = perfectly transferred)")
    ax.set_title("Does the probability scale survive?")
    ax.set_xlim(0, 1.3)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "transfer.png", bbox_inches="tight")
    plt.close(fig)
    print("  transfer.png")


def main() -> None:
    shots = pd.read_parquet(C.PROCESSED / "shots_scored.parquet")
    print(f"loaded {len(shots):,} scored shots\ngenerating figures:")
    fig_calibration(shots)
    fig_pitch_xg(shots)
    fig_freeze_frame_effect(shots)
    fig_deserved_table(shots)
    fig_transfer()
    fig_shap(shots)
    print(f"\nfigures written to {C.FIGURES}")


if __name__ == "__main__":
    main()
