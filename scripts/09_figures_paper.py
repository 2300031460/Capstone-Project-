"""Stage 9: figures for the paper.

Four figures covering the contributions that stages 6-8 produced:

  learning_curve.png  -- features versus data, the central result
  xt_grid.png         -- the Expected Threat surface and a reconstructed goal
  pressure.png        -- conversion is flat across game states; selection is not
  transfer_matched.png-- transfer with training size held constant

Usage:  python scripts/09_figures_paper.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xglab import config as C

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False,
})
GREEN, ORANGE, BLUE = "#0f7a4d", "#c9821e", "#2a5f8f"


def fig_learning_curve() -> None:
    """Is it cheaper to buy more matches, or richer data on the ones you have?"""
    lc = pd.read_csv(C.REPORTS / "learning_curve.csv")
    piv = lc.groupby(["n_train", "features"])["brier"].agg(["mean", "std"])
    full = piv.xs("full (with freeze frame)", level="features")
    event = piv.xs("event data only", level="features")

    fig, ax = plt.subplots(figsize=(7, 4.6))
    for d, name, col in [(full, "with freeze-frame features", GREEN),
                         (event, "event data only", ORANGE)]:
        ax.plot(d.index, d["mean"], "o-", color=col, lw=1.8, ms=5, label=name)
        ax.fill_between(d.index, d["mean"] - d["std"], d["mean"] + d["std"],
                        color=col, alpha=0.15)

    # The horizontal read: how much extra data would buy the same gain?
    best_event = float(event["mean"].iloc[-1])
    reach = full["mean"][full["mean"] <= best_event]
    ax.axhline(best_event, color=ORANGE, ls=":", lw=1, alpha=0.8)
    if len(reach):
        n_needed = int(reach.index[0])
        ratio = event.index[-1] / n_needed
        nl = chr(10)
        msg = nl.join([
            f"event-only data with {event.index[-1]:,} shots",
            "is matched by freeze-frame data",
            f"with just {n_needed:,} shots -- a {ratio:.1f}x data",
            "advantage does not close the gap",
        ])
        ax.annotate(
            msg,
            xy=(n_needed, float(reach.iloc[0])),
            xytext=(0.36, 0.62), textcoords="axes fraction", fontsize=7.8,
            color="#333",
            arrowprops=dict(arrowstyle="->", color="#888", lw=0.9))

    ax.set_xlabel("training shots")
    ax.set_ylabel("Brier score (lower is better)")
    ax.set_title("Features versus data")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "learning_curve.png", bbox_inches="tight")
    plt.close(fig)
    print("  learning_curve.png")


def fig_xt() -> None:
    """The threat surface, and one goal decomposed action by action."""
    grid = np.load(C.MODELS / "xt_grid.npy")
    chains = pd.read_parquet(C.PROCESSED / "chains.parquet")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4),
                             gridspec_kw={"width_ratios": [1.05, 1]})

    ax = axes[0]
    im = ax.imshow(grid.T, origin="lower", cmap="viridis", aspect="auto",
                   extent=[0, 105, 0, 68])
    ax.set_title("Expected Threat: value of holding the ball here")
    ax.set_xlabel("metres towards goal ->")
    ax.set_ylabel("width")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.035, label="P(possession becomes a goal)")

    # A reconstructed goal: cumulative threat through one possession.
    goals = chains[(chains["type_name"] == "shot")
                   & (chains["result_name"] == "success")]
    best, best_tot = None, -1.0
    for _, g in goals.head(2500).iterrows():
        ch = chains[(chains["game_id"] == g["game_id"])
                    & (chains["possession"] == g["possession"])]
        tot = float(ch["xt_delta"].sum())
        if 6 <= len(ch) <= 16 and tot > best_tot:
            best, best_tot = ch, tot
        if best is not None and best_tot > 0.25 and len(best) >= 8:
            break

    ax = axes[1]
    if best is not None:
        cum = best["xt_delta"].cumsum().to_numpy()
        steps = np.arange(1, len(cum) + 1)
        colors = [GREEN if v > 0.01 else "#b9c6cf" for v in best["xt_delta"]]
        ax.bar(steps, cum, color=colors, alpha=0.9)
        labels = [str(t)[:9] for t in best["type_name"]]
        ax.set_xticks(steps)
        ax.set_xticklabels(labels, rotation=55, fontsize=6.5, ha="right")
        top = int(np.argmax(best["xt_delta"].to_numpy()))
        ax.annotate(f"largest single increase\n{best['type_name'].iloc[top]} "
                    f"({best['xt_delta'].iloc[top]:+.3f})",
                    xy=(top + 1, cum[top]), xytext=(0.05, 0.78),
                    textcoords="axes fraction", fontsize=7.5, color="#333",
                    arrowprops=dict(arrowstyle="->", color="#888", lw=0.9))
        ax.set_ylabel("cumulative threat")
        ax.set_title(f"One goal, decomposed ({len(best)} actions)")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "xt_grid.png", bbox_inches="tight")
    plt.close(fig)
    print("  xt_grid.png")


def fig_pressure() -> None:
    """Conversion is flat across game states; chance quality is not."""
    conv = pd.read_csv(C.REPORTS / "pressure_conversion.csv")
    sel = pd.read_csv(C.REPORTS / "pressure_selection.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))

    ax = axes[0]
    d = conv[conv["split"].isin(["score state", "high pressure", "clock"])]
    y = np.arange(len(d))
    ax.barh(y, d["z"], color=[GREEN if abs(v) < 1.96 else ORANGE for v in d["z"]],
            alpha=0.9)
    ax.axvline(0, color="k", lw=1)
    for v in (-1.96, 1.96):
        ax.axvline(v, color="#b33", ls="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(d["bucket"], fontsize=7.5)
    ax.set_xlabel("z: observed minus expected goals, in luck-only SDs")
    ax.set_title("Conversion: no game state deviates")
    ax.set_xlim(-3, 3)

    ax = axes[1]
    order = ["losing", "level", "winning"]
    s = sel.set_index("state").reindex(order)
    ax.bar(order, s["xg_per_shot"], color=BLUE, alpha=0.9)
    for i, v in enumerate(s["xg_per_shot"]):
        ax.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=8)
    ax.set_ylabel("mean xG per shot")
    ax.set_title("Selection: chance quality differs sharply")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "pressure.png", bbox_inches="tight")
    plt.close(fig)
    print("  pressure.png")


def fig_transfer_matched() -> None:
    """Cross-league transfer once training-set size is equalised."""
    m = pd.read_csv(C.REPORTS / "transfer_matched.csv")
    agg = m.groupby("target").agg(
        other=("brier_other", "mean"), within=("brier_within", "mean"),
        other_sd=("brier_other", "std"), within_sd=("brier_within", "std"))

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(agg))
    ax.bar(x - 0.2, agg["other"], 0.4, yerr=agg["other_sd"], capsize=3,
           label="trained on other leagues", color=GREEN, alpha=0.9)
    ax.bar(x + 0.2, agg["within"], 0.4, yerr=agg["within_sd"], capsize=3,
           label="trained within league", color=ORANGE, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace(" 2015/16", "") for t in agg.index],
                       rotation=15, fontsize=8)
    ax.set_ylabel("Brier score")
    ax.set_title("Cross-league transfer, training size held constant "
                 "(5,000 shots each)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "transfer_matched.png", bbox_inches="tight")
    plt.close(fig)
    print("  transfer_matched.png")


def main() -> None:
    print("generating paper figures:")
    fig_learning_curve()
    fig_xt()
    fig_pressure()
    fig_transfer_matched()
    print(f"\nwritten to {C.FIGURES}")


if __name__ == "__main__":
    main()
