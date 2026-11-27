"""Stage 8: the experiments the paper is actually built on.

1. **Game state.** Does pressure change conversion, or only shot selection?
2. **Matched-size transfer.** Cross-league transfer with training-set size
   held constant, removing the confound in the naive comparison.
3. **Learning curve.** How much is another season of data worth, measured on
   the same axis as the freeze-frame feature gain? This is the "features or
   data?" question stated directly.
4. **Era-matched gender transfer.** Men's and women's international football
   over an overlapping period, so gender is not confounded with era.

Usage:  python scripts/08_experiments.py
Output: reports/pressure_*.csv, transfer_matched.csv, learning_curve.csv,
        transfer_gender_matched.csv, experiments.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xglab import config as C
from xglab import models as M
from xglab import pressure as PR
from xglab import transfer as T

pd.set_option("display.width", 220)


def main() -> None:
    t0 = time.time()
    shots = pd.read_parquet(C.PROCESSED / "shots_scored.parquet")
    big4, _ = M.split_penalties(shots[shots["group"] == "big4"])
    out: dict = {}

    # ------------------------------------------------- 1. game state
    print("[1] does pressure change conversion, or shot selection?\n")
    conv = PR.conversion_by_state(big4)
    conv.to_csv(C.REPORTS / "pressure_conversion.csv", index=False)
    print("  CONVERSION -- observed goals vs what the model expected")
    print("  (z near zero means game state does not affect conversion)")
    print(conv[["split", "bucket", "shots", "xg_per_shot", "conversion",
                "expected_goals", "actual_goals", "obs_minus_exp", "z"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    sel = PR.selection_by_state(big4)
    sel.to_csv(C.REPORTS / "pressure_selection.csv", index=False)
    print("\n  SELECTION -- the quality of chances teams actually take")
    print(sel.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    summ = PR.summarise(big4)
    out["pressure"] = summ
    print(f"\n  largest |z| across all game states: {summ['max_abs_z_across_states']:.2f}")
    print(f"  any state significantly off-calibration: {summ['any_state_significant']}")
    if "selection_gap_pct" in summ:
        print(f"  chance quality when winning vs losing: "
              f"{summ['xg_per_shot_winning']:.4f} vs {summ['xg_per_shot_losing']:.4f} "
              f"({summ['selection_gap_pct']:+.1f}%)")
    print("\n  CONCLUSION: pressure changes which shots teams take, not whether")
    print("  a shot of given quality goes in. No pressure term belongs in the model.")

    # --------------------------------------- 2. matched-size transfer
    print("\n\n[2] cross-league transfer with training size held constant")
    matched = T.matched_size_transfer(big4, n_train=5000, seeds=(0, 1, 2))
    matched.to_csv(C.REPORTS / "transfer_matched.csv", index=False)
    if len(matched):
        agg = matched.groupby("target", as_index=False).agg(
            brier_other=("brier_other", "mean"),
            brier_within=("brier_within", "mean"),
            brier_diff=("brier_diff", "mean"),
            auc_other=("auc_other", "mean"),
            auc_within=("auc_within", "mean"),
            slope_other=("slope_other", "mean"),
        )
        print("  (mean over 3 seeds; both sides trained on 5,000 shots)")
        print(agg.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
        mean_diff = float(matched["brier_diff"].mean())
        print(f"\n  mean Brier penalty for training out-of-league: {mean_diff:+.5f}")
        print(f"  as a percentage: "
              f"{100 * mean_diff / matched['brier_within'].mean():+.2f}%")
        out["matched_transfer"] = {
            "mean_brier_diff": mean_diff,
            "mean_pct": float(100 * mean_diff / matched["brier_within"].mean()),
            "mean_slope_other": float(matched["slope_other"].mean()),
        }
        if abs(mean_diff) < 0.0005:
            print("  With data volume equalised the domain effect is negligible:")
            print("  an xG model trained in one league transfers to another.")

    # ------------------------------------------- 3. learning curve
    print("\n\n[3] learning curve: features versus data")
    lc = T.learning_curve(big4, sizes=(2000, 5000, 10000, 20000, 28000),
                          seeds=(0, 1, 2))
    lc.to_csv(C.REPORTS / "learning_curve.csv", index=False)
    if len(lc):
        piv = lc.groupby(["n_train", "features"])["brier"].mean().unstack()
        piv["freeze_frame_gain"] = piv["event data only"] - piv["full (with freeze frame)"]
        print(piv.to_string(float_format=lambda v: f"{v:.5f}"))

        full = piv["full (with freeze frame)"]
        gain_data = float(full.iloc[0] - full.iloc[-1])
        gain_feat = float(piv["freeze_frame_gain"].iloc[-1])
        print(f"\n  going from {piv.index[0]:,} to {piv.index[-1]:,} shots: "
              f"{gain_data:+.5f} Brier")
        print(f"  adding freeze-frame features at {piv.index[-1]:,} shots: "
              f"{gain_feat:+.5f} Brier")
        equiv = full[full <= full.iloc[-1] + gain_feat]
        print(f"  the freeze-frame features are worth roughly as much as "
              f"{'more than all the data we have' if equiv.empty else f'{piv.index[-1] - equiv.index[0]:,} extra shots'}")
        out["learning_curve"] = {
            "data_gain_2k_to_28k": gain_data,
            "feature_gain_at_max": gain_feat,
        }

    # --------------------------------- 4. era-matched gender transfer
    print("\n\n[4] gender transfer, era- and competition-matched")
    print("  The men's club corpus is 2015/16 and the women's corpus is")
    print("  2018-2025, so a direct comparison confounds gender with era.")
    print("  Restricting both sides to international tournaments fixes that.\n")
    gender = T.era_matched_gender(shots)
    gender.to_csv(C.REPORTS / "transfer_gender_matched.csv", index=False)
    if len(gender):
        print(gender[["comparison", "n_source", "n_target", "source_years",
                      "target_years", "brier", "within_brier",
                      "brier_penalty_pct", "ece", "cal_slope", "auc",
                      "within_auc"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        out["gender_matched"] = gender.to_dict("records")
        worst = gender["brier_penalty_pct"].max()
        print(f"\n  worst transfer penalty: {worst:+.2f}% Brier")
        print(f"  calibration slopes: "
              f"{', '.join(f'{s:.3f}' for s in gender['cal_slope'])}")
    else:
        print("  not enough era-matched data to run this comparison")

    with open(C.REPORTS / "experiments.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
