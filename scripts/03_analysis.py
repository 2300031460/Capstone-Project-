"""Stage 3: the analyses that turn xG values into findings.

Runs, in order:
  1. Post-shot xG (xGOT), then goalkeeper and finishing decomposition
  2. Match outcome probabilities and the deserved league table
  3. Player finishing ratings with empirical-Bayes shrinkage
  4. Split-half reliability of finishing -- the test of whether it is a skill
  5. Cross-league and cross-domain transfer
  6. Recalibration rescue

Usage:  python scripts/03_analysis.py
Output: reports/*.csv, reports/findings.json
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
from xglab import players as P
from xglab import simulate as S
from xglab import transfer as T
from xglab import xgot as X

pd.set_option("display.width", 200)


def main() -> None:
    t0 = time.time()
    shots = pd.read_parquet(C.PROCESSED / "shots_scored.parquet")
    print(f"loaded {len(shots):,} scored shots")
    findings: dict = {}

    # ---------------------------------------------------------------- xGOT
    print("\n[1] post-shot xG (xGOT)")
    on_target = shots[X.is_on_target(shots)].copy()
    print(f"  on-target shots: {len(on_target):,} "
          f"({on_target['is_goal'].mean():.3f} conversion)")
    xgot_model, xgot_feats = X.train_xgot_model(on_target)
    shots = X.add_xgot(shots, xgot_model, xgot_feats)
    joblib.dump({"model": xgot_model, "features": xgot_feats},
                C.MODELS / "xgot_model.joblib")

    ot = shots[shots["on_target"] == 1]
    print(f"  mean xG of on-target shots:   {ot['xg'].mean():.4f}")
    print(f"  mean xGOT of on-target shots: {ot['xgot'].mean():.4f}")
    print(f"  actual conversion:            {ot['is_goal'].mean():.4f}")
    findings["xgot"] = {
        "n_on_target": int(len(ot)),
        "mean_xg": float(ot["xg"].mean()),
        "mean_xgot": float(ot["xgot"].mean()),
        "actual": float(ot["is_goal"].mean()),
    }
    shots.to_parquet(C.PROCESSED / "shots_scored.parquet", index=False)

    # ------------------------------------------------------------ keepers
    print("\n[2] goalkeeper shot-stopping")
    gk = X.goalkeeper_ratings(shots[shots["group"] == "big4"], min_shots=40)
    gk.to_csv(C.REPORTS / "goalkeeper_ratings.csv", index=False)
    print(f"  rated {len(gk)} goalkeepers with 40+ on-target shots faced")
    if len(gk):
        print("  best shot-stoppers:")
        print(gk.head(6)[["gk_name", "competition", "shots_faced", "goals_conceded",
                          "xgot_faced", "goals_prevented", "significant"]]
              .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print("  worst:")
        print(gk.tail(3)[["gk_name", "competition", "shots_faced", "goals_conceded",
                          "xgot_faced", "goals_prevented", "significant"]]
              .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        findings["goalkeeping"] = {
            "n_rated": int(len(gk)),
            "n_significant": int(gk["significant"].sum()),
            "pct_significant": float(100 * gk["significant"].mean()),
            "best_keeper": str(gk.iloc[0]["gk_name"]),
            "best_goals_prevented": float(gk.iloc[0]["goals_prevented"]),
        }

    # ------------------------------------------------------- match tables
    print("\n[3] match outcome probabilities and deserved tables")
    big4 = shots[shots["group"] == "big4"]
    matches = S.match_table(big4)
    matches.to_csv(C.REPORTS / "match_outcomes.csv", index=False)
    table = S.league_table(matches)
    table.to_csv(C.REPORTS / "league_tables.csv", index=False)
    print(f"  {len(matches):,} matches, {len(table)} team-seasons")

    undeserved = matches.nsmallest(5, "result_deserved")
    print("  most undeserved results (winner had the lower chance of winning):")
    for _, m in undeserved.iterrows():
        print(f"    {m['home_team']} {m['home_goals']}-{m['away_goals']} {m['away_team']}"
              f"  xG {m['home_xg']:.2f}-{m['away_xg']:.2f}"
              f"  P(actual result) = {m['result_deserved']:.3f}")

    biggest = table.reindex(table["pts_over_xpts"].abs().sort_values(ascending=False).index)
    print("  biggest overperformers and underperformers vs deserved points:")
    for _, r in biggest.head(6).iterrows():
        print(f"    {r['team'][:24]:24s} {r['competition'][:22]:22s} "
              f"pts={r['pts']:.0f} xPts={r['xpts']:.1f} "
              f"diff={r['pts_over_xpts']:+.1f} rank {r['actual_rank']:.0f}->{r['deserved_rank']:.0f}")

    findings["matches"] = {
        "n_matches": int(len(matches)),
        "mean_abs_rank_change": float(table["rank_delta"].abs().mean()),
        "max_pts_over_xpts": float(table["pts_over_xpts"].max()),
        "min_pts_over_xpts": float(table["pts_over_xpts"].min()),
    }

    # ------------------------------------------------------------ players
    print("\n[4] player finishing with shrinkage")
    open_play = big4[big4["is_penalty"] == 0]
    fin = P.finishing_ratings(open_play, min_shots=30)
    fin.to_csv(C.REPORTS / "player_finishing.csv", index=False)
    vr = float(fin["variance_ratio"].iloc[0])
    tau2 = float(fin["tau2"].iloc[0])
    n_sig, n_tot = int(fin["significant"].sum()), len(fin)
    print(f"  rated {n_tot} players with 30+ non-penalty shots")
    print(f"  observed variance / pure-luck variance = {vr:.4f}")
    print(f"  population skill variance tau^2 = {tau2:.8f}")
    print(f"  players distinguishable from average at 95%: {n_sig} of {n_tot} "
          f"({100 * n_sig / n_tot:.1f}%) -- chance alone predicts 5.0%")
    print(f"  surviving Benjamini-Hochberg FDR correction: "
          f"{int(fin['significant_fdr'].sum())} of {n_tot}")
    print(f"  surviving Bonferroni correction: "
          f"{int(fin['significant_bonferroni'].sum())} of {n_tot}")
    if tau2 <= 0:
        print("  RESULT: no detectable finishing skill in this sample. The spread of")
        print("  goals-minus-xG across players is fully accounted for by binomial")
        print("  variance, so every shrunk rating collapses to zero. Any ranking")
        print("  built on raw GAX here would be a ranking of luck.")
    print("  largest raw GAX (the ranking this project declines to publish as skill):")
    print(fin.reindex(fin["gax"].sort_values(ascending=False).index)
          .head(6)[["player", "team", "shots", "goals", "xg", "gax", "z_score",
                    "p_value", "significant_fdr"]]
          .to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    rel = P.split_half_reliability(open_play, min_shots_per_half=20)
    print(f"\n  split-half reliability of finishing: r = {rel['correlation']:.3f} "
          f"(n = {rel['n_players']} players)")
    print(f"  Spearman-Brown corrected: {rel['spearman_brown']:.3f}")
    findings["finishing"] = {
        "n_players": int(len(fin)),
        "tau2": float(fin["tau2"].iloc[0]),
        "variance_ratio": float(fin["variance_ratio"].iloc[0]),
        "pct_significant": float(100 * fin["significant"].mean()),
        "median_shrink": float(fin["shrink_factor"].median()),
        "n_significant": int(fin["significant"].sum()),
        "n_significant_fdr": int(fin["significant_fdr"].sum()),
        "n_significant_bonferroni": int(fin["significant_bonferroni"].sum()),
        "reliability": rel,
    }

    # ----------------------------------------------------------- transfer
    print("\n[5] cross-league transfer (same season, four leagues)")
    lolo = T.leave_one_league_out(big4)
    lolo.to_csv(C.REPORTS / "transfer_cross_league.csv", index=False)
    if len(lolo):
        print(lolo[["target", "n_train", "n_shots", "brier", "within_brier",
                    "brier_penalty_pct", "ece", "cal_slope", "auc", "within_auc"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        findings["cross_league"] = {
            "mean_brier_penalty_pct": float(lolo["brier_penalty_pct"].mean()),
            "max_brier_penalty_pct": float(lolo["brier_penalty_pct"].max()),
            "mean_cal_slope": float(lolo["cal_slope"].mean()),
        }

    print("\n[6] domain transfer")
    dom = T.domain_transfer(shots)
    dom.to_csv(C.REPORTS / "transfer_domain.csv", index=False)
    if len(dom):
        print(dom[["model", "n_train", "n_shots", "brier", "within_brier",
                   "brier_penalty_pct", "ece", "cal_slope", "auc", "within_auc"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        findings["domain_transfer"] = dom[
            ["model", "brier", "within_brier", "brier_penalty_pct", "cal_slope"]
        ].to_dict("records")

    print("\n[7] can recalibration rescue a transferred model?")
    rescue = []
    for src, tgt in [("big4", "womens"), ("big4", "intl")]:
        r = T.recalibration_gain(shots, src, tgt)
        if r:
            rescue.append({k: v for k, v in r.items() if k != "full_sample_before"})
            print(f"  {src} -> {tgt}: brier {r['brier_raw']:.5f} -> "
                  f"{r['brier_recalibrated']:.5f} "
                  f"({r['brier_recovered_pct']:+.1f}%), "
                  f"slope {r['slope_raw']:.3f} -> {r['slope_recalibrated']:.3f}, "
                  f"using {r['n_recalibration_matches']} target matches")
    findings["recalibration"] = rescue

    with open(C.REPORTS / "findings.json", "w", encoding="utf-8") as fh:
        json.dump(findings, fh, indent=2, default=float)
    print(f"\ndone in {time.time() - t0:.0f}s -- results in reports/")


if __name__ == "__main__":
    main()
