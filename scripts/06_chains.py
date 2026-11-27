"""Stage 6: possession chains and Expected Threat.

Downloads the full event stream for the four men's leagues, converts it to
SPADL via socceraction, fits an Expected Threat grid on the corpus, and values
every action by the threat it added.

This is what lets the project credit chance *creation* rather than only
shooting and saving, and it is what the goal reconstruction is built on.

Usage:  python scripts/06_chains.py
Output: data/processed/actions.parquet, chains.parquet,
        models/xt_grid.npy, reports/chain_summary.csv, creator_ratings.csv
"""
from __future__ import annotations

import concurrent.futures as cf
import os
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

from xglab import chains as CH
from xglab import config as C
from xglab import ingest


def _one(args):
    match, label = args
    try:
        events = ingest._get(f"{C.SB_BASE}/events/{match['match_id']}.json")
        acts = CH.to_spadl(events, match["match_id"],
                           match["home_team"]["home_team_id"])
        acts["competition"] = label
        return acts
    except Exception as exc:  # noqa: BLE001
        print(f"  ! match {match.get('match_id')}: {type(exc).__name__}: {exc}")
        return None


def load_actions() -> pd.DataFrame:
    out_actions = C.PROCESSED / "actions.parquet"
    if out_actions.exists():
        print(f"actions already present, loading {out_actions.name}")
        return pd.read_parquet(out_actions)

    tasks = []
    for cid, sid, label in C.BIG4_2015_16:
        for m in ingest.fetch_matches(cid, sid):
            tasks.append((m, label))
    print(f"converting {len(tasks)} matches to SPADL ...")

    # socceraction's converter is row-wise Python and holds the GIL, so threads
    # give almost no speed-up. Processes do: 45 minutes serial becomes three.
    frames = []
    workers = max(2, min(16, (os.cpu_count() or 4) - 2))
    print(f"  using {workers} worker processes")
    t0 = time.time()
    with cf.ProcessPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(_one, tasks, chunksize=8), 1):
            if res is not None:
                frames.append(res)
            if i % 250 == 0:
                print(f"  {i}/{len(tasks)} matches, "
                      f"{sum(len(f) for f in frames):,} actions, "
                      f"{time.time() - t0:.0f}s")

    actions = pd.concat(frames, ignore_index=True)
    keep = ["game_id", "competition", "possession", "period_id", "time_seconds",
            "team_id", "team_name", "player_id", "player_name", "type_name",
            "result_name", "bodypart_name", "start_x", "start_y",
            "end_x", "end_y", "original_event_id"]
    actions = actions[[c for c in keep if c in actions.columns]]
    actions.to_parquet(out_actions, index=False)
    print(f"wrote {len(actions):,} actions -> {out_actions}")
    return actions


def main() -> None:
    t0 = time.time()
    actions = load_actions()
    print(f"\nactions: {len(actions):,} from {actions['game_id'].nunique():,} matches")
    print(actions["type_name"].value_counts().head(6).to_string())

    # ------------------------------------------------------------ fit xT
    print("\nfitting Expected Threat grid ...")
    xt = CH.ExpectedThreat(n_x=16, n_y=12).fit(actions)
    np.save(C.MODELS / "xt_grid.npy", xt.xt)
    print(f"  grid {xt.xt.shape}, range {xt.xt.min():.5f} to {xt.xt.max():.5f}")
    for name, third in zip(["defensive", "middle", "attacking"],
                           np.array_split(xt.xt, 3, axis=0)):
        print(f"    {name:11s} mean {third.mean():.5f}  max {third.max():.5f}")

    # ------------------------------------------------------- build chains
    print("\nvaluing actions ...")
    ch = CH.build_chains(actions, xt)
    ch.to_parquet(C.PROCESSED / "chains.parquet", index=False)

    summary = CH.chain_summary(ch)
    summary.to_csv(C.REPORTS / "chain_summary.csv", index=False)
    print(f"  {len(summary):,} possessions")
    print(f"  ending in a shot: {summary['ended_in_shot'].mean():.1%}")
    print(f"  ending in a goal: {summary['ended_in_goal'].mean():.2%}")

    # Validity check: does threat generated actually predict scoring?
    q = pd.qcut(summary["xt_total"], 10, labels=False, duplicates="drop")
    val = summary.groupby(q).agg(
        n=("goals", "size"), mean_xt=("xt_total", "mean"),
        goal_rate=("ended_in_goal", "mean"), shot_rate=("ended_in_shot", "mean"))
    print("\n  possession threat vs actual outcome (deciles):")
    print(val.round(4).to_string())
    corr = summary["xt_total"].corr(summary["ended_in_goal"])
    print(f"  correlation(chain xT, chain ended in goal) = {corr:.4f}")

    # --------------------------------------------------- creator ratings
    print("\ncreator ratings")
    move = ch[ch["xt_delta"] != 0].copy()
    # Raw xT total is a VOLUME metric: a centre-back playing 3,000 safe
    # progressive passes accumulates more of it than a winger playing 400
    # dangerous ones. Three views are reported rather than one, because they
    # answer different questions and only the third means "chance creation".
    move["final_third"] = (move["end_x"] >= 70.0).astype(int)
    move["xt_final_third"] = move["xt_delta"] * move["final_third"]

    creators = move.groupby("player_id", as_index=False).agg(
        actions=("xt_delta", "size"),
        xt_total=("xt_delta", "sum"),
        xt_final_third=("xt_final_third", "sum"),
        competition=("competition", "first"),
    )
    creators = creators[creators["actions"] >= 200].copy()
    creators["xt_per_100"] = 100 * creators["xt_total"] / creators["actions"]

    names = (ch.dropna(subset=["player_id", "player_name"])
             .drop_duplicates("player_id")
             .set_index("player_id")["player_name"])
    creators["player"] = creators["player_id"].map(names)
    creators["team"] = creators["player_id"].map(
        ch.dropna(subset=["player_id"]).drop_duplicates("player_id")
          .set_index("player_id")["team_name"])
    creators = creators.sort_values("xt_final_third", ascending=False)
    creators.to_csv(C.REPORTS / "creator_ratings.csv", index=False)
    print(f"  rated {len(creators)} players with 200+ valued actions")

    cols = ["player", "team", "competition", "actions", "xt_total",
            "xt_per_100", "xt_final_third"]

    def fmt(v):
        return f"{v:.3f}"

    print("\n  by VOLUME (raw xT total) -- rewards ball-playing defenders:")
    print(creators.nlargest(5, "xt_total")[cols].to_string(index=False, float_format=fmt))
    print("\n  by EFFICIENCY (xT per 100 actions, 500+ actions):")
    print(creators[creators["actions"] >= 500].nlargest(5, "xt_per_100")[cols]
          .to_string(index=False, float_format=fmt))
    print("\n  by CHANCE CREATION (xT from actions ending in the final third):")
    print(creators.nlargest(8, "xt_final_third")[cols]
          .to_string(index=False, float_format=fmt))

    # ------------------------------------------------ chain reconstruction
    print("\n\nGOAL RECONSTRUCTION -- how danger built through one possession")
    pid_names = names.to_dict()
    goals = ch[(ch["type_name"] == "shot") & (ch["result_name"] == "success")]
    best, best_total = None, -1.0
    for _, g in goals.head(3000).iterrows():
        chain = ch[(ch["game_id"] == g["game_id"])
                   & (ch["possession"] == g["possession"])]
        tot = float(chain["xt_delta"].sum())
        if len(chain) >= 6 and tot > best_total:
            best, best_total = chain, tot
        if best is not None and best_total > 0.25 and len(best) >= 8:
            break

    if best is not None:
        print(f"  match {int(best['game_id'].iloc[0])}, "
              f"possession {int(best['possession'].iloc[0])}, "
              f"{len(best)} actions, {best_total:.4f} total threat added\n")
        print("  {:>2}  {:<12} {:<26} {:>9}  danger".format(
            "#", "action", "player", "added"))
        cum = 0.0
        for i, (_, a) in enumerate(best.iterrows(), 1):
            cum += a["xt_delta"]
            bar = "#" * min(30, int(max(0.0, cum) * 200))
            nm = str(pid_names.get(a["player_id"], "?"))[:26]
            print("  {:>2}  {:<12} {:<26} {:>+9.4f}  {}".format(
                i, str(a["type_name"]), nm, a["xt_delta"], bar))

        key = CH.key_action(best)
        if key is not None:
            print(f"\n  Largest single increase in scoring probability: "
                  f"{key['type_name']} by "
                  f"{pid_names.get(key['player_id'], '?')} ({key['xt_delta']:+.4f}).")
            print("  Stated as the largest measured increase in threat, not as a")
            print("  causal claim about what caused the goal.")

    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
