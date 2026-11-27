"""Download StatsBomb open data and extract a flat shot table.

Raw event JSON is streamed, parsed, and discarded -- only shots and the goal
timeline are kept. This keeps the repository reproducible without vendoring
several gigabytes of third-party data.

Data (c) StatsBomb, used under the StatsBomb Public Data User Agreement.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import time
from typing import Any

import pandas as pd
import requests

from . import config as C

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "xg-lab/0.1 (research)"})


def _get(url: str, retries: int = 4) -> Any:
    """GET with linear backoff. Raises on final failure."""
    last = None
    for attempt in range(retries):
        try:
            r = _SESSION.get(url, timeout=60)
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # noqa: BLE001 - retried below
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed after {retries} attempts: {url}") from last


def _nm(d: Any, *keys: str, default=None):
    """Safely walk nested dicts, returning `default` on any missing link."""
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
        if cur is None:
            return default
    return cur


def fetch_matches(competition_id: int, season_id: int) -> list[dict]:
    return _get(f"{C.SB_BASE}/matches/{competition_id}/{season_id}.json")


def _goal_timeline(events: list[dict]) -> list[tuple]:
    """Every goal in the match as (period, minute, second, benefiting_team).

    Covers both normal goals and own goals, which StatsBomb records as an
    'Own Goal For' event on the team that benefits.
    """
    goals = []
    for e in events:
        etype = _nm(e, "type", "name")
        team = _nm(e, "team", "name")
        if etype == "Shot" and _nm(e, "shot", "outcome", "name") == "Goal":
            goals.append((e.get("period", 1), e.get("minute", 0), e.get("second", 0), team))
        elif etype == "Own Goal For":
            goals.append((e.get("period", 1), e.get("minute", 0), e.get("second", 0), team))
    goals.sort(key=lambda g: (g[0], g[1], g[2]))
    return goals


def extract_shots(events: list[dict], match: dict, comp_label: str, group: str) -> list[dict]:
    """Flatten every shot in one match into a row dict."""
    home = _nm(match, "home_team", "home_team_name")
    away = _nm(match, "away_team", "away_team_name")
    goals = _goal_timeline(events)
    rows = []

    for e in events:
        if _nm(e, "type", "name") != "Shot":
            continue
        shot = e.get("shot") or {}
        loc = e.get("location") or [None, None]
        end = shot.get("end_location") or []
        team = _nm(e, "team", "name")

        # Score state strictly BEFORE this shot -- used for game-state features.
        key = (e.get("period", 1), e.get("minute", 0), e.get("second", 0))
        gf = sum(1 for g in goals if (g[0], g[1], g[2]) < key and g[3] == team)
        ga = sum(1 for g in goals if (g[0], g[1], g[2]) < key and g[3] != team)

        ff = shot.get("freeze_frame")
        rows.append(
            {
                "shot_id": e.get("id"),
                "match_id": match.get("match_id"),
                "competition": comp_label,
                "group": group,
                "match_date": match.get("match_date"),
                "team": team,
                "opponent": away if team == home else home,
                "is_home": team == home,
                "player": _nm(e, "player", "name"),
                "player_id": _nm(e, "player", "id"),
                "position": _nm(e, "position", "name"),
                "period": e.get("period"),
                "minute": e.get("minute"),
                "second": e.get("second"),
                "x": loc[0] if len(loc) > 0 else None,
                "y": loc[1] if len(loc) > 1 else None,
                "end_x": end[0] if len(end) > 0 else None,
                "end_y": end[1] if len(end) > 1 else None,
                "end_z": end[2] if len(end) > 2 else None,
                "shot_type": _nm(shot, "type", "name"),
                "body_part": _nm(shot, "body_part", "name"),
                "technique": _nm(shot, "technique", "name"),
                "outcome": _nm(shot, "outcome", "name"),
                "play_pattern": _nm(e, "play_pattern", "name"),
                "first_time": bool(shot.get("first_time", False)),
                "one_on_one": bool(shot.get("one_on_one", False)),
                "open_goal": bool(shot.get("open_goal", False)),
                "deflected": bool(shot.get("deflected", False)),
                "redirect": bool(shot.get("redirect", False)),
                "follows_dribble": bool(shot.get("follows_dribble", False)),
                "under_pressure": bool(e.get("under_pressure", False)),
                "aerial_won": bool(shot.get("aerial_won", False)),
                "duration": e.get("duration"),
                "statsbomb_xg": shot.get("statsbomb_xg"),
                "goals_for_before": gf,
                "goals_against_before": ga,
                "freeze_frame": json.dumps(ff) if ff else None,
                "is_goal": int(_nm(shot, "outcome", "name") == "Goal"),
            }
        )
    return rows


def _one_match(args: tuple) -> list[dict]:
    match, comp_label, group = args
    try:
        events = _get(f"{C.SB_BASE}/events/{match['match_id']}.json")
        return extract_shots(events, match, comp_label, group)
    except Exception as exc:  # noqa: BLE001 - one bad match must not kill the run
        print(f"  ! match {match.get('match_id')} failed: {exc}")
        return []


def build_dataset(competitions, group: str, workers: int = 12, verbose: bool = True) -> pd.DataFrame:
    """Download every match in `competitions` and return one shot table."""
    tasks = []
    for cid, sid, label in competitions:
        try:
            matches = fetch_matches(cid, sid)
        except Exception as exc:  # noqa: BLE001
            print(f"  ! competition {label} unavailable: {exc}")
            continue
        tasks += [(m, label, group) for m in matches]
        if verbose:
            print(f"  {label}: {len(matches)} matches")

    if verbose:
        print(f"  downloading {len(tasks)} matches with {workers} workers ...")

    rows: list[dict] = []
    t0 = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(_one_match, tasks), 1):
            rows.extend(res)
            if verbose and i % 250 == 0:
                print(f"    {i}/{len(tasks)} matches, {len(rows)} shots, {time.time()-t0:.0f}s")

    df = pd.DataFrame(rows)
    if verbose:
        print(f"  done: {len(df)} shots from {df['match_id'].nunique()} matches "
              f"in {time.time()-t0:.0f}s")
    return df
