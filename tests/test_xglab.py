"""Tests for the parts where a silent error would corrupt every result.

Run with:  python -m pytest tests/ -q
or simply: python tests/test_xglab.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xglab import bootstrap as BS
from xglab import evaluate as E
from xglab import features as F
from xglab import players as P
from xglab import pressure as PR
from xglab import simulate as S
from xglab import xgot as X


# --------------------------------------------------------------- geometry
def test_shot_angle_shrinks_with_distance():
    """Straight-on shots subtend a smaller angle the further out they are."""
    near = F.shot_angle(114, 40)
    far = F.shot_angle(90, 40)
    assert near > far > 0


def test_shot_angle_penalty_spot_is_sane():
    """The penalty spot sits 12 yards out; the goal should subtend ~37 deg."""
    deg = np.degrees(F.shot_angle(108, 40))
    assert 30 < deg < 45, deg


def test_shot_angle_central_beats_wide():
    """From the same distance to goal, a central shot has the wider angle."""
    assert F.shot_angle(108, 40) > F.shot_angle(108, 60)


def test_shot_angle_never_nan():
    """Degenerate positions must not produce NaN -- they would poison training."""
    for x, y in [(120, 40), (120, 36), (120, 0), (0, 0), (60, 80)]:
        a = F.shot_angle(x, y)
        assert np.isfinite(a), (x, y, a)


# ------------------------------------------------------------ freeze frame
def _ff(players):
    import json
    return json.dumps(players)


def test_defender_on_goal_line_counts_in_cone():
    frame = _ff([
        {"location": [118, 40], "teammate": False, "position": {"name": "Center Back"}},
    ])
    out = F.freeze_frame_features(frame, 100.0, 40.0)
    assert out["opponents_in_cone"] == 1


def test_defender_behind_shooter_is_not_in_cone():
    frame = _ff([
        {"location": [80, 40], "teammate": False, "position": {"name": "Center Back"}},
    ])
    out = F.freeze_frame_features(frame, 100.0, 40.0)
    assert out["opponents_in_cone"] == 0


def test_teammates_do_not_count_as_defenders():
    frame = _ff([
        {"location": [110, 40], "teammate": True, "position": {"name": "Striker"}},
    ])
    out = F.freeze_frame_features(frame, 100.0, 40.0)
    assert out["opponents_in_cone"] == 0
    assert out["teammates_in_cone"] == 1


def test_goalkeeper_features_extracted():
    frame = _ff([
        {"location": [116, 40], "teammate": False,
         "position": {"name": "Goalkeeper"},
         "player": {"id": 99, "name": "Test Keeper"}},
    ])
    out = F.freeze_frame_features(frame, 100.0, 40.0)
    assert out["gk_present"] == 1
    assert out["gk_id"] == 99
    assert out["gk_name"] == "Test Keeper"
    assert np.isclose(out["gk_dist_off_line"], 4.0)


def test_missing_freeze_frame_is_nan_not_zero():
    """Absent data must not be silently read as 'no defenders present'."""
    out = F.freeze_frame_features(None, 100.0, 40.0)
    assert out["ff_available"] == 0
    assert np.isnan(out["opponents_in_cone"])


# ------------------------------------------------- poisson-binomial
def test_poisson_binomial_sums_to_one():
    pmf = S.poisson_binomial([0.1, 0.5, 0.9, 0.33])
    assert np.isclose(pmf.sum(), 1.0)


def test_poisson_binomial_matches_analytic_case():
    """Two shots: P(0) = (1-a)(1-b), P(2) = ab."""
    a, b = 0.3, 0.6
    pmf = S.poisson_binomial([a, b])
    assert np.isclose(pmf[0], (1 - a) * (1 - b))
    assert np.isclose(pmf[2], a * b)
    assert np.isclose(pmf[1], a * (1 - b) + b * (1 - a))


def test_poisson_binomial_matches_binomial_when_equal():
    from scipy.stats import binom
    p, n = 0.25, 6
    pmf = S.poisson_binomial([p] * n)
    assert np.allclose(pmf, binom.pmf(np.arange(n + 1), n, p))


def test_poisson_binomial_expectation_equals_total_xg():
    """Mean of the distribution must equal the summed xG."""
    probs = [0.72, 0.08, 0.25, 0.13]
    pmf = S.poisson_binomial(probs)
    assert np.isclose((pmf * np.arange(len(pmf))).sum(), sum(probs))


def test_outcome_probabilities_are_a_distribution():
    r = S.outcome_probabilities([0.5, 0.3], [0.2])
    total = r["p_home_win"] + r["p_draw"] + r["p_away_win"]
    assert np.isclose(total, 1.0)


def test_better_chances_win_more_often():
    strong = S.outcome_probabilities([0.6, 0.5, 0.4], [0.05])
    weak = S.outcome_probabilities([0.05], [0.6, 0.5, 0.4])
    assert strong["p_home_win"] > 0.8
    assert weak["p_home_win"] < 0.2


def test_no_shots_is_a_goalless_draw():
    r = S.outcome_probabilities([], [])
    assert np.isclose(r["p_draw"], 1.0)


# ------------------------------------------------------------- evaluation
def test_brier_rewards_the_better_forecast():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 0])
    good = np.where(y == 1, 0.8, 0.2)
    bad = np.where(y == 1, 0.2, 0.8)
    assert E.evaluate(y, good)["brier"] < E.evaluate(y, bad)["brier"]


def test_brier_skill_is_zero_for_the_base_rate():
    """Predicting the base rate for everything must score exactly zero skill."""
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.1).astype(int)
    p = np.full(len(y), y.mean())
    assert abs(E.evaluate(y, p)["brier_skill"]) < 1e-9


def test_perfect_calibration_has_slope_one():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.9, 40000)
    y = (rng.random(len(p)) < p).astype(int)
    res = E.evaluate(y, p)
    assert abs(res["cal_slope"] - 1.0) < 0.1
    assert res["ece"] < 0.02


def test_overconfident_model_has_slope_below_one():
    """Stretching probabilities toward the extremes must show up as slope < 1."""
    rng = np.random.default_rng(2)
    p = rng.uniform(0.05, 0.8, 30000)
    y = (rng.random(len(p)) < p).astype(int)
    logit = np.log(p / (1 - p))
    over = 1 / (1 + np.exp(-logit * 1.6))
    assert E.evaluate(y, over)["cal_slope"] < 0.9


def test_threshold_demo_collapses_on_rare_events():
    """The documented failure of F1 must actually reproduce."""
    rng = np.random.default_rng(3)
    y = (rng.random(20000) < 0.09).astype(int)
    p = np.clip(rng.beta(1.5, 14, len(y)), 0, 1)
    demo = E.threshold_metrics_demonstration(y, p)
    assert demo["accuracy"] > 0.85
    assert demo["f1"] < 0.2


# ---------------------------------------------------------------- players
def _fake_shots(n_players=200, shots_each=40, seed=0):
    """Players with NO finishing skill: goals drawn from xG exactly."""
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(n_players):
        xg = rng.beta(1.5, 9, shots_each)
        goals = (rng.random(shots_each) < xg).astype(int)
        for j in range(shots_each):
            rows.append({
                "player_id": pid, "player": f"P{pid}", "team": "T",
                "competition": "C", "match_id": pid * 1000 + j,
                "xg": xg[j], "is_goal": goals[j],
            })
    return pd.DataFrame(rows)


def test_shrinkage_finds_no_skill_when_there_is_none():
    """The whole point: pure luck must not be reported as ability."""
    df = _fake_shots()
    out = P.finishing_ratings(df, min_shots=30)
    assert out["tau2"].iloc[0] == 0.0
    assert np.allclose(out["gax_shrunk"], 0.0)
    assert out["variance_ratio"].iloc[0] < 1.25


def test_false_positive_rate_matches_the_nominal_level():
    """With no real skill, ~5% should look 'significant' before correction."""
    df = _fake_shots(n_players=400, seed=7)
    out = P.finishing_ratings(df, min_shots=30)
    assert 0.01 < out["significant"].mean() < 0.10
    # and essentially none should survive multiple-comparison correction
    assert out["significant_bonferroni"].sum() <= 1


def test_shrinkage_keeps_signal_when_skill_is_real():
    """A genuine effect must survive, or the estimator is useless."""
    rng = np.random.default_rng(5)
    rows = []
    for pid in range(150):
        boost = 2.0 if pid < 75 else 0.5   # two clearly different populations
        xg = rng.beta(1.5, 9, 400)
        p = np.clip(xg * boost, 0, 1)
        goals = (rng.random(len(xg)) < p).astype(int)
        for j in range(len(xg)):
            rows.append({"player_id": pid, "player": f"P{pid}", "team": "T",
                         "competition": "C", "xg": xg[j], "is_goal": goals[j]})
    out = P.finishing_ratings(pd.DataFrame(rows), min_shots=30)
    assert out["tau2"].iloc[0] > 0
    assert out["variance_ratio"].iloc[0] > 2.0
    assert out["gax_shrunk"].abs().max() > 0


# ------------------------------------------------------------------- xGOT
def test_on_target_excludes_saved_off_target():
    df = pd.DataFrame({
        "outcome": ["Goal", "Saved", "Off T", "Blocked", "Saved Off Target"],
        "end_y": [40.0] * 5,
        "end_z": [1.0] * 5,
    })
    assert X.is_on_target(df).tolist() == [True, True, False, False, False]


def test_on_target_requires_an_end_location():
    df = pd.DataFrame({"outcome": ["Goal", "Saved"],
                       "end_y": [40.0, None], "end_z": [1.0, 1.0]})
    assert X.is_on_target(df).tolist() == [True, False]


def test_placement_corner_is_further_from_the_keeper():
    df = pd.DataFrame({"end_y": [40.0, 36.3], "end_z": [0.9, 2.4]})
    out = X.placement_features(df)
    # Bottom-centre is an easy save; top corner is not.
    assert out["placement_corner_dist"].iloc[0] > out["placement_corner_dist"].iloc[1]


# ------------------------------------------------------------- bootstrap
def _fake_preds(n=4000, n_matches=200, seed=0):
    rng = np.random.default_rng(seed)
    groups = rng.integers(0, n_matches, n)
    p_good = rng.uniform(0.02, 0.6, n)
    y = (rng.random(n) < p_good).astype(int)
    # A deliberately worse forecast: the truth pushed toward the base rate.
    p_bad = 0.5 * p_good + 0.5 * p_good.mean()
    return y, p_good, p_bad, groups


def test_bootstrap_ci_brackets_the_point_estimate():
    y, p, _, g = _fake_preds()
    ci = BS.bootstrap_ci(y, p, g, metric="brier", n_boot=200)
    assert ci["lo"] < ci["point"] < ci["hi"]
    assert ci["se"] > 0


def test_paired_bootstrap_detects_a_real_difference():
    y, good, bad, g = _fake_preds()
    r = BS.paired_bootstrap(y, good, bad, g, metric="brier", n_boot=300)
    assert r["diff"] < 0          # the good forecast has lower Brier
    assert r["significant"]
    assert r["hi"] < 0            # interval excludes zero


def test_paired_bootstrap_finds_no_difference_when_identical():
    """A model compared against itself must never look significant."""
    y, p, _, g = _fake_preds()
    r = BS.paired_bootstrap(y, p, p.copy(), g, metric="brier", n_boot=300)
    assert abs(r["diff"]) < 1e-12
    assert not r["significant"]


def test_bootstrap_clusters_by_match():
    """Clustering must widen the interval when matches share a common effect.

    The earlier version of this test compared two independently generated
    datasets, which differ for reasons unrelated to clustering. The correct
    comparison holds the data fixed and varies only whether the resampling
    respects match boundaries.
    """
    rng = np.random.default_rng(11)
    n_matches, per_match = 60, 60
    groups = np.repeat(np.arange(n_matches), per_match)
    # A per-match effect makes shots within a match correlated, which is
    # exactly the structure an i.i.d. bootstrap would ignore.
    match_effect = rng.normal(0, 0.55, n_matches)[groups]
    base = rng.uniform(0.05, 0.5, n_matches * per_match)
    logit = np.log(base / (1 - base)) + match_effect
    p = 1 / (1 + np.exp(-logit))
    y = (rng.random(len(p)) < p).astype(int)

    clustered = BS.bootstrap_ci(y, p, groups, metric="brier", n_boot=400, seed=3)
    iid = BS.bootstrap_ci(y, p, np.arange(len(y)), metric="brier",
                          n_boot=400, seed=3)
    # Ignoring the clustering understates the spread by roughly 30% here.
    assert clustered["se"] > iid["se"] * 1.2, (clustered["se"], iid["se"])


# -------------------------------------------------------------- pressure
def _pressure_frame(seed=0):
    """Shots where conversion matches xG exactly, but losing teams shoot worse."""
    rng = np.random.default_rng(seed)
    rows = []
    for state, xg_mean, n in [("losing", 0.06, 4000), ("level", 0.09, 4000),
                              ("winning", 0.13, 4000)]:
        xg = np.clip(rng.beta(2, 2 / xg_mean - 2, n), 0.01, 0.95)
        goals = (rng.random(n) < xg).astype(int)
        sd = {"losing": -1, "level": 0, "winning": 1}[state]
        for j in range(n):
            rows.append({"score_diff": sd, "minute": int(rng.integers(1, 91)),
                         "xg": xg[j], "is_goal": goals[j], "match_id": j % 300,
                         "distance": 18.0, "opponents_in_cone": 2.0})
    return pd.DataFrame(rows)


def test_pressure_finds_no_conversion_effect_when_there_is_none():
    """Goals drawn from xG: every game state must look calibrated."""
    conv = PR.conversion_by_state(_pressure_frame())
    assert conv["z"].abs().max() < 3.0


def test_pressure_detects_the_selection_difference():
    """Shot quality genuinely differs by state, and must be reported."""
    sel = PR.selection_by_state(_pressure_frame())
    win = float(sel.loc[sel.state == "winning", "xg_per_shot"].iloc[0])
    lose = float(sel.loc[sel.state == "losing", "xg_per_shot"].iloc[0])
    assert win > lose * 1.5


def test_pressure_summary_reports_both_channels():
    s = PR.summarise(_pressure_frame())
    assert "selection_gap_pct" in s and s["selection_gap_pct"] > 0
    # Thirteen buckets tested at once: an uncorrected threshold flags one by
    # chance roughly half the time, so the corrected verdict is the claim.
    assert not s["any_state_significant"]
    assert s["bonferroni_critical_z"] > 1.96


def test_pressure_correction_is_actually_applied():
    """Guard against the correction being silently dropped later."""
    s = PR.summarise(_pressure_frame())
    assert s["n_buckets_tested"] > 5
    assert s["bonferroni_critical_z"] > 2.5


def _run_all() -> int:
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  ERROR {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
