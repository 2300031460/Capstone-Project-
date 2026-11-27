# xg-lab

Expected goals modelling on StatsBomb open data, built so the statistics hold
up rather than just the demo.

**79,083 shots · 3,043,560 actions · 3,105 matches · 22 competitions · 35 tests**

Football produces roughly 2.7 goals a match, so the scoreline is a small and
noisy sample of how a team actually played. This project estimates the
probability that each shot becomes a goal, values the possessions that create
those shots, and aggregates both into team, player, creator, goalkeeper and
match-level measures that do not depend on whether the ball happened to go in.

---

## The central question

**What actually improves an expected goals model — better features, or more
data? And do the player metrics built on top of it survive either?**

Answering that needs three things most xG projects skip: uncertainty on every
comparison, an experiment that separates domain from data volume, and the
discipline to report the results that came out negative.

---

## Headline results

### Richer data beats more data, decisively

| Training shots | Event data only | With freeze frames | Gap |
|---:|---:|---:|---:|
| 2,000 | 0.07686 | 0.07428 | 0.00258 |
| 5,000 | 0.07644 | **0.07282** | 0.00363 |
| 10,000 | 0.07505 | 0.07203 | 0.00302 |
| 20,000 | 0.07382 | 0.07098 | 0.00283 |
| 28,000 | **0.07358** | 0.07060 | 0.00298 |

Event-only data with **28,000** shots is beaten by freeze-frame data with
**5,000**. A 5.6× data advantage does not close the feature gap, and the two
curves never converge across the range tested.

The freeze-frame gain is real, not noise: paired clustered bootstrap gives
a Brier difference of **−0.00292 [−0.00337, −0.00241], p < 0.001**.

For anyone choosing between another season of event data and richer data on
the season they have, the richer data wins on this evidence.

### The model matches a commercial one, and is better calibrated

| Model | Brier | 95% CI | ECE | Cal. slope | AUC |
|---|---:|---|---:|---:|---:|
| baseline (distance + angle) | 0.07827 | [0.0765, 0.0800] | 0.0111 | 1.000 | 0.7491 |
| event data only | 0.07333 | [0.0716, 0.0751] | 0.0048 | 0.925 | 0.7901 |
| logistic regression | 0.07035 | [0.0687, 0.0721] | 0.0045 | 0.987 | 0.8141 |
| **xgboost + isotonic** | **0.07041** | [0.0687, 0.0721] | **0.0033** | **1.029** | 0.8125 |
| _StatsBomb xG (reference)_ | _0.06993_ | _[0.0683, 0.0716]_ | _0.0097_ | _1.031_ | _0.8155_ |

StatsBomb keeps a small Brier advantage that is only just detectable
(**+0.00048 [+0.00001, +0.00093], p = 0.046**). This model is meaningfully
better calibrated — ECE 0.0033 against 0.0097 — and predicts 3,574 goals
against 3,569 actual, where StatsBomb's values sum to 3,433 and undershoot the
real total by 3.8%. For anything that aggregates xG into match or season
totals, calibration is the property that matters.

Results are stable: across 5 seeds, Brier standard deviation is **0.00003**.

### xG transfers almost everywhere, including across genders

With training-set size held constant at 5,000 shots per side, the penalty for
training outside the target league is **−0.00004 Brier (−0.05%)** — nothing.
The naive comparison suggested out-of-league training was *better*, but that
was confounded by three times the data. Equalise the data and the domain
effect vanishes entirely.

The gender comparison required fixing a confound first. The men's club corpus
is 2015/16 and the women's corpus is 2018–2025, so a direct comparison mixes
gender with a three-to-nine-year gap in tactics and data collection.
Restricting both sides to **international tournaments over an overlapping
period** holds era and competition type fixed:

| Transfer | Brier penalty | Cal. slope |
|---|---:|---:|
| men's international → women's international | +1.69% | 1.055 |
| women's international → men's international | −1.38% | 0.869 |

Both small. An xG model learns football, not a league and not a gender.

### Pressure changes shot selection, not conversion

A chance in the 89th minute a goal down is widely assumed to be harder to
convert. It is not.

| Game state | Shots | Expected goals | Actual | z |
|---|---:|---:|---:|---:|
| losing, 80th minute or later | 2,444 | 201.5 | 201 | **−0.04** |
| everything else | 35,044 | 3,372.5 | 3,368 | −0.09 |

Across all 13 game-state buckets the largest |z| is **1.41**, significant
under neither a raw nor a Bonferroni-corrected threshold.

What *does* change is which shots teams take:

| Game state | xG per shot |
|---|---:|
| winning | **0.1238** |
| level | 0.0888 |
| losing | **0.0821** |

Teams that are winning take chances worth **50.7% more** than teams chasing a
game. This is why no pressure term is added to the model: there is nothing
left for it to explain.

### There is no measurable finishing skill

Across 426 players with 30+ non-penalty shots, the spread in goals-minus-xG is
**99.6%** of what pure binomial chance alone would produce. Estimated
population skill variance is zero, split-half reliability is r = 0.077, and
**0 of 426 players** survive a Benjamini-Hochberg or Bonferroni correction —
not Suárez, not Bale, not Agüero, in the season Suárez won the Pichichi. The
5.4% that look significant uncorrected is almost exactly the 5.0% chance
predicts. This replicates [Davis and Robberechts (2024)](https://arxiv.org/pdf/2401.09940).

### Two things that did not work, reported anyway

**Gradient boosting does not beat logistic regression here.** Difference
−0.00006 [−0.00039, +0.00030], **p = 0.788**. With the interaction terms
engineered in, the problem is close to linear in the log-odds.

**Splitting by shot type makes things worse.** Separate models for headers,
free kicks and open-play footed shots score **+0.00039 [+0.00014, +0.00067],
p < 0.001** — significantly worse than one unified model. The 1,749 free kicks
are too few to support their own model, and the unified model benefits from
sharing structure across shot types.

---

## Beyond the shot: possession chains

3,043,560 SPADL actions across 294,305 possessions, converted with
`socceraction` and valued with an Expected Threat grid fitted on this corpus.

The grid validates cleanly — possessions in the top threat decile end in a
goal **6.7%** of the time against **0.28%** in the bottom.

Every goal can be decomposed action by action:

```
   #  action       player                         added  danger
   1  goalkick     Claudio Bravo                +0.0000
   2  pass         Gerard Piqué                 +0.0039
   4  pass         Javier Mascherano            +0.0037  #
   6  pass         Jordi Alba                   +0.0094  ###
   9  dribble      Neymar                       +0.0689  #################
  12  cross        Neymar                       +0.1685  ##############################
  13  shot         Ivan Rakitić                 +0.0000  ##############################
```

Largest single increase in scoring probability: Neymar's cross (+0.1685).
Stated as the largest *measured* increase in threat, never as a causal claim
about what caused the goal.

Creator ratings are reported three ways, because they rank different players
and only one of them means chance creation:

- **Volume** (raw xT) — rewards ball-playing centre-backs making thousands of
  safe progressive passes. Fàbregas, Blind, Mascherano, Bonucci.
- **Efficiency** (xT per 100 actions) — Montero, Konoplyanka.
- **Chance creation** (xT from actions ending in the final third) — Messi,
  Neymar, Vázquez, Boudebouz, Özil, Fàbregas, Hamšík, Di María.

---

## Why the usual metrics are missing

Precision, recall and F-score are not reported, because xG is a probability
forecast rather than a classification.

Only **1.8%** of shots receive an xG above 0.5. Thresholding there labels
almost every shot "no goal" and produces 91.2% accuracy with an F1 of 0.223 —
numbers that describe the threshold, not the model. `evaluate.py` computes
them anyway, purely to document the failure.

What is used instead: **Brier score** and **log loss** as headline numbers, a
**calibration curve** as the headline chart, **ECE** and **calibration
slope/intercept** for probability quality, **Brier skill score** against the
base rate, and AUC as a secondary ranking check.

---

## Method decisions

Each of these changes the numbers, and each is enforced in code:

- **Grouped splits.** All folds are `GroupKFold` on `match_id`. A random row
  split leaks and inflates every score.
- **Clustered bootstrap.** Uncertainty is estimated by resampling whole
  matches, not individual shots. Ignoring the clustering understates the
  spread by around 30% — there is a test that proves it.
- **Paired comparisons.** Both models are scored on identical resamples, so
  the shared difficulty of each replicate cancels. Overlapping marginal
  intervals do not imply a non-significant difference.
- **Multiple-comparison correction.** Applied to player ratings (426 tests)
  *and* to the game-state analysis (13 tests). Testing many buckets at 5%
  guarantees false positives.
- **Penalties held out.** Modelled separately at their measured conversion
  rate of **0.750** (n = 400).
- **No resampling.** SMOTE and class weighting distort predicted
  probabilities, and calibration is the primary metric.
- **Missing data stays missing.** XGBoost routes NaN natively, so a shot with
  no freeze frame is never imputed a defender count that was not observed.
- **Hyperparameters fixed a priori.** No tuning was performed against any
  evaluation set. The values in `models.py` were chosen once from published
  defaults and never adjusted in response to a result.
- **Exact match simulation.** Outcome probabilities come from convolving the
  per-shot Poisson-binomial, not Monte Carlo.

---

## What it produces

- **Shot-level xG** with SHAP explanations for any individual shot
- **Post-shot xG (xGOT)** splitting chance quality from shot execution
- **Goalkeeper shot-stopping**, attributed to the keeper identified from the
  freeze frame. Keylor Navas leads 2015/16 at +8.6 goals prevented
- **Expected Threat**, creator ratings, and action-by-action goal reconstruction
- **Match outcome probabilities** and deserved points, computed exactly
- **Deserved league tables** — Toulouse finished 17th on 39 points; their
  chances were worth 61.5, which would have placed them 3rd
- **Transfer analysis** across leagues, competitions and genders
- **Bootstrap confidence intervals** on every headline comparison

---

## Quick start

```bash
pip install -r requirements.txt
```

```bash
python scripts/01_ingest.py         # 3,105 matches of shots (~6 min)
python scripts/02_train.py          # train and evaluate all models (~1 min)
python scripts/03_analysis.py       # xGOT, keepers, tables, transfer (~2 min)
python scripts/04_figures.py        # core figures and SHAP
python scripts/05_export.py         # browser model + static JSON
python scripts/06_chains.py         # possession chains and xT (~4 min)
python scripts/07_rigour.py         # bootstrap CIs, seeds, specialists (~4 min)
python scripts/08_experiments.py    # pressure, transfer, learning curve (~2 min)
python scripts/09_figures_paper.py  # paper figures
python scripts/10_export_web.py     # assets for the website
```

```bash
python scripts/10_export_web.py     # web assets
cd frontend && npm install && npm run dev
```

```bash
python tests/test_xglab.py
```

---

## Layout

```
src/xglab/
  config.py      paths and the competition splits that define the experiments
  ingest.py      StatsBomb download, shot extraction, score-state timeline
  features.py    geometry, freeze-frame pressure, goalkeeper, game state
  models.py      baseline / logreg / xgboost / lightgbm / isotonic-calibrated
  evaluate.py    Brier, log loss, ECE, calibration slope, skill score
  bootstrap.py   clustered and paired bootstrap, seed stability
  simulate.py    exact Poisson-binomial match outcomes and deserved tables
  players.py     empirical-Bayes finishing, reliability, FDR correction
  xgot.py        post-shot xG and goalkeeper shot-stopping
  chains.py      SPADL conversion and Expected Threat
  pressure.py    game state: conversion versus selection
  transfer.py    cross-league, cross-domain, matched-size, learning curve
  explain.py     SHAP, global and per-shot
scripts/         ten pipeline stages, in order
frontend/        React + Vite site; the model runs client-side
paper/           LaTeX manuscript, Overleaf-ready
tests/           35 tests, no framework required
reports/         CSVs, metrics.json, findings.json, figures/
```

---

## Deployment

The season is over, so nothing needs computing on request. The front end is
React + Vite, built to static files: `10_export_web.py` precomputes every
table, match and shot map to JSON, and a 9-feature model ships as a **120 KB**
flat tree dump that scores shots directly in the browser. No server, no
database, and the whole bundle is **69 KB gzipped** plus data.

Only the 3.5 MB shot table is large, and it is fetched lazily the first time
the match explorer is opened — first paint costs under 630 KB.

ONNX was the obvious route and is deliberately not used: onnxruntime-web costs
around 10 MB of WebAssembly to evaluate a few hundred shallow trees, and the
xgboost converter crashed the interpreter outright. Walking the trees is about
forty lines of JavaScript. The export is verified against scikit-learn to
2.3e-07 and the script **refuses to write a model that disagrees** — a check
that caught a real float32 threshold bug before it shipped.

The compact model gives up almost nothing: Brier 0.07092 against 0.07041.

---

## Environment

`requirements.txt` pins exact versions. Two constraints are load-bearing:

- **xgboost ≥ 2.0** — scikit-learn 1.7 detects estimator type via
  `__sklearn_tags__`, which xgboost 1.x does not implement. With xgboost 1.x,
  `CalibratedClassifierCV` fails to recognise the model as a classifier and
  the calibrated pipeline raises at fit time.
- **multimethod < 2.0** — socceraction pulls in pandera, which breaks against
  multimethod 2.x with an `ImportError` on `overload`.

`soccer_xg` is **not** used as a benchmark: it pins a scikit-learn release with
no Python 3.10 wheels and fails to build from source, and installing it would
require downgrading scikit-learn and breaking the pipeline. The event-data-only
ablation occupies the same information position and is reported in its place,
alongside StatsBomb's production model as an external commercial reference.

---

## Data and licence

Code is MIT. The data is not.

Match data comes from
[StatsBomb open data](https://github.com/statsbomb/open-data) under the
StatsBomb Public Data User Agreement, which **requires attribution and their
logo** and **restricts commercial use**. No StatsBomb data is redistributed
here — `01_ingest.py` downloads it directly at run time.

**Anyone deploying this publicly must read that agreement first and carry the
attribution in the footer.**

---

## Limitations

- The club corpus is a **single season** (2015/16). League effects cannot be
  fully separated from season-specific effects.
- The men's club and women's corpora do not overlap in time, which is why the
  gender comparison is restricted to international football.
- Some competitions in StatsBomb's open data have **incomplete match coverage**
  (Marseille 27 matches, Caen 29), so their season totals are not comparable
  to teams with a full 38.
- Event data does not capture off-ball movement or pre-shot build-up beyond
  what the freeze frame records at the instant of the shot.
- Expected Threat is a grid model and ignores who is on the ball and where the
  defenders are; it values locations, not situations.

---

## References

1. Eggels, van Elk & Pechenizkiy (2016). *Explaining Soccer Match Outcomes with Goal Scoring Opportunities Predictive Analytics.* MLSA. [PDF](https://ceur-ws.org/Vol-1842/paper_07.pdf)
2. Lucey et al. (2014). *Quality vs Quantity: Improved Shot Prediction using Strategic Features from Spatiotemporal Data.* MIT Sloan.
3. Anzer & Bauer (2021). *A Goal Scoring Probability Model for Shots Based on Synchronized Positional and Event Data.* [Frontiers](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2021.624475/full)
4. Robberechts & Davis (2020). *How Data Availability Affects the Ability to Learn Good xG Models.* [Springer](https://link.springer.com/chapter/10.1007/978-3-030-64912-8_2)
5. Mead, O'Hare & McMenemy (2023). *Expected goals in football.* [PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0282295)
6. Çavuş & Biecek (2022). *Explainable expected goal models.* [arXiv](https://arxiv.org/pdf/2206.07212)
7. Davis & Robberechts (2024). *Biases in Expected Goals Models Confound Finishing Ability.* [arXiv](https://arxiv.org/pdf/2401.09940)
8. Decroos et al. (2019). *Actions Speak Louder than Goals.* KDD. [arXiv](https://arxiv.org/pdf/1802.07127)
9. Pappalardo et al. (2019). *A public data set of spatio-temporal match events.* [Sci Data](https://www.nature.com/articles/s41597-019-0247-7)
10. Bassek et al. (2025). *An integrated dataset of spatiotemporal and event data.* [Sci Data](https://www.nature.com/articles/s41597-025-04505-y)

Data © StatsBomb.
"# Capstone-Project-" 
