# Review findings — read before submitting the paper

An independent review of this project (peer review of the paper, code audit,
literature scan) found problems that must be fixed before the paper goes
anywhere. The six in the first table were each reproduced a second time on the
project's own data. Everything under "Not yet double-checked" comes from a
single reviewer and still needs confirming.

## Confirmed problems

| Claim in the paper | Problem | What the data actually says |
|---|---|---|
| Pressure does not change conversion (z = −0.04) | Circular. The xG model takes score and clock as inputs (`features.py`, `GAME_STATE_FEATURES`), so it is calibrated within game states by construction. | With a model that cannot see game state: winning teams convert 10.7% above expectation (z = +4.07), losing teams 8.4% below (z = −2.90). The chance-quality gap is 31%, not 50.7%. |
| Better calibrated than StatsBomb | Our model was calibrated on these four leagues; StatsBomb's values were used raw. | Give StatsBomb the same out-of-fold isotonic calibration and its ECE is 0.0036 against our 0.0033. The two are indistinguishable (Brier difference p = 0.056). |
| Freeze-frame model at 5,000 shots beats event-only at 28,000 | One test split, no interval. | Not significant (p = 0.24–0.32 across seeds). The same-size freeze-frame gain of about 0.0029 Brier is solid. |
| Gender transfer within 1.7% | 354 penalties, 241 of them shootout kicks, are in the international test sets although the paper says penalties are held out. | With penalties removed, women→men goes from −1.38% to +0.21% and its calibration slope falls to 0.78. |
| xT grid, creator ratings, goal reconstruction values | The transition matrix is normalised over successful moves only, so the ball is never lost. The reported grid (0.017–0.284) is what you get by stopping at 20 iterations; at 100 the minimum is 0.079. | Normalise by all moves, iterate to convergence, regenerate `chains.parquet`, creator ratings and the site's `goals.json`. |
| Deserved tables | Own goals are not counted, so 127 of 1,516 scorelines (and the "actual points" built on them) are wrong. Marseille and Caen each appear under two names, giving Ligue 1 22 teams. | Use the real scoreline from the match file and group teams by id. |

Also confirmed:

- **Stale numbers in the paper.** Finishing variance ratio 0.9957 (pipeline now
  gives 0.9967), 23 significant players (25), split-half r 0.077 (0.0747),
  Toulouse 61.5 deserved points (61.07).
- **Related work is wrong about Robberechts & Davis (2020).** They did hold
  training size equal ("we always take a random sample of 14,460 shot
  attempts"). Our matched-size cross-league test replicates theirs; it is not a
  new result, and the sentence saying their design confounds data volume has to
  go.
- **A competing release exists.** `github.com/MrGorenkov/xg-freeze-frames`
  (2026) studies freeze-frame gain, calibration and transfer on 77,770
  StatsBomb open-data shots. Cite it and position against it.
- **The finishing test had almost no power.** No player in the corpus has more
  than 219 shots; detecting a +20% finishing edge at 80% power needs about
  1,500. The paper should say this with the numbers.

## Not yet double-checked (single reviewer)

- Site: the StatsBomb logo required by their user agreement is missing; the
  data files are git-ignored, so a deploy from the repo ships an empty site;
  the goal reconstruction sentence prints a blank player name; "defenders in
  the way" counts the goalkeeper; the "Try a shot" text says it is the same
  model that scored all shots, but it is the compact 9-feature one.
- Code: xGOT is fitted and applied in-sample; the freeze-frame ablation
  compares a calibrated model against an uncalibrated one (the fair gain is
  about 0.00287); the SHAP ranking splits distance across four near-duplicate
  features; the data source is not pinned to a StatsBomb commit.
- Literature: newer Bayesian studies with many seasons report real finishing
  skill for top players; several relevant papers are uncited.
- Venue: MLSA proceedings are published by Springer, so the format is probably
  LNCS rather than IEEE. Check the call for papers.

## Suggested order of work

1. Fix the six confirmed problems, regenerate every result, and generate the
   paper's numbers from `reports/` so text and outputs cannot drift.
2. Rewrite the pressure section around the corrected result.
3. Add the unused Barcelona seasons from StatsBomb open data (La Liga 2004/05
   to 2020/21) for a multi-season finishing test.
4. Then the larger upgrades: a set- or graph-based model on raw freeze frames,
   and the World Cup 2022 tracking data to test the freeze-frame gain on
   automatically tracked positions.
