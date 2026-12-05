# WRPI / RUPI — decisions log

Judgment calls and the reasoning behind them, so they don't get re-litigated from
scratch. Newest first within each section. "Tested, not adopted" entries are kept
deliberately — see `BACKLOG.md` for the research scripts that back them up.

## Validation method

- **LOCO-CV (leave-one-draft-class-out), not a random row split, and not a PSI
  habit.** First added during the original PSI-reverse-engineering phase as a
  pre-ship rigor check, then kept for the outcome-based v2 models on its own
  merits: players in the same class share confounds (era, scheme trends,
  scouting-community groupthink) that a random split would leak across
  train/test. It is the only reason any "beats pick alone" claim in this project
  can be trusted.
- **LOCO-CV is a validation *estimate* only — it does not restrict the shipped
  model.** The frozen production parameters are fit on the entire pooled
  dataset, every class, no holdouts. LOCO-CV is a repeated fit-and-score cycle
  used purely to get an honest read on generalization before freezing params.
- **The pick-alone baseline is the standard every change is measured against**,
  reported alongside every LOCO-CV number. A model/feature that doesn't clear it
  doesn't ship, however good it looks in-sample.

## Target metric

- **WR target = best-3-of-first-5 PPR PPG; RB target = best-2-of-first-3.** The
  asymmetry is deliberate: RB fantasy value peaks earlier (~24–25) and cliffs
  harder (~27) than WR's longer runway. Get this window wrong and every
  downstream component fits the wrong thing.
- **2026-09-21: a flat 0 is the wrong pad for a still-developing player's missing
  seasons.** First tried literally zero-padding (e.g. Malik Nabers' unresolved
  3rd season treated as 0 PPG) — rejected on review as unrealistically harsh.
  Then tried a KNN-based conditional percentile pad — workable but ad hoc.
  **Settled on isotonic regression**, matching the method Tommy's fantasy-
  basketball project already uses for the identical problem: fit on fully-
  resolved careers (predictor = early-career PPG, target = eventual true
  outcome), project still-developing players through it, capped at the best
  historical comp (can't extrapolate past the best comp it's ever seen — same
  disclosed limitation as the basketball version). Result column `top35_proj`
  in `build_outcomes.py`. **Tested via LOCO-CV, not yet wired into the shipped
  fit** — see BACKLOG.md "Recency credit."

## Rejected / tested-negative (keep this list — it's as valuable as the model)

- **Extending the training window back to 2013** (CFBD depth audit, 2026-09-21):
  live-queried the CFBD API directly rather than assume — PPA (final-season
  efficiency, one of the model's few non-capital terms) returns **zero rows for
  any year before 2013**, a hard wall, not a conservative choice in our own
  pull scripts. Box-score-derived features (dominator/yards/breakout-age) are
  usable from ~2008 (comparable absolute program coverage to today once you
  account for CFBD adding more small programs over time, not worse coverage).
  Built the 2013-2014 extension and LOCO-CV'd it head to head against the
  current 2015-floor window: **delta -0.001, no improvement** (diluting PPA
  with 44%-filled rows for those two classes offset the extra sample). **Not
  adopted.** Scripts kept on the shelf: `build_pool_2013_2014.py`,
  `compare_2013_extension.py`.
- **NDCG-style top-weighted fitting objective** (2026-09-21/22): tried
  re-tuning the optimizer's objective from plain per-class Spearman to a
  convex, position-discounted gain (reward correctly identifying the true
  top of a class far more than mid-pack ordering), at gain exponents P = 1.5,
  2, 3, 4, 6. Aggressive P (3+) clearly **hurts** every metric, including its
  own target, held out — diagnosed as too sparse a training signal (gain
  concentrates on ~2-3 players per ~35-45-player class, effectively starving
  the optimizer of informative rows). Gentle P (1.5-2) is a wash to slightly
  positive on overall rank correlation but **does not improve precision@5**
  (correctly spotting the actual top 5), which was the real goal. **Not
  adopted** — current plain Spearman objective is at least as good at the
  thing that mattered. Scripts: `fit_wrpi_ndcg.py`, `fit_wrpi_ndcg2.py`,
  `fit_wrpi_ndcg_grid.py`.
- **Does the model actually beat pick-alone at identifying superstars/stars/
  solid contributors?** Built a direct tiered evaluation (superstar >=15 PPG,
  star >=10, solid >=7, in that priority order per Tommy's framing) instead of
  a smooth proxy metric. Finding: the current model's top-3-per-class picks
  caught 15 of 15 real superstars — but **pick-alone does the same, to the
  same precision, at every tier** (real stars mostly get drafted early; you
  don't need a model to tell you that). The model doesn't clearly add value
  over pick order in this framing either. Script: `eval_tiers.py`.
- **Head-to-head accuracy by draft day — an important, still-open finding.**
  Tested the ACTUAL dedicated tiebreaker tool (logistic-on-feature-diffs,
  `fit_tiebreaker.py`, already live in Compare mode for close-pick pairs),
  broken out by Day 1 (Round 1) / Day 2 (Rounds 2-3) / Day 3 (Rounds 4-7),
  LOCO-CV, vs. pick-alone on the same pairs:
  | Day | pairs | tiebreaker acc | pick-alone acc |
  |---|---|---|---|
  | Day 1 | 44 | 52.3% | **75.0%** |
  | Day 2 | 114 | 44.7% (worse than a coin flip) | **61.4%** |
  | Day 3 | 497 | **65.2%** | 44.9% |
  | Overall | 683 | 60.3% | 50.5% |
  The tool's real, validated edge is almost entirely a **Day 3** phenomenon
  (NFL teams scout the top of the draft well; there's more genuine mispricing
  left to exploit lower down). For Day 1 and Day 2 — the ranges Tommy actually
  cares about most, in that order — the tool is **worse than trusting the
  pick**, and worse than a coin flip in Day 2. **Open, unresolved**: should the
  product be upfront that the tiebreaker's value is Day-3-concentrated, or is
  it worth trying to build real Day 1/2 edge (small-sample risk: Day 1 is only
  44 pairs)? See BACKLOG.md. Scripts: `eval_day1_h2h.py`,
  `eval_h2h_by_day.py`, `eval_tiebreaker_by_day.py`.

## Data sourcing

- **KeepTradeCut as a market-comparison benchmark** (like the dynasty-ECR
  "beat the market" test) was scoped but **never actually run to completion**
  — superseded by the recency-credit and NDCG work. The "1QB Historical Data"
  tab of Tommy's community KTC/FantasyCalc tracker
  (https://docs.google.com/spreadsheets/d/1n5aqip8iFCpltO8deiS7q9m3u_dFvKTZpwzfZXVTpgs)
  does carry real per-player daily values back to 2020-09-01 (confirmed by
  opening it directly, not assumed) — a real candidate data source if this is
  picked back up. Known gap: it only tracks currently-relevant players, so a
  **total bust who left the league entirely disappears** (confirmed: Henry
  Ruggs III has zero rows). Cross-referenced against the real 2020-2023
  WR/RB prospect lists: the gap is narrower than it first looked — mostly just
  Ruggs and Jalen Reagor at real (1st-round) significance, plus ~5 moderate
  Day-3 names that were never significant dynasty assets anyway. Tommy's
  instruction if this is resumed: **do not backfill Ruggs/Reagor with a flat
  floor** — assign them an expected value from a pick-based regression instead
  (expected-value-given-pick, not an invented pessimistic number). Raw pull
  saved at `data/ktc_1qb_historical_raw.csv` (not committed — regeneratable).

## Operational

- **Orphaned background Python processes silently slow every later fit.**
  Several `run_in_background` test runs across this session left ~8 stray
  `python.exe` processes competing for CPU, which is the most likely reason an
  early single-fit timing test (591s) looked far slower than later, equivalent
  fits (~230-300s) once the strays were killed. If a background model fit
  seems abnormally slow, check for orphaned processes before assuming the
  machine itself is slow.
- **16 logical cores are available** — independent LOCO-CV/grid tests (e.g. the
  NDCG P-value sweep) can run as genuinely parallel background jobs rather
  than sequentially, at roughly the same wall-clock cost as running one.
