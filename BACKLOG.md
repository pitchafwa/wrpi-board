# WRPI — backlog

Ordered roughly by priority within each group. "Test before implement" = build it on
a branch / offline and only ship if the leave-one-class-out CV improves.

## Priority

- **Scheme / pace adjustment for college production** — normalise dominator & raw
  yards by team pass volume / pass-rate-over-expected (CFBD). Removes Air-Raid
  inflation. *Test before implement.* BACKTESTED 2026-09: NEGATIVE (base LOCO-CV
  +0.511; pass-adjusted dominator -0.003; +pass_rate penalty -0.010). Don't ship;
  move to the negatives list below (not yet relabeled there, flagging on the
  2026-12 docs pass).
- **UNCOMMITTED, NEEDS A DECISION: `build_features_v3.py` and `build_outcomes.py`
  have uncommitted local edits** (2026-09-21/22 session) that wire in the
  2013-2014 class extension and the `top35_proj` isotonic recency-credit column.
  Neither was adopted into the actual fit (`fit_wrpi_v2.py` still reads plain
  `top35` / `win3_full`, confirmed unchanged) — but because these two files ARE
  called by the live pipeline (`run_pipeline.sh`), leaving them modified would
  silently add untested 2013-2014 rows to the next real board rescoring. A
  revert (`git checkout -- build_features_v3.py build_outcomes.py`) was
  attempted during this cleanup and blocked by the permission system as a
  destructive action — **needs Tommy to either revert it himself, or explicitly
  decide to keep + finish wiring the recency-credit column** (see "Recency
  credit" below; that part tested well and was recommended to ship).
- **Recency credit for still-developing prospects (isotonic projection)** —
  TESTED, recommended to ship, NOT YET WIRED INTO PRODUCTION. Replaces "exclude
  until 3 full NFL seasons resolved" with an isotonic projection (fit on fully-
  resolved careers: early-career PPG -> eventual true outcome, same method as
  the fantasy-basketball project) so an obvious current hit (e.g. Malik Nabers,
  2 seasons in) counts for something instead of zero. LOCO-CV: by-class Spearman
  ~flat (-0.010), pooled Spearman notably better (+0.078, better cross-class
  score calibration). To actually ship: point `fit_wrpi_v2.py`'s target at
  `top35_proj` and relax its `win3_full==1` gate to include players with >=1
  real season. See DECISIONS.md and `compare_recency_credit.py`.
- **Day 1 / Day 2 head-to-head accuracy — open question, not resolved.** The
  live tiebreaker tool's validated edge over pick-alone is concentrated almost
  entirely in Day 3 (Rounds 4-7); for Day 1 (Round 1) and Day 2 (Rounds 2-3) —
  the ranges Tommy said matter most, in that order — it currently performs
  *worse* than just trusting the pick (see DECISIONS.md table). Options never
  decided between: (a) be upfront in the product that the tiebreaker's value is
  Day-3-concentrated, (b) try to build real Day 1/2 edge (Day 1 sample is thin,
  only 44 pairs — may not be reliably buildable), (c) leave as a documented
  finding and move on. Scripts: `eval_day1_h2h.py`, `eval_h2h_by_day.py`,
  `eval_tiebreaker_by_day.py`.

## Data / model (bigger swings)

- **PFF College** (~$40/mo) — **for BOTH WRPI and RUPI, grab in one pass.**
  - WR: YPRR, contested-catch %, separation, drop rate, PFF grade, slot rate.
    Highest ceiling for real predictive gain; the CFBD PPA proxy is still a top-3
    signal.
  - RB: missed tackles forced / attempt, yards after contact / attempt, elusive
    rating, PFF rushing/receiving grade, YPRR, performance vs stacked boxes.
    PFF's own RB model leans hardest on MTF/att (bottom-15th-pct MTF → 1 of 56
    hit top-12). RUPI currently proxies this with CFBD PPA + YPC only.
  - Plan: one subscription month, pull both position histories, re-fit both
    models, ship only the components whose LOCO-CV improves. Held for cost.
- **Curated "available targets / air yards" opportunity** — the mechanical version
  (Y-1 team targets minus returning-roster players) was BACKTESTED 2026-09 and did
  NOT improve the model (delta -0.001; only `vac_ay` had a weak +0.16 partial vs
  pick). A proper analyst projection (4for4-style) might, but no free historical
  source found. Revisit if a historical dataset surfaces or we replicate the
  methodology with FA/cuts/retirement transactions.
- **Extending the training window to 2013** — BACKTESTED 2026-09-21, NEGATIVE.
  CFBD depth audit found 2013 as the real floor for final-season PPA (CFBD has
  zero PPA data before 2013, confirmed via live API query); box-score features
  usable from ~2008. Built the extension and LOCO-CV'd it: delta -0.001. Don't
  ship. Scripts kept: `build_pool_2013_2014.py`, `compare_2013_extension.py`.
- **NDCG / top-weighted fitting objective** — TESTED 2026-09-21/22, NEGATIVE.
  See DECISIONS.md for the full P-value sweep. Aggressive reweighting overfits
  (too few informative rows per class); gentle reweighting is a wash and
  doesn't improve precision@5 (the actual goal: spotting superstars/stars/solid
  contributors, in that priority order). Current plain Spearman objective is at
  least as good. Scripts: `fit_wrpi_ndcg.py`, `fit_wrpi_ndcg2.py`,
  `fit_wrpi_ndcg_grid.py`, `eval_tiers.py`.
- **Bust-indicator research (early-round RB)** — RESEARCHED 2026-09, findings
  delivered, no model shipped. Strongest signal: low college receiving
  involvement (`rec_share_of_touches`, +0.39 signed corr with draft-capital
  residual) predicts RB bust risk. A standalone bust index overfits at n=58
  mature R1-3 RBs (LOCO precision@5 only ~1.2x lift). Not shipped; revisit once
  2024-2026 classes mature (~90 total by then). A cheap "bust watch" idea
  (flag the ~2 lowest rupi_post-residual-vs-pick per class, ~1.3x lift) was
  proposed but never built — still just an idea. Script: `research_bust.py`.
- **KeepTradeCut as a market-comparison benchmark** — SCOPED, NOT RUN. See
  DECISIONS.md "Data sourcing" for the full state (real per-player history
  found back to 2020, survivorship-bias gap narrower than first feared, and
  Tommy's instruction on how to backfill Ruggs/Reagor if this is resumed).
- **Consensus big board / "beat the board"** — BACKTESTED 2026-09, NEGATIVE.
  ESPN pre-draft board (grade + overall rank, 2015-2021, n=193) as a proxy for
  analyst consensus. Board rank alone (Spearman +0.50) is a weaker anchor than the
  actual draft pick (+0.61); the reach residual `pick - board_rank` has partial
  corr -0.03 vs outcome; adding board rank/grade/reach to the pick-anchored
  residual moves CV by +0.001. Structural, not a data issue — the real draft
  already contains the board plus private team info. Don't ship. Revisit only if a
  true multi-analyst consensus surfaces AND we find a pre-draft (picks-unknown) use
  for it.

## Coverage gaps

- **Small-school / non-FBS players** — CFBD only reliably covers FBS (+ partial
  FCS). Players from D-II / NAIA / small FCS get `has_college = 0` and land in the
  low-confidence bucket: WR examples from the original PSI work, RB examples incl.
  **Austin Ekeler** (Western State, D-II), Chris Brooks, Jeff Wilson. **Action:**
  research a fill source when this item is picked up — candidates to evaluate:
  Sports Reference / Stathead college pages, School-specific stats crawls,
  NCAA D-II/D-III stat archives, `cfbfastR` FCS coverage, Wikipedia infoboxes as a
  last resort. Need per-season rushing/receiving + team totals to compute
  dominator; even partial (career totals only) would beat a blank profile.

## Board features

- **Ceiling comp** — in each expanded card, headline the highest-fantasy-outcome
  historical player the prospect is `sim >= 55` similar to (search ALL mature
  historical players, not just the top-6 neighbour list). Guardrails: need >= 3
  qualifying comps or show "no close comp"; label "star comp" only if the max
  outcome pctl >= ~85. **Pair it with the median outcome pctl of the qualifying
  comps** ("typical outcome of the comps: 61st, n=7") so it's not pure upside.
  ~15 lines in each score_*.py + one render line; both tabs. (Tommy's idea,
  2026-09-02.)
- **My board** — drag-reorder, notes, mark players, saved to browser localStorage.
- **Risers & fallers** — each spring, delta from the previous data scrape
  ("who moved after the combine"). Now buildable (auto-update exists).
- **Dominator trajectory sparkline** in each card (year-by-year college share).
  Low priority.

## RUPI-specific

- **Head-to-head tiebreaker for RB** — logistic-on-feature-diffs for RBs drafted
  within ~20 picks, same as WRPI's tool. If compare mode replaces H2H, this may
  be moot — revisit after compare mode ships.

## Done (recent)

- **Compare mode** — 2026-09-02. Replaced the head-to-head tool: pick 2–4
  rookies → radar (league-wide percentile axes) + side-by-side table with
  best-value highlighting, both tabs. For two WRs drafted within 20 picks it
  still shows the pairwise model lean (old H2H) as a row + note.
- **CFBD data audit (WRPI)** — 2026-09-02. The truncated `cfbd_ppa/usage/
  recruiting.csv` (PPA/usage -43% of rows, recruiting -75%) were RB-critical
  (Barkley + most RBs gone) but **negligible for WRPI**: the `athleteId`-scoped
  joins were mostly intact for WRs; fill rates barely move (final_ppa 98→98%,
  recruit_stars 83→85% on the mature pool), LOCO-apply CV identical to 3dp,
  `wrpi_post` byte-identical. Switched WRPI to `data/cfbd_*_full.csv` anyway
  (strictly more correct, free) — `rebuild_ppa_usage.py` now runs in the shared
  pipeline section for both models. No refit.
- **Auto-update CI** — `update.yml` (self-scheduling) + `refit-review.yml` +
  deploy chain, verified end to end 2026-09-01.
- **RUPI** — model built, renamed from RBPI, RB tab live, similarity comps,
  provisional banner, prospective-UDFA, wired into the pipeline.

- 2025 NFL season added; refit on complete outcomes through 2025
- data audit + fixes (ages, draft picks, dominator artifacts, name-join errors)
- diamond-in-the-rough index + ◆ flag
- star-potential ★ flag (95th pctl)
- low-confidence ⚠ flag
- head-to-head tiebreaker tool + score
- profile similarity / closest comps (body-type weighted)
- mobile card layout
- "How it works" tab with calibration table
- sort by raw WRPI score
