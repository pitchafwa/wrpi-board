# WRPI + RUPI — dynasty WR/RB prospect models

**Board:** https://pitchafwa.github.io/wrpi-board/ (WR and RB tabs)

Two sibling additive models — **WRPI** (Wide Receiver Prospect Indicator) and
**RUPI** (RUnning-back Prospect Indicator) — scoring NFL draft prospects for
dynasty fantasy value. Both are fit directly to actual fantasy outcomes (not to
mimic any third-party rating), separately for pre-draft and post-draft, and
validated by leave-one-draft-class-out cross-validation against a draft-pick-
alone baseline. See `DECISIONS.md` for the full methodology reasoning and the
tested-negative list; `BACKLOG.md` for open work.

## What it does

Each prospect gets a raw additive score from a handful of components (college
dominator/production share, final-season CFBD PPA efficiency, athletic
explosion, breakout age, NFL entry age, alpha-WR flag) plus — for the post-draft
score only — a saturating draft-capital curve on pick number. The raw score is
converted to a percentile against a frozen reference class. Star (90th/95th
pctl) and Diamond (late-round/UDFA hidden-gem, separate regularized model)
flags, profile-similarity comps, and a low-confidence flag for data-starved
prospects all layer on top. Pre-draft and post-draft are genuinely independent
fits (not pre-draft-plus-an-add-on), so they can and do diverge.

**Validated status (see DECISIONS.md for the honest caveats):** post-draft
WRPI roughly ties draft-pick-alone on overall rank correlation; its real,
reproducible edge is a head-to-head/compare-mode tiebreaker for closely-drafted
players — and even that edge is concentrated in Day 3 (Rounds 4-7), not Day 1/2.
Post-draft RUPI clears pick-alone on overall rank correlation (0.714 vs 0.682).

## Repo layout (current, v2 — not the file names in old comments)

```
WR pipeline (repo root):
  build_pool.py              assemble current (not-yet-mature) WR prospect pool
  build_cfbd.py / build_cfbd_extra{,2}.py   pull CollegeFootballData feeds
  rebuild_ppa_usage.py       rebuild clean PPA/usage/recruiting from raw JSON
                              (fixes a historical truncation bug -- see DECISIONS.md)
  build_features_v3.py       featurize every WR prospect -> data/features_v3.csv
  build_outcomes.py          actual fantasy outcomes -> data/nfl_outcomes.csv
  fit_wrpi_v2.py             fit pre/post-draft params (LOCO-CV reported) -- only
                              run deliberately, not part of the daily pipeline
  wrpi_score_v2.py           frozen scoring functions (single source of truth)
  score_v2.py                featurize + score + write dashboard/scores.json
  fit_diamond.py             fit the late-round "diamond" hidden-gem flag
  fit_tiebreaker.py          fit the head-to-head/compare-mode tiebreaker
  data/wrpi_v2_params_{pre,post}.json   frozen fitted parameters
  data/wrpi_diamond.json, data/wrpi_tiebreaker.json   frozen auxiliary models

RB pipeline (rupi/ subdir, same shape):
  rupi/build_features_rb2.py, build_features_rb_udfa.py,
  rupi/build_features_rb_projected_udfa.py, combine_pool.py, build_outcomes_rb.py
  rupi/score_rupi.py, rupi/rupi_score_v1.py, rupi/fit_rupi.py, fit_diamond_rupi.py
  rupi/data/rupi_v1_params_{pre,post}.json, rupi_diamond.json

dashboard/        the live static board (index.html, scores.json, rupi_scores.json)
data/draft_dates.json   real draft dates, drives the provisional-class banner
run_pipeline.sh         the full daily pipeline (both models), see below
should_run.py           self-scheduling gate (weekly/daily/monthly cadence)
```

Research/one-off scripts (build_pool_2013_2014.py, compare_2013_extension.py,
fit_wrpi_ndcg*.py, eval_*.py, compare_recency_credit.py, research_bust.py,
build_cfbd_team.py) are kept on the shelf, not part of the pipeline — see
BACKLOG.md and DECISIONS.md for what each tested and why it wasn't adopted.

## Where PSI-reverse-engineering/ fits

`../PSI-reverse-engineering/` is the **original dev/audit-trail directory**
from before this repo existed — where WRPI started life literally
reverse-engineering a third-party "Prospect Success Indicator" metric
(percentile-only data, no published weights). That phase is historical only:
the shipped v2 models are fit directly to real fantasy outcomes, not to
reproduce PSI. Nothing there is read by the live pipeline; it's kept for
history/audit purposes (`PROGRESS.md` there has the original narrative).
RUPI's own research notes (`RESEARCH.md`, `MODEL.md`) also started there before
being canonicalized into this repo's `rupi/`.

## Running locally

```bash
export CFBD_KEY=...        # free: https://collegefootballdata.com/key
bash run_pipeline.sh       # full WR + RB pipeline, both models, frozen params
python -m http.server -d dashboard 4177   # open http://localhost:4177
```

To refit parameters (rare, deliberate — not part of the normal pipeline):
`python fit_wrpi_v2.py` (WR) / `python rupi/fit_rupi.py` (RB), then compare the
new fit's LOCO-CV against the frozen one before replacing
`data/wrpi_v2_params_*.json` / `rupi/data/rupi_v1_params_*.json`.

## Auto-update

`.github/workflows/update.yml` — one daily cron, self-scheduling via
`should_run.py` off `data/draft_dates.json`: weekly from Jan 1 to draft day,
daily for the 10 days around the actual draft, monthly otherwise. Runs
`run_pipeline.sh`, rescoring both boards with the **frozen** params, and
commits the board JSON + a couple of summary CSVs. `.github/workflows/
refit-review.yml` is a separate, rarer, human-reviewed annual event (Aug 20
cron) that refits and opens a draft PR comparing frozen vs. refit — never
auto-deployed.

## Caveats

- No PFF-grade route-running/separation/YPRR/missed-tackles-forced input for
  either model yet — biggest single lever not yet pulled (cost-gated, see
  BACKLOG.md).
- ~40 Division II / NAIA / small-FCS prospects a year fall out of CFBD
  entirely and are flagged low-confidence, not scored normally.
- See DECISIONS.md's "Rejected / tested-negative" section before re-proposing
  an idea — several plausible-sounding ones (scheme/pace adjustment, consensus
  big board, extending the training window, a top-weighted fitting objective)
  were already built and backtested negative.

Data: [nflverse](https://github.com/nflverse/nflverse-data) ·
[array-carpenter/nfl-draft-data](https://github.com/array-carpenter/nfl-draft-data) ·
[CollegeFootballData](https://collegefootballdata.com)
