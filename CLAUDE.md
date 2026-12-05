# WRPI + RUPI (dynasty WR/RB prospect models)

Two additive models scoring NFL draft prospects for dynasty fantasy value: WRPI (wide receivers, repo root) and RUPI (running backs, `rupi/`). Live board: https://pitchafwa.github.io/wrpi-board/ (WR and RB tabs).

**Read first:** `README.md`, `DECISIONS.md` (methodology, tested-negative list; don't re-litigate) and `BACKLOG.md` (approve one at a time).

- `../PSI-reverse-engineering/` is the original dev/audit-trail folder (history only; nothing there feeds the live pipeline). Its own `BACKLOG.md` holds older PSI-era ideas.
- Parameters are frozen; refitting is rare and deliberate (compare LOCO-CV against the frozen fit before replacing).
- Long model fits: don't promise finish times (past estimates ran 4x+ short); space out check-ins.
- Uncommitted on purpose: `build_features_v3.py` and `build_outcomes.py` hold tested-but-unused edits waiting on Tommy's decision (first item in `BACKLOG.md`). Don't commit or revert them unasked.
- Local: `bash run_pipeline.sh` (needs `CFBD_KEY`), preview `dashboard/` on port 4177.
- Repo: private `pitchafwa/wrpi-board`.
