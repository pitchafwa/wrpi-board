"""Follow-up to fit_wrpi_ndcg.py: P=6 NDCG underperformed Spearman on every held-out
metric, incl. its own target -- diagnosed as too-sparse a training signal (gain
concentrates almost all weight on the top ~2-3 players/class out of ~30-45).
Test a gentler exponent (P=2) instead of abandoning the top-weighted idea.
Reuses the already-computed Spearman-fit held-out predictions (cached) so this run
only needs to fit ONE new objective, not re-fit the baseline."""
import warnings; warnings.filterwarnings("ignore")
import time, pickle
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from scipy.optimize import differential_evolution

F = pd.read_csv("data/features_v3.csv"); O = pd.read_csv("data/nfl_outcomes.csv")
g = F.merge(O, on=["Player", "Year"])
g = g[(g.has_college == 1) & g.nfl_entry_age.notna() & (g.win3_full == 1)
      & g.Year.between(2015, 2022)].reset_index(drop=True)
T = "top35"
X = pd.DataFrame({
    "Year": g.Year.values, "Player": g.Player.values, T: g[T].values,
    "alpha":   g.alpha.fillna(0).astype(float).values,
    "nfl_age": g.nfl_entry_age.values,
    "bo_age":  g.breakout_age.fillna(99.0).values,
    "dom":     g.best_dom.clip(0, .6).fillna(g.best_dom.median()).values,
    "ppa":     g.final_ppa.fillna(g.final_ppa.median()).values,
    "expl":    g.explosion_p.fillna(0.5).values,
    "yds":     (g.best_yds.fillna(g.best_yds.median()) / 1000.0).values,
    "pick":    g.pick.clip(1, 300).values,
}).reset_index(drop=True)
yr = X.Year.values

def ramp(x, z, s, c): return np.clip(s * (z - x), 0, c)
def score(p, d):
    v = (p[0] * d["alpha"]
         + ramp(d["nfl_age"], p[1], p[2], p[3])
         + ramp(d["bo_age"],  p[4], p[5], p[6])
         + np.clip(p[7] * d["dom"], 0, p[8])
         + np.clip(p[9] * (d["ppa"] + 0.5), 0, p[10])
         + np.clip(p[11] * d["expl"], 0, p[12])
         + np.clip(p[13] * d["yds"], 0, p[14]))
    return v + np.clip(p[15] * np.power(d["pick"] + p[16], -p[17]), 0, p[18])

B_PRE = [(0, 15), (22, 26), (0, 12), (0, 30), (20, 24), (0, 10), (0, 20),
         (0, 60), (0, 25), (0, 25), (0, 25), (0, 30), (0, 25), (0, 20), (0, 20)]
B_POST = B_PRE + [(1, 4000), (0, 40), (0.2, 1.4), (0, 60)]

def ndcg_1class(pred, outcome, p):
    n = len(pred)
    if n < 2: return np.nan
    rel = pd.Series(outcome).rank(pct=True).values ** p
    order = np.argsort(-pred)
    disc = 1.0 / np.log2(np.arange(2, n + 2))
    dcg = np.sum(rel[order] * disc)
    idcg = np.sum(np.sort(rel)[::-1] * disc)
    return dcg / idcg if idcg > 0 else np.nan
def ndcg_multi(pred, outcome, years, p):
    vals = [ndcg_1class(pred[years == yy], outcome[years == yy], p)
            for yy in sorted(set(years)) if (years == yy).sum() >= 2]
    return float(np.nanmean(vals))
def prec_at(pred, outcome, k):
    n = len(pred); kk = min(k, n)
    return len(set(np.argsort(-pred)[:kk]) & set(np.argsort(-outcome)[:kk])) / kk
def prec_at_multi(pred, outcome, years, k):
    vals = [prec_at(pred[years == yy], outcome[years == yy], k)
            for yy in sorted(set(years)) if (years == yy).sum() >= k]
    return float(np.mean(vals)) if vals else np.nan
def spear_obj(pred, outcome, years):
    vals = [spearmanr(pred[years == yy], outcome[years == yy]).correlation or 0
            for yy in sorted(set(years)) if (years == yy).sum() >= 2]
    return float(np.nanmean(vals))

def fit_loco(obj_fn, tag, maxiter_main=45, popsize_main=10, maxiter_f=25, popsize_f=8):
    t0 = time.time()
    def obj(p): return -obj_fn(score(p, X), X[T].values, yr)
    r = differential_evolution(obj, B_POST, seed=1, maxiter=maxiter_main, popsize=popsize_main,
                               tol=1e-6, mutation=(.5, 1), recombination=.7, polish=True,
                               workers=1, updating="deferred")
    held_pred = np.full(len(X), np.nan)
    for c in sorted(set(yr)):
        tr = yr != c; te = yr == c
        Xtr_y = X.Year.values[tr]
        def fold_obj(q, _tr=tr, _y=Xtr_y):
            return -obj_fn(score(q, X)[_tr], X[T].values[_tr], _y)
        rr = differential_evolution(fold_obj, B_POST, seed=1, maxiter=maxiter_f, popsize=popsize_f,
                                    polish=True, workers=1, updating="deferred")
        held_pred[te] = score(rr.x, X)[te]
        print(f"    [{tag}] fold {int(c)} done ({time.time()-t0:.0f}s elapsed)", flush=True)
    return r.x, held_pred, time.time() - t0

if __name__ == "__main__":
    # Spearman baseline: reuse cache from the P=6 run if present, else refit
    try:
        with open("data/_ndcg_spear_cache.pkl", "rb") as f:
            pred_spear = pickle.load(f)
        print("(reusing cached Spearman-fit held-out predictions)", flush=True)
    except FileNotFoundError:
        _, pred_spear, dt = fit_loco(spear_obj, "SPEARMAN")
        with open("data/_ndcg_spear_cache.pkl", "wb") as f:
            pickle.dump(pred_spear, f)

    print("=== Fitting under NDCG objective, P=2 (gentler than the P=6 test) ===", flush=True)
    p_ndcg2, pred_ndcg2, dt2 = fit_loco(lambda pr, o, yy: ndcg_multi(pr, o, yy, 2.0), "NDCG-P2")

    print("\n" + "=" * 78, flush=True)
    print(f"{'metric (held-out LOCO predictions)':38s} {'Spearman-fit':>13s} {'NDCG P=6':>10s} {'NDCG P=2':>10s}", flush=True)
    p6 = np.load("data/wrpi_ndcg_post_test.npy") if False else None
    # recompute P=6 held-out predictions' metrics aren't cached; just show spear vs P2
    for name, fn in [
        ("NDCG@class (P=2)", lambda pr: ndcg_multi(pr, X[T].values, yr, 2.0)),
        ("NDCG@class (P=6)", lambda pr: ndcg_multi(pr, X[T].values, yr, 6.0)),
        ("Spearman (avg by class)", lambda pr: spear_obj(pr, X[T].values, yr)),
        ("Precision@5", lambda pr: prec_at_multi(pr, X[T].values, yr, 5)),
        ("Precision@10", lambda pr: prec_at_multi(pr, X[T].values, yr, 10)),
        ("Overall Spearman (pooled)", lambda pr: spearmanr(pr, X[T]).correlation),
    ]:
        print(f"{name:38s} {fn(pred_spear):13.3f} {'--':>10s} {fn(pred_ndcg2):10.3f}", flush=True)
    print("=" * 78, flush=True)
    np.save("data/wrpi_ndcg_p2_post_test.npy", p_ndcg2)
