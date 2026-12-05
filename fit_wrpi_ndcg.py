"""A/B test: refit WRPI POST-DRAFT under an NDCG-style, top-weighted objective
instead of plain Spearman, and compare the two under IDENTICAL held-out LOCO-CV
folds using several metrics (so the tradeoff is visible, not asserted).

Design (per the 2026-09-21 methodology discussion):
  - relevance/gain for a player = (within-class percentile rank of actual outcome)^P
    P>1 makes gain convex -- the gap between 90th and 95th percentile pays off far
    more than the gap between 20th and 60th, which is the whole point. P is a
    tunable knob; documented default P=6 (see GAIN_P below for the sensitivity it
    implies: 60th->95th percentile raises gain ~15x, 20th->60th raises it ~730x in
    RELATIVE terms but both are tiny in ABSOLUTE terms, so the optimizer barely
    spends effort discriminating the bottom of the class).
  - discount for a position in the MODEL's predicted order = 1/log2(rank+1),
    standard NDCG position discount -- so getting the predicted top of the list
    right matters far more than getting the predicted middle/bottom right.
  - NDCG computed per class (=per draft year, the natural "query" unit), then
    averaged across classes -- this is exactly the LOCO-CV grouping already in
    use, not a departure from it (see prior discussion: per-class CV is a
    leakage-prevention necessity, orthogonal to the objective).
Both models share the exact same additive-component architecture/bounds as the
shipped WRPI v2 post-draft score -- only the fitting objective differs.
"""
import warnings; warnings.filterwarnings("ignore")
import time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from scipy.optimize import differential_evolution

GAIN_P = 6.0

F = pd.read_csv("data/features_v3.csv"); O = pd.read_csv("data/nfl_outcomes.csv")
g = F.merge(O, on=["Player", "Year"])
g = g[(g.has_college == 1) & g.nfl_entry_age.notna() & (g.win3_full == 1)
      & g.Year.between(2015, 2022)].reset_index(drop=True)   # current shipped window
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
print(f"{len(X)} prospects 2015-2022, target = {T}, GAIN_P = {GAIN_P}\n", flush=True)

# ---- score function: identical architecture to shipped WRPI v2 post-draft ----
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

# ---- metrics ----
def ndcg_1class(pred, outcome, p=GAIN_P):
    n = len(pred)
    if n < 2: return np.nan
    rel = pd.Series(outcome).rank(pct=True).values ** p
    order = np.argsort(-pred)
    disc = 1.0 / np.log2(np.arange(2, n + 2))
    dcg = np.sum(rel[order] * disc)
    idcg = np.sum(np.sort(rel)[::-1] * disc)
    return dcg / idcg if idcg > 0 else np.nan

def ndcg_multi(pred, outcome, years, p=GAIN_P):
    vals = []
    for yy in sorted(set(years)):
        m = years == yy
        if m.sum() >= 2:
            vals.append(ndcg_1class(pred[m], outcome[m], p))
    return float(np.nanmean(vals))

def prec_at(pred, outcome, k):
    """of the model's top-k by predicted score, what fraction are also in the
    ACTUAL top-k by outcome (within that same class)?"""
    n = len(pred)
    kk = min(k, n)
    pred_top = set(np.argsort(-pred)[:kk])
    true_top = set(np.argsort(-outcome)[:kk])
    return len(pred_top & true_top) / kk

def prec_at_multi(pred, outcome, years, k):
    vals = []
    for yy in sorted(set(years)):
        m = years == yy
        if m.sum() >= k:
            vals.append(prec_at(pred[m], outcome[m], k))
    return float(np.mean(vals)) if vals else np.nan

# ---- fit + LOCO-CV under a given objective ----
def fit_loco(objective_name, obj_fn, maxiter_main=45, popsize_main=10, maxiter_f=25, popsize_f=8):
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
        print(f"    [{objective_name}] fold {int(c)} done ({time.time()-t0:.0f}s elapsed)", flush=True)
    dt = time.time() - t0
    return r.x, held_pred, dt

if __name__ == "__main__":
    print("=== Fitting under SPEARMAN objective (current shipped approach) ===", flush=True)
    def spear_obj(pred, outcome, years):
        vals = []
        for yy in sorted(set(years)):
            m = years == yy
            if m.sum() >= 2:
                vals.append(spearmanr(pred[m], outcome[m]).correlation or 0)
        return float(np.nanmean(vals))
    p_spear, pred_spear, dt_spear = fit_loco("SPEARMAN", spear_obj)

    print("\n=== Fitting under NDCG objective (top-weighted, convex gain) ===", flush=True)
    ndcg_obj = lambda pred, outcome, years: ndcg_multi(pred, outcome, years, GAIN_P)
    p_ndcg, pred_ndcg, dt_ndcg = fit_loco("NDCG", ndcg_obj)

    print("\n" + "=" * 70, flush=True)
    print(f"{'metric (all on held-out LOCO predictions)':42s} {'Spearman-fit':>14s} {'NDCG-fit':>14s}", flush=True)
    for name, fn in [
        ("NDCG@class (P=%.0f)" % GAIN_P, lambda pr: ndcg_multi(pr, X[T].values, yr, GAIN_P)),
        ("Spearman (avg by class)", lambda pr: spear_obj(pr, X[T].values, yr)),
        ("Precision@5", lambda pr: prec_at_multi(pr, X[T].values, yr, 5)),
        ("Precision@10", lambda pr: prec_at_multi(pr, X[T].values, yr, 10)),
        ("Overall Spearman (pooled)", lambda pr: spearmanr(pr, X[T]).correlation),
    ]:
        print(f"{name:42s} {fn(pred_spear):14.3f} {fn(pred_ndcg):14.3f}", flush=True)
    print("=" * 70, flush=True)
    print(f"fit time: Spearman {dt_spear:.0f}s  NDCG {dt_ndcg:.0f}s", flush=True)

    # which players move in/out of the held-out predicted top-5 per class?
    print("\nPer-class held-out top-5 (predicted), Spearman-fit vs NDCG-fit:", flush=True)
    for yy in sorted(set(yr)):
        m = yr == yy
        sub = X[m].copy()
        sub["s_spear"] = pred_spear[m]; sub["s_ndcg"] = pred_ndcg[m]
        top_s = set(sub.sort_values("s_spear", ascending=False).head(5).Player)
        top_n = set(sub.sort_values("s_ndcg", ascending=False).head(5).Player)
        if top_s != top_n:
            print(f"  {yy}: Spearman-only={top_s-top_n}  NDCG-only={top_n-top_s}", flush=True)

    np.save("data/wrpi_ndcg_post_test.npy", p_ndcg)
