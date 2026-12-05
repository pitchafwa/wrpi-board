"""Does giving recent, still-resolving classes (2023-2025) a conservative floor
credit -- instead of excluding them until fully mature -- help the model when
evaluated on the classes we CAN fully trust? Held-out evaluation folds are
exactly the current shipped set (2015-2022, real top35 outcomes, never touched).
The only change: each fold's TRAINING pool optionally also includes 2023-2025
using top35_proj (zero-padded best-3-of-available) as their label -- those
rows are NEVER held out/scored against, since their own label is a deliberate
underestimate, not a fair test target. Same Spearman objective both conditions,
so this isolates the recency-credit effect from the NDCG question."""
import warnings; warnings.filterwarnings("ignore")
import time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from scipy.optimize import differential_evolution

F = pd.read_csv("data/features_v3.csv"); O = pd.read_csv("data/nfl_outcomes.csv")
g = F.merge(O, on=["Player", "Year"])
g = g[(g.has_college == 1) & g.nfl_entry_age.notna()].reset_index(drop=True)
T = "top35_proj"   # == top35 exactly for any row with >=3 real seasons

def make_X(gg):
    return pd.DataFrame({
        "Year": gg.Year.values, T: gg[T].values,
        "alpha":   gg.alpha.fillna(0).astype(float).values,
        "nfl_age": gg.nfl_entry_age.values,
        "bo_age":  gg.breakout_age.fillna(99.0).values,
        "dom":     gg.best_dom.clip(0, .6).fillna(gg.best_dom.median()).values,
        "ppa":     gg.final_ppa.fillna(gg.final_ppa.median()).values,
        "expl":    gg.explosion_p.fillna(0.5).values,
        "yds":     (gg.best_yds.fillna(gg.best_yds.median()) / 1000.0).values,
        "pick":    gg.pick.clip(1, 300).values,
    }).reset_index(drop=True)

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

mature = g[g.win3_full == 1].copy()
mature = mature[mature.Year.between(2015, 2022)]
extra = g[(g.win3_full == 0) & g.seasons5.ge(1) & g.Year.between(2023, 2025)].copy()
print(f"eval folds (held out, real outcomes): {len(mature)} players, 2015-2022")
print(f"extra recency-credit training rows (2023-2025, floor labels, never held out): {len(extra)}")

X_mature = make_X(mature)
X_extra = make_X(extra)
eval_years = sorted(X_mature.Year.unique())

def run(label, add_extra):
    t0 = time.time()
    Xfull = pd.concat([X_mature, X_extra], ignore_index=True) if add_extra else X_mature
    held_pred = np.full(len(X_mature), np.nan)
    for c in eval_years:
        tr_mask_full = Xfull.Year.values != c   # for mature rows: exclude fold c; extra rows always included (Year in 2023-25, never == c since c<=2022)
        tr = Xfull[tr_mask_full]
        te = X_mature[X_mature.Year.values == c]
        def obj(p): return -(spearmanr(score(p, tr), tr[T]).correlation or 0)
        rr = differential_evolution(obj, B_POST, seed=1, maxiter=45, popsize=10, tol=1e-6,
                                    mutation=(.5, 1), recombination=.7, polish=True,
                                    workers=1, updating="deferred")
        held_pred[X_mature.Year.values == c] = score(rr.x, te)
        print(f"    [{label}] fold {int(c)} done, train n={len(tr)} ({time.time()-t0:.0f}s elapsed)", flush=True)
    cv = spearmanr(held_pred, X_mature[T]).correlation
    by_class = np.mean([spearmanr(held_pred[X_mature.Year.values == c], X_mature[T][X_mature.Year.values == c]).correlation
                        for c in eval_years])
    print(f"{label}: LOCO-CV (pooled) {cv:.3f}   LOCO-CV (avg by class) {by_class:.3f}   [{time.time()-t0:.0f}s]", flush=True)
    return cv, by_class

if __name__ == "__main__":
    cv0, byc0 = run("baseline (2015-2022 only)", add_extra=False)
    cv1, byc1 = run("with 2023-2025 recency-credit rows", add_extra=True)
    print(f"\nDelta LOCO-CV (pooled): {cv1-cv0:+.3f}   Delta (avg by class): {byc1-byc0:+.3f}")
