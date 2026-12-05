"""Direct answer to the actual goal: how well does the model identify superstars
(>=15 PPG), stars (>=10 PPG), and solid contributors (>=7 PPG), in that priority
order -- not a smooth rank-correlation proxy. Fits the current (Spearman) LOCO-CV
approach once, then reports, for each tier: of the REAL tier members, what
percentile within their own class did the model rank them at (did we spot them),
and of the model's own top-K picks per class, what fraction actually hit each
tier (precision) -- both matter, priority order is superstar > star > solid."""
import warnings; warnings.filterwarnings("ignore")
import time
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
print(f"{len(X)} prospects 2015-2022, target={T}", flush=True)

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
TIERS = [("SUPERSTAR", 15), ("STAR", 10), ("SOLID", 7)]

def spear_obj(pred, outcome, years):
    vals = [spearmanr(pred[years == yy], outcome[years == yy]).correlation or 0
            for yy in sorted(set(years)) if (years == yy).sum() >= 2]
    return float(np.nanmean(vals))

t0 = time.time()
def obj(p): return -spear_obj(score(p, X), X[T].values, yr)
r = differential_evolution(obj, B_POST, seed=1, maxiter=45, popsize=10, tol=1e-6,
                           mutation=(.5, 1), recombination=.7, polish=True,
                           workers=1, updating="deferred")
held_pred = np.full(len(X), np.nan)
held_pctl = np.full(len(X), np.nan)   # model's predicted percentile-within-class
for c in sorted(set(yr)):
    tr = yr != c; te = yr == c
    def fold_obj(q, _tr=tr):
        return -spear_obj(score(q, X)[_tr], X[T].values[_tr], X.Year.values[_tr])
    rr = differential_evolution(fold_obj, B_POST, seed=1, maxiter=25, popsize=8,
                                polish=True, workers=1, updating="deferred")
    s_te = score(rr.x, X)[te]
    held_pred[te] = s_te
    held_pctl[te] = pd.Series(s_te).rank(pct=True).values
    print(f"  fold {int(c)} done ({time.time()-t0:.0f}s elapsed)", flush=True)
print(f"fit done [{time.time()-t0:.0f}s]\n", flush=True)

X["pred_pctl"] = held_pctl
X["pred_score"] = held_pred

print("=" * 72)
print("PART 1 -- did we spot the real tier members?")
print("  (avg predicted-percentile-within-class assigned to REAL tier hitters;")
print("   1.00 = always ranked them at the very top of their class)")
for name, thr in TIERS:
    memb = X[X[T] >= thr]
    print(f"  {name:10s} (>= {thr} PPG, n={len(memb):3d}):  "
          f"avg predicted pctl = {memb.pred_pctl.mean():.3f}   "
          f"median = {memb.pred_pctl.median():.3f}   "
          f"# ranked in own class's top-3 = {(memb.groupby('Year').pred_score.rank(ascending=False) <= 3).sum()}/{len(memb)}")

print()
print("PART 2 -- of the model's own top picks per class, how many actually hit each tier?")
for k in (2, 3, 5, 8):
    top = X[X.groupby("Year").pred_score.rank(ascending=False) <= k]
    print(f"  model's top-{k}/class (n={len(top)}):  "
          + "  ".join(f"{name} {100*(top[T]>=thr).mean():4.1f}%" for name, thr in TIERS))
print("=" * 72)
