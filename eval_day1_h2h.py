"""The real test: among Round 1 (picks 1-32) WRs drafted the SAME year, does the
model correctly call which of two had the better career more often than just
trusting the earlier pick? Pick-alone already nails the top of the class (prior
check showed identical tier hit-rates to the model overall) -- but pick order is
trivially right there. Round 1 head-to-head, where a fantasy manager actually
has a real decision to make, is the fairer test. Saves held-out LOCO predictions
to disk so future checks don't need to re-fit from scratch."""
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
for c in sorted(set(yr)):
    tr = yr != c; te = yr == c
    def fold_obj(q, _tr=tr):
        return -spear_obj(score(q, X)[_tr], X[T].values[_tr], X.Year.values[_tr])
    rr = differential_evolution(fold_obj, B_POST, seed=1, maxiter=25, popsize=8,
                                polish=True, workers=1, updating="deferred")
    held_pred[te] = score(rr.x, X)[te]
    print(f"  fold {int(c)} done ({time.time()-t0:.0f}s elapsed)", flush=True)
print(f"fit done [{time.time()-t0:.0f}s]\n", flush=True)

X["pred_score"] = held_pred
X[["Player", "Year", "pick", T, "pred_score"]].to_csv("data/_loco_spearman_held.csv", index=False)
print("saved held-out predictions -> data/_loco_spearman_held.csv (reusable for future checks)\n", flush=True)

# ---- Round 1 (pick <= 32) head-to-head ----
r1 = X[X["pick"] <= 32].copy()
print(f"Round 1 WRs in the eval pool: {len(r1)} across {r1.Year.nunique()} classes")
print(r1.groupby("Year").size().to_string())

rows = []
for yy, sub in r1.groupby("Year"):
    sub = sub.reset_index(drop=True)
    for i in range(len(sub)):
        for j in range(i + 1, len(sub)):
            a, b = sub.iloc[i], sub.iloc[j]
            if a[T] == b[T]:
                continue  # exact tie in outcome, no ground truth winner
            true_winner_is_a = a[T] > b[T]
            pick_says_a = a["pick"] < b["pick"]      # earlier pick = pick-alone's pick
            model_says_a = a["pred_score"] > b["pred_score"]
            rows.append(dict(Year=yy, A=a.Player, B=b.Player,
                             pick_diff=abs(a["pick"] - b["pick"]),
                             pick_correct=int(pick_says_a == true_winner_is_a),
                             model_correct=int(model_says_a == true_winner_is_a),
                             model_agrees_pick=int(model_says_a == pick_says_a)))
pairs = pd.DataFrame(rows)
n = len(pairs)
print(f"\ntotal Round 1 same-class pairs (excluding exact-tie outcomes): {n}")
print(f"pick-alone accuracy:  {pairs.pick_correct.mean():.3f}  ({pairs.pick_correct.sum()}/{n})")
print(f"model accuracy:       {pairs.model_correct.mean():.3f}  ({pairs.model_correct.sum()}/{n})")

disagree = pairs[pairs.model_agrees_pick == 0]
print(f"\npairs where model DISAGREES with pick order: {len(disagree)}")
if len(disagree):
    print(f"  pick-alone accuracy on JUST these disagreements: {disagree.pick_correct.mean():.3f}  ({disagree.pick_correct.sum()}/{len(disagree)})")
    print(f"  model accuracy on JUST these disagreements:      {disagree.model_correct.mean():.3f}  ({disagree.model_correct.sum()}/{len(disagree)})")
    print(disagree[["Year", "A", "B", "pick_diff", "pick_correct", "model_correct"]].to_string(index=False))
