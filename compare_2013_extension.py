"""A/B test: does extending the WR training window back to 2013 (vs the current
2015 floor) improve LOCO-CV? Same fit code/settings as fit_wrpi_v2.py, run twice
-- once restricted to Year>=2015 (current shipped window), once on the full
Year>=2013 pool -- under IDENTICAL current features/outcomes so the only
variable is the extra two classes. POST-DRAFT only (the headline metric)."""
import warnings; warnings.filterwarnings("ignore")
import time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from scipy.optimize import differential_evolution

F = pd.read_csv("data/features_v3.csv"); O = pd.read_csv("data/nfl_outcomes.csv")
g = F.merge(O, on=["Player", "Year"])
g = g[(g.has_college == 1) & g.nfl_entry_age.notna() & (g.win3_full == 1)].reset_index(drop=True)
T = "top35"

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

def run(label, gg):
    X = make_X(gg)
    yr = X.Year.values
    n = len(X)
    pk = -spearmanr(X.pick, X[T]).correlation
    t0 = time.time()
    # reduced DE settings -- this is a directional A/B diagnostic, not the final
    # frozen fit (which will redo this at full precision if the direction holds)
    def obj(p): return -(spearmanr(score(p, X), X[T]).correlation or 0)
    r = differential_evolution(obj, B_POST, seed=1, maxiter=45, popsize=10, tol=1e-6,
                               mutation=(.5, 1), recombination=.7, polish=True,
                               workers=1, updating="deferred")
    outs = []
    for c in sorted(set(yr)):
        tr = X[yr != c]
        rr = differential_evolution(lambda q: -(spearmanr(score(q, tr), tr[T]).correlation or 0),
                                    B_POST, seed=1, maxiter=25, popsize=8, polish=True,
                                    workers=1, updating="deferred")
        te = X[yr == c]
        outs.append(spearmanr(score(rr.x, te), te[T]).correlation)
        print(f"    fold {int(c)} done ({time.time()-t0:.0f}s elapsed)", flush=True)
    cv = float(np.mean(outs))
    dt = time.time() - t0
    print(f"{label}: n={n}  classes {int(X.Year.min())}-{int(X.Year.max())}  "
          f"in-sample {-r.fun:.3f}  LOCO-CV {cv:.3f}  (pick alone {pk:.3f})  [{dt:.0f}s]", flush=True)
    return cv, pk

if __name__ == "__main__":
    cv15, pk15 = run("2015-2022 window (current)", g[g.Year.between(2015, 2022)])
    cv13, pk13 = run("2013-2022 window (extended)", g[g.Year.between(2013, 2022)])
    print(f"\nDelta LOCO-CV: {cv13 - cv15:+.3f}")
