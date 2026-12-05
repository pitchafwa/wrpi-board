"""Research: bust indicators for RBs drafted in rounds 1-3, controlling for
draft capital. Target = rb_top34 residual after an isotonic expectation on pick.
n is small (~58-75) so treat any model as low-confidence -- the point is to see
which pre-draft signals, if any, separate early-round producers from early-round
misses once you strip out the pick.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

F = pd.read_csv("rupi/data/features_rb_all.csv")
O = pd.read_csv("rupi/data/rb_outcomes_all.csv").drop(columns=["pick"])
d0 = F.merge(O, on=["Player", "Year"])
d0 = d0[(d0.is_udfa == 0) & (d0.has_college == 1) & (d0.win3_full == 1)].reset_index(drop=True)

CANDS = {  # +1 => higher value should mean LESS bust risk (expected-direction sign)
 "nfl_entry_age": -1, "breakout_age": -1, "age_final_season": -1, "early_declare": +1,
 "best_rec_ydshare": +1, "rec_share_of_touches": +1, "best_rush_share": +1,
 "n_seasons_15": +1, "n_seasons_25": +1, "best_dom": +1, "final_dom": +1, "dom_growth": +1,
 "best_ypc": +1, "career_ypc": +1, "td_rate": +1, "best_long": +1,
 "career_touches": -1, "career_rush_att": -1,
 "explosion_p": +1, "agility_p": +1, "ras": +1, "speed_score": +1, "burst_score": +1,
 "weight": +1, "bmi": +1, "workhorse_build": +1,
 "avg_ppa": +1, "best_ppa_rush": +1, "best_usage": +1,
 "team_sp_off": +1, "team_sp_overall": +1, "power5": +1, "team_sos": +1,
 "recruit_stars": +1, "prod_over_recruit": +1, "alpha": +1,
 "was_returner": +1, "transferred": -1, "n_teams": -1,
}

def run(pick_cut):
    d = d0[d0.pick <= pick_cut].reset_index(drop=True).copy()
    y = d.rb_top34.values; pk = d.pick.values; yr = d.Year.values
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(pk, y)
    d["exp"] = iso.predict(pk)
    d["resid"] = y - d.exp
    d["rd"] = np.ceil(d.pick / 32).clip(1, 3).astype(int)
    # bust = clearly below your draft-slot expectation
    d["bust"] = (d.resid < d.resid.quantile(0.40)).astype(int)
    print(f"\n{'='*70}\nPICK <= {pick_cut}   n={len(d)}   classes {d.Year.min()}-{d.Year.max()}   "
          f"bust rate {d.bust.mean():.0%} ({d.bust.sum()} of {len(d)})")
    print("  busts:", ", ".join(d[d.bust == 1].sort_values("resid").Player.head(18)))

    # ---- univariate: indicator vs draft-capital residual ----
    rows = []
    for c, sgn in CANDS.items():
        if c not in d: continue
        v = pd.to_numeric(d[c], errors="coerce")
        m = v.notna()
        if m.sum() < 25: continue
        rho = spearmanr(v[m], d.resid[m]).correlation
        rows.append((c, sgn, int(m.sum()), rho, rho * sgn))
    R = pd.DataFrame(rows, columns=["indicator", "exp_sign", "n", "rho_vs_resid", "signed"])
    print("\n  univariate corr with draft-capital residual (signed = aligned so + means 'protective'):")
    print(R.sort_values("signed").to_string(index=False,
          formatters={"rho_vs_resid": lambda x: f"{x:+.3f}", "signed": lambda x: f"{x:+.3f}"}))

    # ---- regularised bust index (logistic, expected-direction, LOCO) ----
    use = [c for c in CANDS if c in d and pd.to_numeric(d[c], errors="coerce").notna().sum() >= 25]
    med = {c: pd.to_numeric(d[c], errors="coerce").median() for c in use}
    mu = {c: pd.to_numeric(d[c], errors="coerce").mean() for c in use}
    sd = {c: pd.to_numeric(d[c], errors="coerce").std() + 1e-9 for c in use}
    def Z(df):
        return pd.DataFrame({c: -CANDS[c] * ((pd.to_numeric(df[c], errors="coerce").fillna(med[c]) - mu[c]) / sd[c])
                             for c in use})   # sign so higher index = MORE bust risk
    Zf = Z(d); yb = d.bust.values
    lr = LogisticRegression(C=0.04, max_iter=8000, class_weight="balanced").fit(Zf, yb)
    w = pd.Series(lr.coef_[0], index=use).clip(lower=0)
    w = w / w.sum() if w.sum() else pd.Series(1 / len(use), index=use)
    d["bidx"] = (Zf * w.values).sum(axis=1)
    print("\n  bust-index weights (share, only positive-after-direction):")
    for k, v in w.sort_values(ascending=False).head(10).items():
        print(f"     {k:20s} {v:.3f}")

    pr = {3: [], 5: [], 8: []}
    for c in sorted(set(yr)):
        tr, te = d.Year != c, d.Year == c
        if yb[tr].sum() < 3 or te.sum() < 3: continue
        wl = LogisticRegression(C=0.04, max_iter=8000, class_weight="balanced").fit(Zf[tr], yb[tr]).coef_[0]
        wl = np.clip(wl, 0, None); wl = wl / wl.sum() if wl.sum() else np.ones(len(use)) / len(use)
        s = (Zf[te].values * wl).sum(1)
        for k in pr:
            kk = min(k, te.sum()); pr[k].append(d.bust.values[te][np.argsort(-s)[:kk]].mean())
    P = {k: np.mean(v) for k, v in pr.items()}
    base = d.bust.mean()
    print(f"\n  LOCO-CV precision@3/5/8 (flagging the most bust-prone) = "
          f"{P[3]:.2f} / {P[5]:.2f} / {P[8]:.2f}   base {base:.2f}   lift@5 {P[5]/base:.1f}x")
    d["q"] = pd.qcut(d.bidx, 4, labels=["Q1 safe", "Q2", "Q3", "Q4 risky"], duplicates="drop")
    print("  bust rate by index quartile:")
    print(d.groupby("q").bust.agg(["mean", "size"]).round(2).to_string())
    print("  canonical early busts on the index (pctl, 1.0 = riskiest):")
    d["bpct"] = d.bidx.rank(pct=True)
    for nm in ["Rashaad Penny", "Clyde Edwards-Helaire", "Sony Michel", "Kerryon Johnson",
               "Ronald Jones II", "D'Onta Foreman", "Trey Sermon", "Zamir White", "Isaiah Spiller",
               "Darrell Henderson", "Justice Hill", "Devin Singletary"]:
        r = d[d.Player == nm]
        if len(r): print(f"     {nm:24s} idx pctl {r.bpct.iloc[0]:.0%}  pick {int(r.pick.iloc[0])}  bust={int(r.bust.iloc[0])}  resid {r.resid.iloc[0]:+.1f}")

for pc in (100, 130):
    run(pc)
