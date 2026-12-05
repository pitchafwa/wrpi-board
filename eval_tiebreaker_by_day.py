"""The ACTUAL dedicated head-to-head tiebreaker tool (fit_tiebreaker.py's exact
methodology: logistic regression on standardized feature DIFFERENCES between
pairs drafted within 20 picks of each other, |top35 diff|>=2 to exclude
meaningless near-ties), broken out by which draft day the pair falls in.
Fast (sklearn logistic, not the slow DE optimizer) -- no background job needed."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from itertools import combinations

F = pd.read_csv("data/features_v3.csv"); O = pd.read_csv("data/nfl_outcomes.csv")
d = F.merge(O, on=["Player", "Year"])
d = d[(d.has_college == 1) & d.nfl_entry_age.notna() & (d.win3_full == 1)
      & d.Year.between(2015, 2022)].reset_index(drop=True)

FEATS = ["best_dom", "final_dom", "dom_age20", "n_seasons_30", "best_yds", "career_yds",
         "final_ppa", "best_ppa", "best_usage", "nfl_entry_age", "breakout_age", "early_declare",
         "ras", "explosion_p", "speed_score", "weight", "catch_radius",
         "team_sp_off", "team_sp_overall", "recruit_rating", "prod_over_recruit",
         "was_returner", "ret_td", "col_qb_ypa", "final_spike", "dom_growth"]
FEATS = [c for c in FEATS if c in d.columns]
for c in FEATS: d[c] = pd.to_numeric(d[c], errors="coerce")
med = d[FEATS].median()
Z = (d[FEATS].fillna(med) - d[FEATS].fillna(med).mean()) / (d[FEATS].fillna(med).std() + 1e-9)
GAP = 20

def day_of(pick):
    if pick <= 32: return "DAY 1"
    if pick <= 105: return "DAY 2"
    return "DAY 3"

yr = d.Year.values
rows = []
for c in sorted(set(yr)):
    tr, te = yr != c, yr == c
    Xt, yt = [], []
    for a, b in combinations(np.where(tr)[0], 2):
        if abs(d.pick[a] - d.pick[b]) > GAP or abs(d.top35[a] - d.top35[b]) < 2: continue
        df = Z.iloc[a].values - Z.iloc[b].values
        Xt += [df, -df]; yt += [int(d.top35[a] > d.top35[b]), int(d.top35[b] > d.top35[a])]
    m = LogisticRegression(C=0.08, max_iter=4000).fit(np.array(Xt), np.array(yt))
    for a, b in combinations(np.where(te)[0], 2):
        if abs(d.pick[a] - d.pick[b]) > GAP or abs(d.top35[a] - d.top35[b]) < 2: continue
        day_a, day_b = day_of(d.pick[a]), day_of(d.pick[b])
        bucket = day_a if day_a == day_b else "CROSS-DAY"
        diff = Z.iloc[a].values - Z.iloc[b].values
        tb_correct = int((m.predict_proba(diff.reshape(1, -1))[0, 1] > .5) == (d.top35[a] > d.top35[b]))
        pick_correct = int((d.pick[a] < d.pick[b]) == (d.top35[a] > d.top35[b]))
        rows.append(dict(Year=c, bucket=bucket, pick_diff=abs(d.pick[a]-d.pick[b]),
                         tiebreaker_correct=tb_correct, pick_correct=pick_correct))

R = pd.DataFrame(rows)
print(f"total eligible pairs (|pick diff|<={GAP}, |outcome diff|>=2 PPG): {len(R)}\n")
for bucket in ["DAY 1", "DAY 2", "DAY 3", "CROSS-DAY"]:
    sub = R[R.bucket == bucket]
    if len(sub) == 0: continue
    print(f"{bucket:10s}  n={len(sub):4d}   tiebreaker acc: {sub.tiebreaker_correct.mean():.3f}   "
          f"pick-alone acc: {sub.pick_correct.mean():.3f}")
print(f"\n{'OVERALL':10s}  n={len(R):4d}   tiebreaker acc: {R.tiebreaker_correct.mean():.3f}   "
      f"pick-alone acc: {R.pick_correct.mean():.3f}")
