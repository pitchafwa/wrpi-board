"""Team-season pass rate + pace from CFBD /stats/season -- for the scheme/pace
adjustment test. Cached raw JSON per year. Run from the repo root."""
import datetime
import pandas as pd
from cfbd_get import cached, last_college_season

rows = []
for yr in range(2010, last_college_season() + 1):
    try:
        d = cached(f"/stats/season?year={yr}", f"teamstats_{yr}")
    except Exception as e:
        print("  !", yr, repr(e)[:70]); continue
    df = pd.DataFrame(d)
    if df.empty:
        continue
    w = df.pivot_table(index="team", columns="statName", values="statValue", aggfunc="first").reset_index()
    w["year"] = yr
    rows.append(w)

T = pd.concat(rows, ignore_index=True)
for c in ["passAttempts", "rushingAttempts", "games", "possessionTime", "totalYards"]:
    if c in T:
        T[c] = pd.to_numeric(T[c], errors="coerce")
T["plays"] = T.get("passAttempts", 0) + T.get("rushingAttempts", 0)
T["pass_rate"] = T.passAttempts / T.plays.replace(0, pd.NA)
T["plays_pg"] = T.plays / T.games.replace(0, pd.NA)
out = T[["year", "team", "passAttempts", "rushingAttempts", "plays", "games",
         "pass_rate", "plays_pg"]].copy()
out.to_csv("data/cfbd_team_season.csv", index=False)
print(f"cfbd_team_season.csv  {out.shape}  years {int(out.year.min())}-{int(out.year.max())}")
print(out.dropna(subset=["pass_rate"]).sort_values("pass_rate", ascending=False).head(6)[
    ["year", "team", "pass_rate", "plays_pg"]].to_string(index=False))
print("pass_rate:", out.pass_rate.describe(percentiles=[.1, .5, .9]).round(3).to_dict())
