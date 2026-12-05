"""Same Round-1 head-to-head test, extended to Day 2 (picks 33-105) and Day 3
(picks 106-262), reusing the held-out predictions saved by eval_day1_h2h.py --
no refit needed."""
import numpy as np, pandas as pd

X = pd.read_csv("data/_loco_spearman_held.csv")
T = "top35"
DAYS = [("DAY 1 (Round 1, picks 1-32)", 1, 32),
        ("DAY 2 (Rounds 2-3, picks 33-105)", 33, 105),
        ("DAY 3 (Rounds 4-7, picks 106-262)", 106, 262)]

for label, lo, hi in DAYS:
    sub_pool = X[(X["pick"] >= lo) & (X["pick"] <= hi)].copy()
    rows = []
    for yy, sub in sub_pool.groupby("Year"):
        sub = sub.reset_index(drop=True)
        for i in range(len(sub)):
            for j in range(i + 1, len(sub)):
                a, b = sub.iloc[i], sub.iloc[j]
                if a[T] == b[T]:
                    continue
                true_winner_is_a = a[T] > b[T]
                pick_says_a = a["pick"] < b["pick"]
                model_says_a = a["pred_score"] > b["pred_score"]
                rows.append(dict(Year=yy, A=a.Player, B=b.Player,
                                 pick_diff=abs(a["pick"] - b["pick"]),
                                 pick_correct=int(pick_says_a == true_winner_is_a),
                                 model_correct=int(model_says_a == true_winner_is_a),
                                 agree=int(model_says_a == pick_says_a)))
    pairs = pd.DataFrame(rows)
    n = len(pairs)
    print(f"\n{'='*72}\n{label}   -- prospects: {len(sub_pool)}   pairs: {n}")
    if n == 0:
        continue
    print(f"  pick-alone accuracy: {pairs.pick_correct.mean():.3f}  ({pairs.pick_correct.sum()}/{n})")
    print(f"  model accuracy:      {pairs.model_correct.mean():.3f}  ({pairs.model_correct.sum()}/{n})")
    dis = pairs[pairs.agree == 0]
    if len(dis):
        print(f"  disagreement pairs: {len(dis)}   "
              f"pick-alone acc there: {dis.pick_correct.mean():.3f}   "
              f"model acc there: {dis.model_correct.mean():.3f}")
print("=" * 72)
