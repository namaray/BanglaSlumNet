"""
Is formal Dhaka as dense as its slums? Two meanings of density from Open Buildings: ob_presence (share of the
100 m cell under buildings) and ob_count (buildings per cell). Compares slum and non-slum cells and scores each
measure alone (AUC) against the 2017 expert map and against the hand-labelled test cells (rounds 1, 3, 5).

CLI:  python scripts/check_density_claim.py > results/tables/density_claim.txt
"""
import pandas as pd
from sklearn.metrics import roc_auc_score as auc

F = {"ob_presence": "ground covered", "ob_count": "building count", "ob_height_mean": "mean height (m)"}
d = pd.read_csv("data/derived/cells_2017.csv")
d = d[d.label != -1]
s, n = d[d.label == 1], d[d.label == 0]
print(f"Expert map 2017: {len(s)} slum, {len(n)} non-slum built-up cells")
for f, name in F.items():
    print(f"  {name:16s} median slum {s[f].median():.2f}, non-slum {n[f].median():.2f}, AUC alone {auc(d.label, d[f]):.2f}")
m = s.ob_presence.median()
print(f"  cells at or above the median slum cover: {(s.ob_presence >= m).sum()} slum, {(n.ob_presence >= m).sum()} non-slum")
c = pd.read_csv("data/derived/cells_2023.csv")
r = lambda k: pd.read_csv(f"results/labelling/round{k}_key.csv")[["id", "row", "col"]].merge(
    pd.read_csv(f"results/labelling/answers/round{k}_angkon.csv")[["id", "slum"]], on="id").merge(c, on=["row", "col"])
e = pd.concat([r(k) for k in (1, 3, 5)])
e = e[e.slum.isin(["yes", "no"])]
for tag, x in [("all test cells", e), ("expert-map core", e[e.slum_frac >= .8])]:
    y = x.slum == "yes"
    print(f"Hand labels 2023, {tag}: {y.sum()} slum of {len(x)}; " + ", ".join(f"{v} AUC {auc(y, x[f]):.2f}" for f, v in F.items()))
