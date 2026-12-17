"""Score GRAM (E1 cell probabilities) against the hand-labelled test cells (rounds 1, 3, 5):
slum and unplanned-housing targets, with 2 km block-bootstrap 95% intervals. Run from the repo root."""
import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
c = pd.read_csv("data/derived/cells_2023.csv")[["row","col","slum_frac"]]
def lab(k):
    key = pd.read_csv(f"results/labelling/round{k}_key.csv").drop(columns=["ob_presence","ob_height_mean","slum_frac"])
    a = pd.read_csv(f"results/labelling/answers/round{k}_angkon.csv")[["id","slum","informal"]]
    return key.merge(a,on="id").merge(c,on=["row","col"])
te = pd.concat([lab(k) for k in (1,3,5)], ignore_index=True)
te["block"] = (te.row//20).astype(str)+"_"+(te.col//20).astype(str)
rng = np.random.default_rng(0)
def auc_ci(df, ycol, pcol):
    y = (df[ycol]=="yes").values; p = df[pcol].values; bl = df.block.values
    ub = np.unique(bl); idx = {b: np.where(bl==b)[0] for b in ub}; bs=[]
    for _ in range(2000):
        ii = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])
        if 0 < y[ii].sum() < len(ii): bs.append(roc_auc_score(y[ii], p[ii]))
    return roc_auc_score(y,p), *np.percentile(bs,[2.5,97.5])
for tag in ("tta","zeroshot"):
    g = pd.read_csv(f"results/gram_e1/gram_kaggle2018_{tag}_cell_probs.csv")[["row","col","gram_prob"]]
    d = te.merge(g, on=["row","col"], how="left")
    print(f"\nGRAM {tag}: test cells with GRAM output {d.gram_prob.notna().sum()}/{len(d)}")
    for q in ("slum","informal"):
        e = d[d[q].isin(["yes","no"]) & d.gram_prob.notna()]
        for name, m in [("all test cells", e.slum_frac>=-1), ("ESA >=50%", e.slum_frac>=.5), ("ESA core >=80%", e.slum_frac>=.8)]:
            s = e[m]; a, lo, hi = auc_ci(s, q, "gram_prob")
            print(f"  target={q:8s} {name:15s} n={len(s):3d} yes={int((s[q]=='yes').sum()):3d}  AUC {a:.2f} [{lo:.2f}, {hi:.2f}]")
