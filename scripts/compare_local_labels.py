"""
Final test of the local slum labels (docs/LABELLING_GUIDE.md): a model trained on round 2 (targeted
sites) vs one trained on the ESA reference, both predicting every test cell (rounds 1, 3, 5) from
other spatial folds. AUC with 2 km block-bootstrap intervals and paired differences, plus slum and
informal-housing prevalence inside ESA areas.

CLI:  python scripts/compare_local_labels.py
"""
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.metrics import roc_auc_score as auc
c=pd.read_csv('data/derived/cells_2023.csv'); feats=[x for x in c.columns if x.split('_')[0] in('s2','ob','dw','ctx')]
def lab(r):
    k=pd.read_csv(f'results/labelling/round{r}_key.csv').drop(columns=['ob_presence','ob_height_mean','slum_frac'],errors='ignore')
    return k.merge(pd.read_csv(f'results/labelling/answers/round{r}_angkon.csv')[['id','slum','informal']],on='id').merge(c[['row','col','slum_frac']+feats],on=['row','col'])
tr=lab(2); te=pd.concat([lab(r).assign(round=r) for r in (1,3,5)],ignore_index=True)
te['block']=(te.row//20).astype(str)+'_'+(te.col//20).astype(str)
esa=c[c.label!=-1]
def hgb(): return H(class_weight='balanced',max_iter=200,learning_rate=.05,min_samples_leaf=10,random_state=0)
print('test cells',len(te),'| slum yes',(te.slum=='yes').sum(),'| informal yes',(te.informal=='yes').sum(),'| blocks',te.block.nunique())
for q in ['slum','informal']:
    t=tr[tr[q].isin(['yes','no'])]; e=te[te[q].isin(['yes','no'])].copy(); e['local']=np.nan; e['esa']=np.nan
    for f in range(5):
        i=e.fold==f
        if not i.any(): continue
        e.loc[i,'local']=hgb().fit(t[t.fold!=f][feats],t[t.fold!=f][q]=='yes').predict_proba(e.loc[i,feats])[:,1]
        ee=esa[esa.fold!=f]; e.loc[i,'esa']=H(class_weight='balanced',max_iter=300,random_state=0).fit(ee[feats],ee.label).predict_proba(e.loc[i,feats])[:,1]
    rng=np.random.default_rng(0)
    for name,d in [('all test cells',e),('ESA >= 50%',e[e.slum_frac>=.5]),('ESA core >= 80%',e[e.slum_frac>=.8])]:
        y=(d[q]=='yes').values; bl=d.block.values; ub=np.unique(bl); idx={b:np.where(bl==b)[0] for b in ub}
        diffs=[];la=[];lb=[]
        for _ in range(2000):
            ii=np.concatenate([idx[b] for b in rng.choice(ub,len(ub))])
            if 0<y[ii].sum()<len(ii):
                a1,a2=auc(y[ii],d.local.values[ii]),auc(y[ii],d.esa.values[ii]); diffs.append(a1-a2); la.append(a1); lb.append(a2)
        A,B=auc(y,d.local),auc(y,d.esa)
        print(f'{q:8s} {name:16s} n={len(y)} yes={y.sum()} blocks={len(ub)}: local {A:.2f} [{np.percentile(la,2.5):.2f},{np.percentile(la,97.5):.2f}]  ESA-trained {B:.2f} [{np.percentile(lb,2.5):.2f},{np.percentile(lb,97.5):.2f}]  diff {A-B:+.2f} [{np.percentile(diffs,2.5):+.2f},{np.percentile(diffs,97.5):+.2f}]  P(diff<=0)={np.mean(np.array(diffs)<=0):.3f}')
# prevalence inside ESA areas (all test rounds), with block bootstrap CI
rng=np.random.default_rng(1)
for name,d in [('ESA core >= 80%',te[te.slum_frac>=.8]),('ESA 50-80%',te[(te.slum_frac>=.5)&(te.slum_frac<.8)])]:
    for q in ['slum','informal']:
        dd=d[d[q].isin(['yes','no','unsure'])]; v=(dd[q]=='yes').values; bl=dd.block.values; ub=np.unique(bl); idx={b:np.where(bl==b)[0] for b in ub}
        bs=[v[np.concatenate([idx[b] for b in rng.choice(ub,len(ub))])].mean() for _ in range(2000)]
        print(f'prevalence {name:16s} {q:8s}: {v.sum()}/{len(v)} = {v.mean():.0%} [{np.percentile(bs,2.5):.0%},{np.percentile(bs,97.5):.0%}] (unsure counted as no)')
