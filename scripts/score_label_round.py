"""
Score a labelling round of the local slum reference (docs/LABELLING_GUIDE.md): answers per
stratum for each rater, Cohen's kappa between every pair of raters per question, and a
consensus label (agreement of all raters, else "disputed").

CLI:
    python scripts/score_label_round.py --round 1 results/labelling/round1_*.csv
Writes results/labelling/round<k>_summary.csv and round<k>_consensus.csv.
"""

import argparse
import itertools
import os

import numpy as np
import pandas as pd

QUESTIONS = {"slum": "slum (bosti)", "informal": "informal housing"}


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = np.mean(a == b)
    pe = sum(np.mean(a == v) * np.mean(b == v) for v in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def run(k, sheets):
    key = pd.read_csv(f"results/labelling/round{k}_key.csv").set_index("id")
    raters = {}
    for s in sheets:
        r = pd.read_csv(s).set_index("id")
        name = str(r.rater.dropna().iloc[0]) if r.rater.notna().any() else os.path.basename(s)
        raters[name] = r[list(QUESTIONS)].fillna("blank").apply(lambda c: c.str.strip().str.lower())
    rows = []
    for name, r in raters.items():
        d = key.join(r)
        for q in QUESTIONS:
            for st, g in d.groupby("stratum"):
                vc = g[q].value_counts()
                rows.append({"rater": name, "question": q, "stratum": st, "n": len(g),
                             **{v: int(vc.get(v, 0)) for v in ["yes", "no", "unsure", "blank"]},
                             "yes_share_decided": vc.get("yes", 0) / max(vc.get("yes", 0) + vc.get("no", 0), 1)})
    summ = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print(summ.round(2).to_string(index=False))
    for a, b in itertools.combinations(raters, 2):
        for q, label in QUESTIONS.items():
            x, y = raters[a][q].reindex(key.index), raters[b][q].reindex(key.index)
            print(f"  {a} vs {b}, {label}: agreement {np.mean(x == y):.2f}, Cohen's kappa {kappa(x, y):.2f}")
    cons = key[["stratum"]].copy()
    for q in QUESTIONS:
        votes = pd.concat([r[q] for r in raters.values()], axis=1).reindex(key.index)
        cons[q] = np.where(votes.nunique(axis=1) == 1, votes.iloc[:, 0], "disputed")
        print(f"  consensus {q}: {cons[q].value_counts().to_dict()}")
    summ.to_csv(f"results/labelling/round{k}_summary.csv", index=False)
    cons.to_csv(f"results/labelling/round{k}_consensus.csv")
    print(f"  [done] results/labelling/round{k}_summary.csv, round{k}_consensus.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--round", type=int, required=True)
    p.add_argument("sheets", nargs="+")
    a = p.parse_args()
    run(a.round, a.sheets)
