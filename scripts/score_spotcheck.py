"""
Score the E5 spot-check (docs/MASTER_PLAN.md §3.5): raters judged, blind, whether each 100 m cell
is slum on recent imagery (Esri Wayback, 2025-26). Compares their answers with our 2023 map and
the change classes it came from, and with each other (Cohen's kappa) when two or more sheets exist.

Inputs: rater CSVs from the spot-check page (id, lat, lon, is_slum_now, notes, rater) and the
answer key results/tables/spotcheck_2017_2023_key.csv from scripts/make_slum_maps.py.

CLI:
    python scripts/score_spotcheck.py results/spotcheck/spotcheck_*.csv
Writes results/spotcheck/summary_by_change.csv and summary_overall.csv.
"""

import argparse
import itertools
import os

import numpy as np
import pandas as pd

# What our maps claim about each cell today (2023): slum or not; "uncertain" makes no claim.
CLAIM = {"stable_slum": "yes", "new_slum": "yes", "no_longer_slum": "no", "stable_nonslum": "no"}
ORDER = ["stable_slum", "new_slum", "no_longer_slum", "stable_nonslum", "uncertain"]


def cohen_kappa(a, b):
    labels = sorted(set(a) | set(b))
    po = np.mean(a == b)
    pe = sum(np.mean(a == lab) * np.mean(b == lab) for lab in labels)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def run(sheets, key_path, out_dir):
    key = pd.read_csv(key_path)
    raters = {}
    for s in sheets:
        r = pd.read_csv(s)
        name = str(r.rater.dropna().iloc[0]) if r.rater.notna().any() else os.path.basename(s)
        raters[name] = r.set_index("id").is_slum_now.fillna("blank").str.strip().str.lower()
    d = key.set_index("id")
    for name, ans in raters.items():
        d[name] = ans
    d["claim"] = d.change.map(CLAIM)
    d["pred_2023"] = np.where(d.prob_2023 >= 0.5, "yes", "no")

    rows, overall = [], []
    for name in raters:
        for ch in ORDER:
            g = d[d.change == ch]
            decided = g[g[name].isin(["yes", "no"])]
            rows.append({"rater": name, "change": ch, "n": len(g),
                         "yes": int((g[name] == "yes").sum()), "no": int((g[name] == "no").sum()),
                         "unsure": int((g[name] == "unsure").sum()),
                         "agree_with_map": (decided[name] == decided.claim).mean() if ch in CLAIM and len(decided) else np.nan,
                         "agree_with_pred_2023": (decided[name] == decided.pred_2023).mean() if len(decided) else np.nan})
        dec = d[d[name].isin(["yes", "no"])]
        tp = int(((dec.pred_2023 == "yes") & (dec[name] == "yes")).sum())
        fp = int(((dec.pred_2023 == "yes") & (dec[name] == "no")).sum())
        fn = int(((dec.pred_2023 == "no") & (dec[name] == "yes")).sum())
        overall.append({"rater": name, "decided": len(dec), "unsure": int((d[name] == "unsure").sum()),
                        "agree_with_pred_2023": (dec.pred_2023 == dec[name]).mean(),
                        "map_precision": tp / (tp + fp) if tp + fp else np.nan,
                        "map_recall": tp / (tp + fn) if tp + fn else np.nan, "tp": tp, "fp": fp, "fn": fn})
    by_change, summ = pd.DataFrame(rows), pd.DataFrame(overall)

    os.makedirs(out_dir, exist_ok=True)
    by_change.to_csv(os.path.join(out_dir, "summary_by_change.csv"), index=False)
    summ.to_csv(os.path.join(out_dir, "summary_overall.csv"), index=False)
    pd.set_option("display.width", 160)
    print("  By change class (agree_with_map = rater yes/no matches the map's 2023 claim, unsure excluded):")
    print(by_change.round(2).to_string(index=False))
    print("\n  Overall vs our 2023 map (prob_2023 >= 0.5), unsure excluded:")
    print(summ.round(2).to_string(index=False))
    for a, b in itertools.combinations(raters, 2):
        print(f"\n  {a} vs {b}: raw agreement {np.mean(d[a] == d[b]):.2f}, "
              f"Cohen's kappa {cohen_kappa(d[a].values, d[b].values):.2f} (yes/no/unsure, all {len(d)} cells)")
    print(f"  [done] {out_dir}/summary_by_change.csv, summary_overall.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("sheets", nargs="+")
    p.add_argument("--key", default="results/tables/spotcheck_2017_2023_key.csv")
    p.add_argument("--out", default="results/spotcheck")
    a = p.parse_args()
    run(a.sheets, a.key, a.out)
