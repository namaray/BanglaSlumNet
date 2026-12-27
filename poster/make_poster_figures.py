"""
Figures for the ISRC 2026 poster (A0 portrait), drawn at their printed size so the type is the
right size on paper. Vector SVG (text kept as text, Inter); the map is rasterised inside the SVG.

Run from the repo root:
    ~/.venvs/ee/bin/python poster/make_poster_figures.py
Writes poster/figures/*.svg and poster/figures/numbers.json (every number the poster quotes).
"""

import json
import os
import sys

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.grid import load_benchmark_config, load_grid  # noqa: E402

OUT = os.path.join("poster", "figures")
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e3e2de", "#ffffff"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
LIGHT, DARK = "#a8c8ef", "#12407a"
W = 9.3  # inches: one poster column
NUM = {}


def style():
    plt.rcParams.update({
        "font.family": "Inter", "font.size": 21, "axes.labelsize": 21, "xtick.labelsize": 19, "ytick.labelsize": 19,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.2,
        "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 19, "svg.fonttype": "none",
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})


def save(fig, name):
    os.makedirs(os.path.join(OUT, "png"), exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".svg"), bbox_inches="tight", pad_inches=0.05, dpi=220)
    fig.savefig(os.path.join(OUT, "png", name + ".png"), bbox_inches="tight", pad_inches=0.05, dpi=300)  # for Canva / PowerPoint
    plt.close(fig)
    print("  figure", name)


def bar_labels(ax, bars, fmt="{:.2f}", dy=0.012):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt.format(b.get_height()),
                ha="center", va="bottom", color=INK, fontsize=20, fontweight=600)


def fig_map(cfg, grid):
    mapped = gpd.read_file(cfg["paths"]["mapped_area"]).to_crs(grid.crs)
    esa = gpd.read_file(cfg["paths"]["esa_shp"]).to_crs(grid.crs)
    left, bottom, right, top = grid.bounds
    with rasterio.open(os.path.join(cfg["maps"]["maps_dir"], "slum_prob_2023.tif")) as src:
        prob = src.read(1)
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", LIGHT, BLUE, DARK])
    fig, ax = plt.subplots(figsize=(W, 9.6))
    im = ax.imshow(np.ma.masked_invalid(prob), extent=(left, right, bottom, top), cmap=cmap, vmin=0, vmax=1,
                   interpolation="nearest", rasterized=True)
    esa.boundary.plot(ax=ax, color=ORANGE, lw=0.5)
    mapped.boundary.plot(ax=ax, color="#8a8984", lw=1.0)
    ax.set_axis_off()
    b = mapped.total_bounds
    ax.set_xlim(b[0] - 300, b[2] + 300)
    ax.set_ylim(b[1] - 300, b[3] + 300)
    x0, y0 = b[2] - 5200, b[1] + 600  # 5 km scale bar
    ax.plot([x0, x0 + 5000], [y0, y0], color=INK, lw=4, solid_capstyle="butt")
    ax.text(x0 + 2500, y0 + 350, "5 km", ha="center", va="bottom", fontsize=19)
    cax = fig.add_axes([0.80, 0.55, 0.035, 0.30])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=17)
    cb.set_label("model probability, 2023", fontsize=18)
    save(fig, "map_2023")


def fig_gram(cfg):
    y = cfg["reference_year"]
    ours = pd.read_csv(os.path.join(cfg["benchmark"]["runs_dir"], f"oof_{y}_{y}_all.csv"))[["row", "col", "prob"]]
    d = ours
    for tag, col in [("zeroshot", "g_zs"), ("tta", "g_tta")]:
        g = pd.read_csv(f"results/gram_e1/gram_kaggle2018_{tag}_cell_probs.csv")
        keep = ["row", "col", "gram_prob"] + (["label", "ob_presence"] if tag == "zeroshot" else [])
        d = d.merge(g[keep].rename(columns={"gram_prob": col}), on=["row", "col"])
    d = d[d.label != -1]
    NUM["gram_cells"], NUM["gram_slum_cells"] = len(d), int(d.label.sum())
    # (a) ROC, same cells
    fig, ax = plt.subplots(figsize=(W * 0.5, W * 0.80))
    ax.plot([0, 1], [0, 1], color="#b8b7b3", lw=1.5, ls="--")
    for col, color, ls, name in [("prob", BLUE, "-", "Ours"), ("g_tta", ORANGE, "-", "GRAM, adapted"),
                                 ("g_zs", ORANGE, ":", "GRAM, zero-shot")]:
        a = roc_auc_score(d.label, d[col])
        NUM[f"auc_{col}"] = round(a, 3)
        f, t, _ = roc_curve(d.label, d[col])
        ax.plot(f, t, color=color, lw=3.5, ls=ls, label=f"{name}  {a:.2f}")
    ax.set_xlabel("false-positive rate")
    ax.set_ylabel("true-positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, .5, 1])
    ax.set_yticks([0, .5, 1])
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=17, title="AUC", title_fontsize=17, handlelength=1.6)
    save(fig, "gram_roc")
    # (b) share of ESA non-slum cells called slum, by building density fifth
    n = d[d.label == 0].copy()
    n["q"] = pd.qcut(n.ob_presence, 5, labels=False)
    s = n.groupby("q").agg(gram=("g_tta", lambda v: (v >= .5).mean()), ours=("prob", lambda v: (v >= .5).mean()))
    NUM["gram_fp_by_density"] = s.gram.round(3).tolist()
    NUM["ours_fp_by_density"] = s.ours.round(3).tolist()
    fig, ax = plt.subplots(figsize=(W * 0.5, W * 0.80))
    x = np.arange(5)
    ax.bar(x - 0.2, s.gram * 100, 0.38, color=ORANGE, label="GRAM, adapted", edgecolor=SURF, linewidth=2)
    ax.bar(x + 0.2, s.ours * 100, 0.38, color=BLUE, label="Ours", edgecolor=SURF, linewidth=2)
    ax.set_xticks(x, ["least", "", "", "", "most"])
    ax.set_xlabel("building density (fifths)")
    ax.set_ylabel("formal areas called slum (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", fontsize=17, bbox_to_anchor=(0.45, 1.0), ncol=1)
    save(fig, "gram_density")


def fig_boxes():
    names = {"kamrangirchar": "Kamrangirchar", "bhashantek": "Bhashantek", "karail_extension": "Korail ext.",
             "hazaribagh": "Hazaribagh", "kallyanpur": "Kallyanpur", "mirpur_beribadh": "Mirpur Beribadh",
             "korail": "Korail", "tongi": "Tongi", "gulshan_baridhara": "Gulshan-Baridhara", "uttara": "Uttara",
             "dhanmondi": "Dhanmondi", "old_dhaka": "Old Dhaka"}
    import yaml
    from shapely.geometry import box
    cfg = load_benchmark_config("config/benchmark.yaml")
    slum = gpd.read_file(cfg["paths"]["esa_shp"]).to_crs(cfg["grid"]["crs"]).geometry.buffer(0).union_all()
    with open(cfg["weak_label_cost"]["regions_yaml"]) as f:
        regions = yaml.safe_load(f)["regions"]
    rows = []
    for name, r in regions.items():  # same computation as fig_label_audit in scripts/make_benchmark_figures.py
        bb = r["bbox"]
        bx = gpd.GeoSeries([box(bb["lon_min"], bb["lat_min"], bb["lon_max"], bb["lat_max"])], crs=4326).to_crs(cfg["grid"]["crs"]).iloc[0]
        rows.append({"region": name, "kind": "informal" if r["type"] == "informal" else "formal",
                     "share": slum.intersection(bx).area / bx.area * 100})
    t = pd.DataFrame(rows).sort_values(["kind", "share"], ascending=[False, False]).reset_index(drop=True)
    NUM["region_box_share"] = {r.region: round(r.share, 1) for r in t.itertuples()}
    fig, ax = plt.subplots(figsize=(W, W * 0.72))
    yy = np.arange(len(t))[::-1]
    colors = [BLUE if k == "informal" else ORANGE for k in t.kind]
    ax.barh(yy, t.share, 0.72, color=colors, edgecolor=SURF, linewidth=2)
    for yv, v in zip(yy, t.share):
        ax.text(v + 0.4, yv, f"{v:.0f}%", va="center", fontsize=19, color=INK)
    ax.set_yticks(yy, [names.get(r, r) for r in t.region], fontsize=19)
    ax.set_xlabel("share of the region that ESA maps as slum (%)")
    ax.set_xlim(0, 32)
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label='"slum" box'), Patch(color=ORANGE, label='"formal" box')],
              loc="lower right", fontsize=19)
    save(fig, "region_boxes")


def fig_weak():
    s = pd.read_csv("results/tables/weak_label_cost_summary.csv")
    s = s[s.features == "s2_ob"].set_index("arm")
    vals = [s.loc["weak_boxes", "auc_mean"], s.loc["esa_all", "auc_mean"]]
    NUM["weak_auc"], NUM["esa_auc_same_features"] = [round(v, 3) for v in vals]
    fig, ax = plt.subplots(figsize=(W, W * 0.30))
    ax.barh([1, 0], vals, 0.62, color=[ORANGE, BLUE], edgecolor=SURF, linewidth=2)
    for yv, v in zip([1, 0], vals):
        ax.text(v + 0.006, yv, f"{v:.2f}", va="center", fontsize=21, fontweight=600)
    ax.set_yticks([1, 0], ["trained on region boxes", "trained on ESA labels"])
    ax.set_xlabel("AUC, tested on the expert (ESA) map")
    ax.set_xlim(0.5, 1.0)
    ax.grid(axis="y", visible=False)
    save(fig, "weak_labels")


def cv_auc(c, feats, label="label"):
    p = np.zeros(len(c))
    for k in range(5):
        tr, te = (c.fold != k).values, (c.fold == k).values
        m = HistGradientBoostingClassifier(class_weight="balanced", max_iter=300, random_state=0)
        p[te] = m.fit(c.loc[tr, feats], c.loc[tr, label]).predict_proba(c.loc[te, feats])[:, 1]
    return roc_auc_score(c[label], p)


def fig_ablation():
    c = pd.read_csv("data/derived/cells_2017.csv")
    c = c[c.label != -1].reset_index(drop=True)
    s2 = [x for x in c.columns if x.startswith("s2_")]
    ob = [x for x in c.columns if x.startswith("ob_")]
    sets = [("satellite\nonly", s2, LIGHT), ("+ building\nheight", s2 + ["ob_height_mean", "ob_height_std"], LIGHT),
            ("+ building\ndensity", s2 + ["ob_presence", "ob_count"], BLUE), ("+ all\nbuilding", s2 + ob, DARK)]
    vals = [cv_auc(c, f) for _, f, _ in sets]
    NUM["ablation"] = {n.replace("\n", " "): round(v, 3) for (n, _, _), v in zip(sets, vals)}
    NUM["ablation_cells"] = len(c)
    fig, ax = plt.subplots(figsize=(W, W * 0.5))
    bars = ax.bar(range(4), vals, 0.62, color=[s[2] for s in sets], edgecolor=SURF, linewidth=2)
    bar_labels(ax, bars)
    ax.set_xticks(range(4), [s[0] for s in sets])
    ax.set_ylabel("AUC (spatial CV)")
    ax.set_ylim(0.7, 1.0)
    ax.grid(axis="x", visible=False)
    save(fig, "ablation")


def fig_local():
    """Local labels vs ESA labels for finding slums: train on round 2 (26 slum sites), test on rounds 1, 3, 5
    (stratified, never at training cells) from other spatial folds. Both models predict every test cell;
    intervals resample 2 km blocks (scripts/compare_local_labels.py)."""
    c = pd.read_csv("data/derived/cells_2023.csv")
    feats = [x for x in c.columns if x.split("_")[0] in ("s2", "ob", "dw", "ctx")]

    def labelled(k):
        key = pd.read_csv(f"results/labelling/round{k}_key.csv").drop(columns=["ob_presence", "ob_height_mean", "slum_frac"])
        a = pd.read_csv(f"results/labelling/answers/round{k}_angkon.csv")[["id", "slum", "informal"]]
        return key.merge(a, on="id").merge(c[["row", "col", "slum_frac"] + feats], on=["row", "col"])

    tr = labelled(2)
    te = pd.concat([labelled(k) for k in (1, 3, 5)], ignore_index=True)
    te["block"] = (te.row // 20).astype(str) + "_" + (te.col // 20).astype(str)
    esa_cells = c[c.label != -1]
    e = te[te.slum.isin(["yes", "no"])].copy()
    t = tr[tr.slum.isin(["yes", "no"])]
    for f in range(5):
        i = e.fold == f
        m = HistGradientBoostingClassifier(class_weight="balanced", max_iter=200, learning_rate=.05, min_samples_leaf=10,
                                           random_state=0).fit(t[t.fold != f][feats], t[t.fold != f].slum == "yes")
        e.loc[i, "local"] = m.predict_proba(e.loc[i, feats])[:, 1]
        ee = esa_cells[esa_cells.fold != f]
        e.loc[i, "esa"] = HistGradientBoostingClassifier(class_weight="balanced", max_iter=300, random_state=0) \
            .fit(ee[feats], ee.label).predict_proba(e.loc[i, feats])[:, 1]
    rng = np.random.default_rng(0)

    def block_ci(df):
        y, bl = (df.slum == "yes").values, df.block.values
        ub = np.unique(bl)
        idx = {b: np.where(bl == b)[0] for b in ub}
        out = {"local": [], "esa": [], "diff": []}
        for _ in range(2000):
            ii = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])
            if 0 < y[ii].sum() < len(ii):
                a, b = roc_auc_score(y[ii], df.local.values[ii]), roc_auc_score(y[ii], df.esa.values[ii])
                out["local"].append(a), out["esa"].append(b), out["diff"].append(a - b)
        r = {m: [roc_auc_score(y, df[m])] + list(np.percentile(out[m], [2.5, 97.5])) for m in ("local", "esa")}
        r["diff"] = [r["local"][0] - r["esa"][0]] + list(np.percentile(out["diff"], [2.5, 97.5]))
        return r, int(y.sum()), len(ub)

    groups = [("all test cells", e), ("inside ESA areas\n(50% or more)", e[e.slum_frac >= .5]),
              ("ESA core\n(80% or more)", e[e.slum_frac >= .8])]
    res = {}
    for g, df in groups:
        r, ny, nb = block_ci(df)
        res[g] = r
        NUM.setdefault("local", {})[g.replace("\n", " ")] = {k: [round(x, 3) for x in v] for k, v in r.items()} | {"cells": len(df), "slum_yes": ny, "blocks": nb}
    NUM["local_test"] = {"rounds": [1, 3, 5], "cells": len(te), "decided": len(e), "slum_yes": int((te.slum == "yes").sum()),
                         "informal_yes": int((te.informal == "yes").sum()), "blocks": int(te.block.nunique()),
                         "train_cells": len(tr), "train_yes": int((tr.slum == "yes").sum())}
    for name, d in [("esa_core", te[te.slum_frac >= .8]), ("esa_50_80", te[(te.slum_frac >= .5) & (te.slum_frac < .8)])]:
        NUM[f"prevalence_{name}"] = {"cells": len(d), "slum_yes": int((d.slum == "yes").sum()), "informal_yes": int((d.informal == "yes").sum())}
    fig, ax = plt.subplots(figsize=(W, W * 0.62))
    x = np.arange(len(groups))
    for j, (m, color, name) in enumerate([("esa", LIGHT, "trained on ESA labels"), ("local", BLUE, "trained on our local labels")]):
        v = np.array([res[g][m] for g, _ in groups])
        bars = ax.bar(x + (j - .5) * 0.38, v[:, 0], 0.36, color=color, label=name, edgecolor=SURF, linewidth=2)
        ax.errorbar(x + (j - .5) * 0.38, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none",
                    ecolor=MUTED, elinewidth=2, capsize=6)
        for b, hi in zip(bars, v[:, 2]):
            ax.text(b.get_x() + b.get_width() / 2, hi + 0.012, f"{b.get_height():.2f}", ha="center", va="bottom",
                    fontsize=19, fontweight=600)
    ax.set_xticks(x, [f"{g}\n{int((df.slum == 'yes').sum())} slums" for g, df in groups], fontsize=17)
    ax.set_ylabel("AUC: finding slums")
    ax.set_ylim(0.3, 1.08)
    ax.axhline(0.5, color="#b8b7b3", lw=1.5, ls="--")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2, fontsize=17, bbox_to_anchor=(0.5, 1.16))
    save(fig, "local_labels")


def fig_inside():
    """What the expert (ESA) map contains: share of hand-labelled test cells (rounds 1, 3, 5) that are bosti,
    informal housing that is not bosti, formal/other, or unsure, by how much of the cell ESA maps as informal.
    'Outside' cells were sampled from built-up areas (incl. dense formal look-alikes), not the whole city."""
    c = pd.read_csv("data/derived/cells_2023.csv")[["row", "col", "slum_frac"]]

    def labelled(k):
        key = pd.read_csv(f"results/labelling/round{k}_key.csv").drop(columns=["ob_presence", "ob_height_mean", "slum_frac"])
        a = pd.read_csv(f"results/labelling/answers/round{k}_angkon.csv")[["id", "slum", "informal"]]
        return key.merge(a, on="id").merge(c, on=["row", "col"])

    te = pd.concat([labelled(k) for k in (1, 3, 5)], ignore_index=True)
    # "unsure" = unsure on either question, so "not slum" only holds cells with a definite slum "no"
    cat = np.select([te.slum == "yes", (te.slum == "unsure") | (te.informal == "unsure"), te.informal == "yes"],
                    ["bosti", "unsure", "informal"], "formal")
    te["cat"] = cat
    groups = [("expert map core\n(80%+ of cell)", te.slum_frac >= .8),
              ("expert map edge\n(50–80%)", (te.slum_frac >= .5) & (te.slum_frac < .8)),
              ("outside expert map\n(built-up sample)", te.slum_frac < .5)]
    cats = [("bosti", "slum", DARK, "white"), ("informal", "informal housing, not slum", LIGHT, INK),
            ("formal", "formal / other", "#d9d8d3", INK), ("unsure", "unsure", "#f1f0ec", MUTED)]
    labels = ["expert map\ncore", "expert map\nedge", "outside\nexpert map"]
    NUM["inside_expert_map"] = {}
    fig, ax = plt.subplots(figsize=(W, W * 0.86))
    for i, (g, m) in enumerate(groups):
        d = te[m]
        bottom = 0
        NUM["inside_expert_map"][g.split("\n")[0]] = {"cells": len(d)} | {k: int((d.cat == k).sum()) for k, *_ in cats}
        for k, _, col, tc in cats:
            v = 100 * (d.cat == k).mean()
            ax.bar(i, v, 0.72, bottom=bottom, color=col, edgecolor=SURF, linewidth=2.5)
            if v >= 6:
                ax.text(i, bottom + v / 2, f"{v:.0f}%", ha="center", va="center", color=tc, fontsize=30, fontweight=700)
            bottom += v
        if (d.cat == "bosti").mean() < .06:
            ax.text(i, 2.5, f"slum {100 * (d.cat == 'bosti').mean():.0f}%", ha="center", va="bottom", color=DARK, fontsize=22,
                    fontweight=700)
    ax.set_xticks(range(3), [f"{lab}\nn = {int(m.sum())}" for lab, (_, m) in zip(labels, groups)], fontsize=22)
    ax.set_ylim(0, 100)
    ax.set_ylabel("share of hand-labelled cells (%)", fontsize=22)
    ax.grid(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=col, label=lab) for _, lab, col, _ in cats], loc="lower center", ncol=2,
              fontsize=22, bbox_to_anchor=(0.45, 1.0), handlelength=1.2, columnspacing=1.2)
    save(fig, "inside_expert_map")


def numbers_from_tables():
    k = pd.read_csv("results/labelling/round1_key.csv").merge(
        pd.read_csv("results/labelling/answers/round1_angkon.csv")[["id", "slum", "informal"]], on="id")
    core = k[k.stratum == "esa_core"]
    NUM["round1_esa_core"] = {"cells": len(core), "slum_yes": int((core.slum == "yes").sum()),
                              "informal_yes": int((core.informal == "yes").sum())}
    r2 = pd.read_csv("results/labelling/answers/round2_angkon.csv")
    NUM["labels_total"] = {"round1": len(k), "round2": len(r2), "round2_slum_yes": int((r2.slum == "yes").sum())}
    p4 = "results/labelling/answers/round4_angkon.csv"
    if os.path.exists(p4):
        a4 = pd.read_csv(p4)
        if a4.slum.notna().all():
            key4 = pd.read_csv("results/labelling/round4_key.csv")
            m = key4.merge(a4[["id", "slum", "informal"]], on="id").merge(
                k[["id", "slum", "informal"]].rename(columns={"id": "round1_id", "slum": "s1", "informal": "f1"}), on="round1_id")
            for q, q1 in [("slum", "s1"), ("informal", "f1")]:
                a, b = m[q].values, m[q1].values
                po = np.mean(a == b)
                pe = sum(np.mean(a == v) * np.mean(b == v) for v in set(a) | set(b))
                NUM[f"retest_{q}"] = {"cells": len(m), "agreement": round(po, 3), "kappa": round((po - pe) / (1 - pe), 3)}


if __name__ == "__main__":
    style()
    cfg = load_benchmark_config("config/benchmark.yaml")
    grid, _ = load_grid(os.path.join(cfg["paths"]["derived_dir"], "grid"))
    fig_map(cfg, grid)
    fig_gram(cfg)
    fig_boxes()
    fig_weak()
    fig_ablation()
    fig_local()
    fig_inside()
    numbers_from_tables()
    with open(os.path.join(OUT, "numbers.json"), "w") as f:
        json.dump(NUM, f, indent=1)
    print(json.dumps(NUM, indent=1))
