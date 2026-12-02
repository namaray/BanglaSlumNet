"""
Draw a targeted labelling round: 100 m cells inside and around slums that people have named or
drawn on OpenStreetMap (config/label_sites.csv; data (c) OpenStreetMap contributors, ODbL).
These cells are for TRAINING only. Every cell is still judged one by one, never by its site.

inside  built-up cells near the pin: ESA >= 50% within 400 m, or anything within 120 m
around  built-up cells with no ESA polygon, within 800 m of the pin

CLI:
    python scripts/make_label_sites.py --round 2
Writes results/labelling/round<k>_sheet.csv (blind) and round<k>_key.csv (git-ignored).
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from pyproj import Transformer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.grid import load_benchmark_config, load_grid  # noqa: E402


def run(k, n_in, n_out, seed):
    cfg = load_benchmark_config("config/benchmark.yaml")
    grid, _ = load_grid(os.path.join(cfg["paths"]["derived_dir"], "grid"))
    c = pd.read_csv(os.path.join(cfg["paths"]["derived_dir"], "cells_2023.csv"))
    c = c[c.mapped & (c[cfg["labels"]["built_band"]] >= cfg["labels"]["built_min"])]
    used = set()
    for f in ["results/tables/spotcheck_2017_2023_key.csv"] + glob.glob("results/labelling/round*_key.csv"):
        if not f.endswith(f"round{k}_key.csv"):
            used |= set(map(tuple, pd.read_csv(f)[["row", "col"]].values))
    to_grid = Transformer.from_crs(4326, grid.crs, always_xy=True)
    rng, picks = np.random.default_rng(seed + k), []
    sites = pd.read_csv("config/label_sites.csv")

    def take(pool, n, site, stratum):
        pool = pool[np.array([rc not in used for rc in zip(pool.row, pool.col)], dtype=bool)].head(n)
        used.update(zip(pool.row, pool.col))
        picks.append(pool.assign(site=site, stratum=stratum))
        return len(pool)

    xy = {s.site: to_grid.transform(s.lon, s.lat) for s in sites.itertuples()}
    for name, (x, y) in xy.items():  # all insides first, so one site's surroundings never use up another's inside
        d = np.hypot(c.x - x, c.y - y)
        near = c.assign(d=d)  # before filtering: assigning to an EMPTY frame would add blank rows
        if not take(near[((c.slum_frac >= .5) & (d <= 400)) | (d <= 120)].sort_values("d"), n_in, name, "inside"):
            raise ValueError(f"no usable cells inside site {name}; remove it from config/label_sites.csv")
    for name, (x, y) in xy.items():
        d = np.hypot(c.x - x, c.y - y)
        take(c[(c.slum_frac == 0) & (d <= 800)].sample(frac=1, random_state=rng.integers(1 << 31)), n_out, name, "around")
    sel = pd.concat(picks).sample(frac=1, random_state=rng.integers(1 << 31)).reset_index(drop=True)
    sel = sel.drop(columns="d")  # helper for sorting; only insides have it
    assert not sel[["row", "col", "x", "y"]].isna().any().any() and not sel.duplicated(["row", "col"]).any()
    sel.insert(0, "id", np.arange(1, len(sel) + 1))
    lon, lat = Transformer.from_crs(grid.crs, 4326, always_xy=True).transform(sel.x.values, sel.y.values)
    sel["lat"], sel["lon"] = np.round(lat, 6), np.round(lon, 6)
    sel[["id", "lat", "lon"]].to_csv(f"results/labelling/round{k}_sheet.csv", index=False)
    sel[["id", "stratum", "site", "row", "col", "fold", "lat", "lon", "slum_frac", "ob_presence", "ob_height_mean"]] \
        .to_csv(f"results/labelling/round{k}_key.csv", index=False)
    print(pd.crosstab(sel.site, sel.stratum, margins=True).to_string())
    print("folds", pd.crosstab(sel.fold, sel.stratum).to_dict("index"), "missing features:", int(sel.isna().any(axis=1).sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--round", type=int, default=2)
    p.add_argument("--inside", type=int, default=12)
    p.add_argument("--around", type=int, default=7)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    run(a.round, a.inside, a.around, a.seed)
