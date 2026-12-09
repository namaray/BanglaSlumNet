"""
Draw a labelling round for the local slum reference (docs/LABELLING_GUIDE.md): 100 m benchmark
cells, stratified so that likely slums are not rare, spread over the city, and shown to raters
blind (no stratum or ESA value on the sheet).

Strata (inside the ESA mapped area, built-up cells only, 2023 Open Buildings):
  esa_core      >= 80% ESA informal-settlement polygon (2017)
  esa_partial   10-80% ESA polygon: edges and mixed cells
  lookalike     no ESA polygon, dense and low-rise (thresholds from config, as in the benchmark)
  other_built   no ESA polygon, any other built-up cell

CLI:
    python scripts/make_label_round.py --round 1 --n 80 40 40 40
Writes results/labelling/round<k>_sheet.csv (id, lat, lon) and round<k>_key.csv.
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

STRATA = ["esa_core", "esa_partial", "lookalike", "other_built"]
BLOCK_CELLS = 20   # 2 km blocks, as in the spatial CV
MAX_PER_BLOCK = 2  # per stratum, so no single neighbourhood dominates


def strata(cells, cfg, ref, partial_min=0.1):
    b = cfg["strata"]
    built = cells[cfg["labels"]["built_band"]] >= cfg["labels"]["built_min"]
    s = ref[ref.label == 1]  # reference-year slum cells define "dense" and "low-rise", as in the benchmark
    dense = cells.ob_presence >= s.ob_presence.quantile(b["dense_slum_quantile"])
    low = cells.ob_height_mean <= s.ob_height_mean.quantile(b["lookalike_height_slum_quantile"])
    f = cells.slum_frac
    out = pd.Series(pd.NA, index=cells.index, dtype="object")
    ok = (cells.mapped == 1) & built
    out[ok & (f >= 0.8)] = "esa_core"
    out[ok & (f >= partial_min) & (f < 0.8)] = "esa_partial"
    out[ok & (f == 0) & dense & low] = "lookalike"
    out[ok & (f == 0) & ~(dense & low)] = "other_built"
    return out


def run(k, n, config, year, seed, max_per_block=MAX_PER_BLOCK, partial_min=0.1):
    cfg = load_benchmark_config(config)
    d = cfg["paths"]["derived_dir"]
    grid, _ = load_grid(os.path.join(d, "grid"))
    cells = pd.read_csv(os.path.join(d, f"cells_{year}.csv"))
    ref = pd.read_csv(os.path.join(d, f"cells_{cfg['reference_year']}.csv"))
    cells["stratum"] = strata(cells, cfg, ref, partial_min)

    # never re-show cells already rated (spot-check, earlier rounds)
    used = set()
    for f in ["results/tables/spotcheck_2017_2023_key.csv"] + glob.glob("results/labelling/round*_key.csv"):
        if os.path.exists(f) and not f.endswith(f"round{k}_key.csv"):
            used |= set(zip(*pd.read_csv(f)[["row", "col"]].values.T))
    cells = cells[[(r, c) not in used for r, c in zip(cells.row, cells.col)]]

    rng = np.random.default_rng(seed + k)
    picks = []
    for name, m in zip(STRATA, n):
        pool = cells[cells.stratum == name].sample(frac=1, random_state=rng.integers(1 << 31))
        pool["block"] = (pool.row // BLOCK_CELLS).astype(str) + "_" + (pool.col // BLOCK_CELLS).astype(str)
        pool = pool[pool.groupby("block").cumcount() < max_per_block]
        if len(pool) < m:
            raise ValueError(f"only {len(pool)} spread-out cells in stratum {name}, asked for {m}")
        picks.append(pool.head(m))
        print(f"  {name:12s} {m:4d} of {int((cells.stratum == name).sum()):6d} cells")
    sel = pd.concat(picks).sample(frac=1, random_state=rng.integers(1 << 31)).reset_index(drop=True)
    sel.insert(0, "id", np.arange(1, len(sel) + 1))
    lon, lat = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True).transform(sel.x.values, sel.y.values)
    sel["lat"], sel["lon"] = np.round(lat, 6), np.round(lon, 6)

    os.makedirs("results/labelling", exist_ok=True)
    sel[["id", "lat", "lon"]].to_csv(f"results/labelling/round{k}_sheet.csv", index=False)
    sel[["id", "stratum", "row", "col", "fold", "lat", "lon", "slum_frac", "ob_presence", "ob_height_mean"]] \
        .to_csv(f"results/labelling/round{k}_key.csv", index=False)
    print(f"  [done] results/labelling/round{k}_sheet.csv (blind), round{k}_key.csv ({len(sel)} cells)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--n", type=int, nargs=4, default=[80, 40, 40, 40], help="cells per stratum: " + " ".join(STRATA))
    p.add_argument("--year", type=int, default=2023)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--config", default="config/benchmark.yaml")
    p.add_argument("--max_per_block", type=int, default=MAX_PER_BLOCK, help="cells per stratum per 2 km block")
    p.add_argument("--partial_min", type=float, default=0.1, help="lower ESA share of the esa_partial stratum")
    a = p.parse_args()
    run(a.round, a.n, a.config, a.year, a.seed, a.max_per_block, a.partial_min)
