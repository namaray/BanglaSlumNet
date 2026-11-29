"""
Score GRAM slum-probability maps against the ESA reference, at pixel level and on the
100 m benchmark cells, side by side with our cell model on exactly the same cells
(docs/MASTER_PLAN.md §3.3, E1).

Input: a directory of GRAM outputs, one 2-D probability array per Web-Mercator XYZ tile,
named like <anything>_x<X>_y<Y>_prob.npy (the convention of the gram-zero-shot branch),
plus the tile zoom. Works for the old zoom-16 zero-shot run and for the planned zoom-18
run with test-time adaptation.

Needs the ESA shapefile, data/derived/grid.{json,npz}, data/derived/cells_<year>.csv and,
for the comparison, out-of-fold predictions from scripts/run_cell_benchmark.py.

CLI:
    python scripts/score_gram.py --gram_dir data/raw/gram_zero_shot_z16/outputs --zoom 16 --tag z16_zeroshot
    python scripts/score_gram.py --gram_dir <kaggle>/tta --zoom 16 --tag <tag> --pixel_stride 4
Writes results/tables/gram_<tag>_pixels.csv, gram_<tag>_cells.csv (side by side) and
gram_<tag>_cell_probs.csv.
"""

import argparse
import glob
import os
import re
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.grid import LABEL_IGNORE, load_benchmark_config, load_grid  # noqa: E402
from src.eval.cell_metrics import binary_metrics, stratum_fpr  # noqa: E402

WEB_MERC_HALF = 20037508.342789244


def tile_pixel_centres(x, y, zoom, h, w):
    """Web-Mercator coordinates of the pixel centres of XYZ tile (x, y)."""
    size = 2 * WEB_MERC_HALF / 2 ** zoom
    x0, y0 = -WEB_MERC_HALF + x * size, WEB_MERC_HALF - y * size
    cx = x0 + (np.arange(w) + 0.5) * size / w
    cy = y0 - (np.arange(h) + 0.5) * size / h
    return np.meshgrid(cx, cy)


def stream_gram(gram_dir, zoom, grid, slum, mapped, stride):
    """
    One pass over the tiles, one tile in memory at a time (1,118 Kaggle tiles = 73 M pixels).
    Returns per-cell sums and counts of GRAM probability over ALL pixels, a pixel-level sample
    (every `stride`-th pixel per axis) of (location, prob, esa_slum) inside the mapped area,
    and the tile side in pixels.
    """
    to_grid = Transformer.from_crs("EPSG:3857", grid.crs, always_xy=True)
    psum = np.zeros((grid.nrows, grid.ncols))
    pcnt = np.zeros((grid.nrows, grid.ncols))
    samples, side = [], None
    files = sorted(glob.glob(os.path.join(gram_dir, "*_prob.npy")))
    for f in files:
        m = re.search(r"(.*)_x(\d+)_y(\d+)_prob\.npy$", os.path.basename(f))
        if not m:
            continue
        loc, x, y = m.group(1), int(m.group(2)), int(m.group(3))
        p = np.load(f)
        p = p.astype("float32") / 255.0 if p.dtype == np.uint8 else p.astype("float32")  # Kaggle maps are uint8
        side = p.shape[0]
        mx, my = tile_pixel_centres(x, y, zoom, *p.shape)
        gx, gy = to_grid.transform(mx, my)
        r = np.floor((grid.top - gy) / grid.cell_m).astype(int)
        c = np.floor((gx - grid.left) / grid.cell_m).astype(int)
        ok = (r >= 0) & (r < grid.nrows) & (c >= 0) & (c < grid.ncols)
        np.add.at(psum, (r[ok], c[ok]), p[ok])
        np.add.at(pcnt, (r[ok], c[ok]), 1)
        sx, sy, sp = gx[::stride, ::stride].ravel(), gy[::stride, ::stride].ravel(), p[::stride, ::stride].ravel()
        inside = shapely.contains_xy(mapped, sx, sy)
        if inside.any():
            samples.append(pd.DataFrame({"location": loc, "prob": sp[inside],
                                         "esa_slum": shapely.contains_xy(slum, sx[inside], sy[inside])}))
    if side is None:
        raise FileNotFoundError(f"No *_x<X>_y<Y>_prob.npy files in {gram_dir}")
    return psum, pcnt, pd.concat(samples, ignore_index=True), side


def run(gram_dir, zoom, tag, config, features, stride=1):
    cfg = load_benchmark_config(config)
    thr, tables = cfg["benchmark"]["threshold"], cfg["benchmark"]["tables_dir"]
    grid, frac = load_grid(os.path.join(cfg["paths"]["derived_dir"], "grid"))
    year = cfg["reference_year"]

    # ESA polygon membership; only inside the mapped area does absence mean non-slum
    esa = gpd.read_file(cfg["paths"]["esa_shp"]).to_crs(grid.crs)
    slum = esa.geometry.buffer(0).union_all()
    mapped = gpd.read_file(cfg["paths"]["mapped_area"]).to_crs(grid.crs).union_all()
    shapely.prepare(slum)
    shapely.prepare(mapped)
    psum, pcnt, px, side = stream_gram(gram_dir, zoom, grid, slum, mapped, stride)

    # Pixel level (sampled every `stride` pixels per axis)
    pix_rows = []
    for loc, g in px.groupby("location"):
        pix_rows.append({"location": loc, "pixels": len(g), "esa_slum_share": g.esa_slum.mean(),
                         **binary_metrics(g.esa_slum, g.prob, thr)})
    pix_rows.append({"location": "ALL", "pixels": len(px), "esa_slum_share": px.esa_slum.mean(),
                     **binary_metrics(px.esa_slum, px.prob, thr)})
    pix = pd.DataFrame(pix_rows)

    # Cell level: mean GRAM probability per benchmark cell over all pixels, well-covered cells only
    pixel_m = 2 * WEB_MERC_HALF / 2 ** zoom / side * np.cos(np.radians(23.75))
    full = (grid.cell_m / pixel_m) ** 2
    rr, cc = np.nonzero(pcnt >= 0.9 * full)
    cell = pd.DataFrame({"row": rr, "col": cc, "gram_prob": psum[rr, cc] / pcnt[rr, cc], "n_px": pcnt[rr, cc]})
    cells = pd.read_csv(os.path.join(cfg["paths"]["derived_dir"], f"cells_{year}.csv"))
    cell = cell.merge(cells[["row", "col", "label", "slum_frac", "ob_presence", "ob_height_mean"]], on=["row", "col"])
    cell.to_csv(os.path.join(tables, f"gram_{tag}_cell_probs.csv"), index=False)

    lab = cell[cell.label != LABEL_IGNORE].copy()
    ours = pd.read_csv(os.path.join(cfg["benchmark"]["runs_dir"], f"oof_{year}_{year}_{features}.csv"))
    lab = lab.merge(ours[["row", "col", "prob", "lookalike"]].rename(columns={"prob": "ours_prob"}),
                    on=["row", "col"], how="left")
    cmp_rows = []
    for name, p in [("GRAM", lab.gram_prob), (f"ours ({features})", lab.ours_prob)]:
        m = binary_metrics(lab.label, p, thr)
        cmp_rows.append({"model": name, "cells": len(lab), **m,
                         "fpr_lookalike": stratum_fpr(lab.label, p, lab.lookalike.fillna(False), thr)["fpr"]})
    cmp = pd.DataFrame(cmp_rows)
    pix.to_csv(os.path.join(tables, f"gram_{tag}_pixels.csv"), index=False)
    cmp.to_csv(os.path.join(tables, f"gram_{tag}_cells.csv"), index=False)

    pd.set_option("display.width", 160)
    print(f"  GRAM pixels inside the ESA mapped area: {len(px):,} sampled (every {stride} per axis), "
          f"pixel ~{pixel_m:.2f} m; {len(cell):,} fully covered cells")
    print("\n  Pixel level vs ESA (inside mapped area):\n" + pix[["location", "pixels", "esa_slum_share", "auc", "precision",
          "recall", "iou", "fpr", "pred_pos_rate"]].round(3).to_string(index=False))
    print(f"\n  Cell level, same {len(lab)} labelled cells ({int(lab.label.sum())} slum):\n" + cmp[["model", "auc", "balanced_acc",
          "precision", "recall", "fpr", "fpr_lookalike", "pred_pos_rate"]].round(3).to_string(index=False))
    print(f"  [done] {tables}/gram_{tag}_pixels.csv, gram_{tag}_cells.csv, gram_{tag}_cell_probs.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gram_dir", required=True)
    p.add_argument("--zoom", type=int, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--features", default="all", help="feature set of our model to compare against")
    p.add_argument("--config", default="config/benchmark.yaml")
    p.add_argument("--pixel_stride", type=int, default=1,
                   help="pixel-level metrics use every Nth pixel per axis (cells always use all pixels)")
    a = p.parse_args()
    run(a.gram_dir, a.zoom, a.tag, a.config, a.features, a.pixel_stride)
