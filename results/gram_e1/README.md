# E1: GRAM on Dhaka, Kaggle run of 2026-11-29

Small, committed record of the GRAM run (`docs/MASTER_PLAN.md` §3.3). Notebook: `notebooks/kaggle_gram_tta.ipynb`.

| File | Contents |
|---|---|
| `kaggle_log.json` | Run log: domain agreement per index, chosen index (6), adaptation settings and losses |
| `gram_kaggle2018_{zeroshot,tta}_cells.csv` | GRAM vs our model on the same 8,463 labelled 100 m cells |
| `gram_kaggle2018_{zeroshot,tta}_pixels.csv` | Pixel-level metrics vs ESA inside the mapped area (every 4th pixel per axis) |
| `gram_kaggle2018_{zeroshot,tta}_cell_probs.csv` | Mean GRAM probability per fully covered cell (34,393 cells) |
| `gram_kaggle2018_sweep_summary.csv` | All 12 domain indices, zero-shot, scored against ESA |

The raw probability maps are not committed: they are derived from Esri imagery (research use only).
To restore them, from the repo root:

    kaggle kernels output namareshakibangkon/banglaslumnet-notebook1 -p data/raw/gram_kaggle_2018 --file-pattern '^gram_outputs\.zip$'
    (cd data/raw/gram_kaggle_2018 && unzip -q gram_outputs.zip)
    python scripts/score_gram.py --gram_dir data/raw/gram_kaggle_2018/tta --zoom 16 --tag kaggle2018_tta --pixel_stride 4
