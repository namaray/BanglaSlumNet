# BanglaSlumNet poster: text content (DRAFT)

> Placeholder wording written to fill the layout. ISRC does not permit AI-generated text: the authors must rewrite every
> sentence in their own words. Keep the numbers; they come from poster/figures/numbers.json.

## Header
BanglaSlumNet
An Open-Data Benchmark for Informal-Settlement Mapping in Dhaka
Namare Shakib Angkon, Golam Bari Fardeen, Md. Masum Mizi, Md. Abdullah Al Nafiz, Syed Zayan Anwar, Shinthia Rahman
Department of Computer Science & Engineering, United International University

## Headline numbers
- 0.65 vs 0.95 A state-of-the-art slum detector (GRAM, AAAI-26) against our open-data model, same 8,463 Dhaka cells (AUC).
- 72% of cells that common "region-box" labels call slum are not slum in the expert reference map.
- 0.80 vs 0.61 Finding real slums inside the expert map's core areas: model trained on our local labels vs on the expert map (AUC).

## 1. Why Dhaka?
Dhaka has no current, free, repeatable map of where its informal settlements are. The most detailed map is a
one-off, hand-drawn 2017 product.
Two cheap fixes are in use elsewhere: models that claim to work in new cities, and rough
"region-box" labels. Neither had been tested in Dhaka, where the formal city is as dense as its slums.
Questions. (1) Does the state of the art transfer to Dhaka? (2) Are shortcut labels usable?
(3) What do free data need to work?

## 2. Data and method
Reference labels | ESA EO4SD-Urban informal settlements, 2017: 1,624 polygons, 303 km² mapped |
Model inputs | Sentinel-2 (10 m) + Google Open Buildings 2.5D Temporal (density, height), 2017 & 2023 |
Unit | 100 m cells; 8,463 labelled (1,730 slum) |
Evaluation | 5-fold spatial cross-validation on 2 km blocks; dense formal areas as hard cases |
Free satellite + building data
→
100 m cell features
→
Gradient boosting, spatial CV
Baseline: GRAM with its released weights, its own zoom-16 Esri imagery, all 12 regional experts and its
test-time adaptation, run on a Kaggle GPU.

## 3. Result: Dhaka, 2023
_Figures: map_2023.svg_
Model probability of informal settlement (2023) with the expert 2017 outlines (black).
35 km²predicted informal settlement, 2023
24%of built-up cells
79%of 2017 expert-mapped slum cells still found

## 4. The state of the art fails
_Figures: gram_roc.svg, gram_density.svg_
Left: same 8,463 cells. Right: formal (non-slum) cells only, split into fifths by building density.
- Even with its own adaptation step, GRAM reaches AUC 0.65 against 0.95 for our model.
- It calls 87–99% of formal areas slum, rising with how built-up they are: it reads density, not informality.
- 11 of its 12 regional experts rank slums below formal areas.
96%of labelled built-up cells called slum by adapted GRAM
0.56 → 0.65AUC gain from GRAM's own adaptation
11 / 12regional experts below chance (AUC < 0.5)
Dense megacities break the cue that slum detectors learn elsewhere.

## 5. Shortcut labels are mostly wrong
_Figures: region_boxes.svg, weak_labels.svg_
How much of each region labelled "slum" or "formal" is actually slum in the expert map.
Same model and test cells, two label sources.
- "Slum" regions are only 4–26% slum; "formal" control regions hold up to 21%.
- Trained on them, the model drops from AUC 0.95 to 0.61.
72%of "slum"-box cells are not slum
23%of "formal"-box cells are slum
866cells get both labels from overlapping boxes
Labels drawn as boxes around known slums teach the wrong thing.

## 6. Building density makes free data work
_Figures: ablation.svg_
Same model and folds, adding Open Buildings layers to Sentinel-2.
Building density, not height, carries most of the gain: 0.84 → 0.94.

## 7. Local labels: what counts as a slum?
_Figures: local_labels.svg_
We labelled 1,101 cells on Nov-2023 imagery with two questions: informal housing? and slum (bosti)?
Of 310 test cells in the expert map's core areas, 75% are informal housing but only 18% are slums.
Label set | Cells | Slum | Informal |
Test: stratified sample, whole city | 700 | 76 | 424 |
Training: 26 known slum sites (OpenStreetMap) | 401 | 71 | 229 |
Trained on 401 cells at 26 known slum sites; tested on 656 decided cells of a separate 700-cell sample
(76 slums, 80 blocks) from other spatial folds. Bars: 95% intervals resampling 2 km blocks. One annotator:
re-labelling 60 shuffled test cells a week later gave Cohen's κ = 0.71 for slum (93% agreement).
Inside the expert map, local labels find real slums far better: 0.80 vs 0.61
(difference +0.18, 95% CI +0.04 to +0.31).

## 8. Conclusion and next steps
- Slum detectors and shortcut labels fail in Dhaka. Free building-density data reproduce the expert map, but
finding actual slums needs local labels.
- Next: second annotator, more training sites, and public release of the benchmark.
Our contribution: built the benchmark and pipeline, ran GRAM end to end, and created the local labels.

## References
- ESA EO4SD-Urban, Dhaka informal settlements 2017 (CC BY 4.0).
- GRAM: region-aware mixture-of-experts slum mapping, AAAI-26. arXiv:2511.10300.
- Sirko W. et al. (2023). High-resolution building and road detection from Sentinel-2. arXiv:2310.11622.
- Kuffer M., Pfeffer K., Sliuzas R. (2016). Slums from space: 15 years of slum mapping using remote sensing. Remote Sensing 8(6):455.
- Copernicus Sentinel-2 Level-2A, ESA. Imagery for labelling: Esri World Imagery Wayback (viewed only).

## Footer
Abstract ID ISRC-2026-1899 · Code: github.com/namaray/BanglaSlumNet ·
Map data © OpenStreetMap contributors (site names)
Poster IDM-P2-106
