# Poster hand-off for the designer

ISRC 2026 poster, Abstract ID ISRC-2026-1899, display tag **M-P2-106**. Upload deadline **18 Dec 2026, 23:59 BDT**.

## Three starting designs (same content, same figures)

See `variants/compare_designs.png`, and each `variants/*_A4_upload.pdf`.

| Variant | Layout | Feel |
|---|---|---|
| **A** `variants/A_three_columns.html` | Three equal columns, eight numbered cards | Navy, classic academic |
| **B** `variants/B_two_columns.html` | Two wide columns, bigger charts, conclusion and references in the footer | Teal, airy |
| **C** `variants/C_bold_map.html` | Dark background, map first, four findings in a 2 x 2 grid | Bold, high contrast |

Pick one, mix them, or start fresh in any tool. The fixed rules are below.

## Fixed rules (ISRC)

- **A0 portrait** (841 x 1189 mm). Upload as a **PDF on A4** (same proportions), **10 MB or less**.
- **Top-left:** 10-Year Anniversary logo. **Top-right:** ISRC logo (`assets/`, or trimmed copies in `figures/logo_*.png`).
- **Bottom-right:** display tag **M-P2-106**. **Bottom:** references.
- **No empty space** in the main body. Readable fonts: about 24 pt body text at A0.
- Judged on: research quality, visual design, verbal explanation, student contribution, citations and formatting.

## Files

| What | Where |
|---|---|
| Figures, vector (best for Canva, Figma, Illustrator) | `figures/*.svg` |
| Figures, 300 dpi PNG (PowerPoint, Word) | `figures/png/*.png` |
| Logos | `figures/logo_10yr.png`, `figures/logo_isrc.png` (originals in `assets/`) |
| All text blocks | `handoff_content.md` |
| Every number, from the data | `figures/numbers.json` |

Colours used in the charts: blue `#2a78d6`, orange `#eb6834` (the failing method / wrong labels), light blue `#a8c8ef`,
dark blue `#12407a`. Keep orange for "fails" and blue for "ours" if you restyle.

## Must do before upload

1. **Rewrite all text in the team's own words.** ISRC does not permit AI-generated text. Keep the numbers.
2. Affiliation: Department of Computer Science & Engineering, United International University (done).
3. Check the references (GRAM author names are missing).
4. No satellite photos: the Esri imagery we labelled on may not be republished.

## Rebuild the HTML versions

    poster/build_poster.sh                                  # main poster.html
    poster/build_poster.sh poster/variants/B_two_columns.html
    python poster/make_poster_figures.py                    # figures and numbers, from the data
