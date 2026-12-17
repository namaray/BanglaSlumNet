#!/usr/bin/env bash
# Canva-ready copy of poster.html: every chart becomes one PNG (rendered by Chrome, so the chart font matches),
# text stays real Roboto text (TrueType, imports editable). Writes poster/canva/BanglaSlumNet_poster_for_Canva.pdf (A0),
# a full-poster PNG, and poster/BanglaSlumNet_canva_handoff.zip (git-ignored).
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
mkdir -p canva/figures
for f in figures/*.svg; do
  n=$(basename "$f" .svg)
  read -r w h < <(grep -o 'width="[0-9.]*pt" height="[0-9.]*pt"' "$f" | head -1 | sed -E 's/width="([0-9.]+)pt" height="([0-9.]+)pt"/\1 \2/')
  W=$(python3 -c "print(round($w*4/3))"); H=$(python3 -c "print(round($h*4/3))")
  printf '<html><body style="margin:0;background:#fff"><img src="file://%s" style="display:block;width:%spx;height:%spx"></body></html>' \
    "$PWD/$f" "$W" "$H" > "$tmp/$n.html"
  google-chrome --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=4 --window-size="$W,$H" \
    --screenshot="$PWD/canva/figures/$n.png" "file://$tmp/$n.html" 2>/dev/null
done
cp figures/logo_*.png canva/figures/
sed -E 's#src="figures/([a-z_0-9]+)\.svg"#src="figures/\1.png"#g' poster.html > canva/poster_canva.html
google-chrome --headless=new --disable-gpu --no-pdf-header-footer --virtual-time-budget=15000 \
  --print-to-pdf="$PWD/canva/BanglaSlumNet_poster_for_Canva.pdf" "file://$PWD/canva/poster_canva.html" 2>/dev/null
pdftoppm -r 100 -png -singlefile canva/BanglaSlumNet_poster_for_Canva.pdf canva/BanglaSlumNet_poster_full 2>/dev/null
rm -f BanglaSlumNet_canva_handoff.zip
(cd canva && zip -qr ../BanglaSlumNet_canva_handoff.zip BanglaSlumNet_poster_for_Canva.pdf BanglaSlumNet_poster_full.png figures)
echo "canva/BanglaSlumNet_poster_for_Canva.pdf $(du -h canva/BanglaSlumNet_poster_for_Canva.pdf | cut -f1)"
pdffonts canva/BanglaSlumNet_poster_for_Canva.pdf | tail -n +3 | awk '{print "  font:", $1, $2, $3}'
