#!/usr/bin/env bash
# Render poster layouts to PDF: A0 (for printing) and A4 (the ISRC upload, <= 10 MB).
# Usage (from anywhere):  poster/build_poster.sh [layout.html ...]   default: poster.html
# Writes <name>_A0.pdf and <name>_A4_upload.pdf next to each layout, plus a small PNG preview.
set -euo pipefail
cd "$(dirname "$0")"
files=("$@"); [ ${#files[@]} -eq 0 ] && files=(poster.html)
for f in "${files[@]}"; do
  dir=$(dirname "$f"); base=$(basename "$f" .html)
  [ "$base" = poster ] && out=BanglaSlumNet_poster || out=$base
  a4="$dir/.${base}_a4.html"
  sed 's#@page { size: 841mm 1189mm; margin: 0; }#@page { size: 210.25mm 297.25mm; margin: 0; } html { zoom: 0.25; }#' "$f" > "$a4"
  grep -q "zoom: 0.25" "$a4" || { echo "no A0 @page rule in $f"; exit 1; }
  for pair in "$f:${out}_A0" "$a4:${out}_A4_upload"; do
    src=${pair%%:*}; dst=$dir/${pair##*:}.pdf
    google-chrome --headless=new --disable-gpu --no-pdf-header-footer --virtual-time-budget=15000 \
      --print-to-pdf="$PWD/$dst" "file://$PWD/$src" 2>/dev/null
  done
  rm -f "$a4"
  pdftoppm -r 50 -png -singlefile "$dir/${out}_A4_upload.pdf" "$dir/${out}_preview" 2>/dev/null
  printf '%-40s A0 %s  A4 %s\n' "$f" "$(du -h "$dir/${out}_A0.pdf" | cut -f1)" "$(du -h "$dir/${out}_A4_upload.pdf" | cut -f1)"
done
