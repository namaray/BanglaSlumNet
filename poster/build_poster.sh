#!/usr/bin/env bash
# Render the poster: A0 (for printing) and A4 (the ISRC upload, <= 10 MB). Run from poster/.
set -euo pipefail
cd "$(dirname "$0")"
for v in poster poster_a4; do
  google-chrome --headless=new --disable-gpu --no-pdf-header-footer --virtual-time-budget=15000 \
    --print-to-pdf="$PWD/${v}.pdf" "file://$PWD/${v}.html" 2>/dev/null
done
mv poster.pdf BanglaSlumNet_poster_A0.pdf
mv poster_a4.pdf BanglaSlumNet_poster_A4_upload.pdf
pdfinfo BanglaSlumNet_poster_A0.pdf | grep -E "Pages|Page size"
pdfinfo BanglaSlumNet_poster_A4_upload.pdf | grep -E "Pages|Page size"
ls -la *.pdf
