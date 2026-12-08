#!/bin/bash
# Rebuild presentation/exports/Thesis Progress Presentation (Short).pdf from presentation/deck-short
# with headless Chrome (1920x1080 pages, speaker notes hidden). Run on the Mac: bash presentation/make_short_pdf.sh
# Images in the slides point to artifact assets (/_blob/...); they are swapped for local copies:
# the NITJ logo from the synopsis deck, the two figures from presentation/prep/img/.
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
T="$(mktemp -d)"
unzip -q -o "$HOME/Documents/presentation/Synopsis Review final.pptx" 'ppt/media/image-1-1.png' -d "$T"
order=$(python3 -c "import json;print(' '.join(json.load(open('$D/deck-short/deck.json'))['order']))")
body=""
for n in $order; do body+=$(cat "$D/deck-short/slides/$n.html"); body+=$'\n'; done
body=${body//\/_blob\/e31cbb62773d8dc65d3c518cd7bafe2c/file://$T/ppt/media/image-1-1.png}
body=${body//\/_blob\/1529cb4a83459378ede873058a53cdd1/file://$D/prep/img/fig_cascade.png}
body=${body//\/_blob\/129b19dd08fb7c2aac8442b914197097/file://$D/prep/img/fig_wise.png}
cat > "$T/deck.html" <<H
<!DOCTYPE html><html><head><meta charset="utf-8"><style>
*{margin:0;padding:0}
@page{size:1920px 1080px;margin:0}
html,body{width:1920px;background:#fff;-webkit-print-color-adjust:exact;print-color-adjust:exact}
section{width:1920px;height:1080px;position:relative;overflow:hidden;break-after:page}
aside{display:none}
</style><link rel="stylesheet" href="file://$D/deck-short/deck.css"></head><body>
$body
</body></html>
H
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --no-pdf-header-footer \
  --allow-file-access-from-files --print-to-pdf="$D/exports/Thesis Progress Presentation (Short).pdf" "file://$T/deck.html" >/dev/null 2>&1
echo "written: $D/exports/Thesis Progress Presentation (Short).pdf"
