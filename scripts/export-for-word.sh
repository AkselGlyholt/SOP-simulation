#!/usr/bin/env bash
# Gør en kørsel klar til Word og Excel:
#   - hvert diagram (*.svg) får en PNG ved siden af i dobbelt opløsning
#   - hver CSV får en kopi i excel/ med semikolon og decimalkomma, som dansk Excel forventer
#
#   scripts/export-for-word.sh results/<kørsel>
set -euo pipefail

dir="${1:?brug: scripts/export-for-word.sh results/<kørsel>}"
chrome="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

find "$dir" -name '*.svg' | while read -r svg; do
  # Størrelsen står i svg-elementets width/height.
  width=$(grep -o 'width="[0-9.]*"' "$svg" | head -1 | grep -o '[0-9]*' | head -1)
  height=$(grep -o 'height="[0-9.]*"' "$svg" | head -1 | grep -o '[0-9]*' | head -1)
  "$chrome" --headless --disable-gpu --hide-scrollbars --force-device-scale-factor=2 \
    --window-size="$width,$height" --screenshot="${svg%.svg}.png" "file://$(cd "$(dirname "$svg")" && pwd)/$(basename "$svg")" \
    >/dev/null 2>&1
done

find "$dir" -name '*.csv' -not -path '*/excel/*' | while read -r csv; do
  out="$(dirname "$csv")/excel/$(basename "$csv")"
  mkdir -p "$(dirname "$out")"
  # BOM, så Excel læser filen som UTF-8. Alle tal bruger punktum og ingen felter har komma.
  { printf '\xEF\xBB\xBF'; sed -e 's/,/;/g' -e 's/\([0-9]\)\.\([0-9]\)/\1,\2/g' "$csv"; } > "$out"
done
echo "PNG og Excel-kopier skrevet i $dir"
