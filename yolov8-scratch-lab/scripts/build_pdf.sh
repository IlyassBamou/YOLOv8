#!/usr/bin/env bash
# Render LAB.md (the lab statement, if you dropped it in the repo root) to LAB.pdf with pandoc + xelatex.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -f LAB.md ]]; then
  echo "LAB.md not found: copy the lab statement to the repo root as LAB.md first."
  exit 0
fi
if ! command -v pandoc >/dev/null 2>&1; then
  echo "pandoc not found; install it to build LAB.pdf:"
  echo "  Debian/Ubuntu: sudo apt install pandoc texlive-xetex texlive-fonts-recommended"
  echo "  macOS:         brew install pandoc && brew install --cask mactex-no-gui"
  echo "  or see https://pandoc.org/installing.html"
  exit 0
fi
if ! command -v xelatex >/dev/null 2>&1; then
  echo "xelatex not found (needed by pandoc --pdf-engine=xelatex); install a TeX distribution (e.g. texlive-xetex)."
  exit 0
fi
pandoc LAB.md -o LAB.pdf --pdf-engine=xelatex -V geometry:margin=2.2cm -V mainfont="DejaVu Serif" \
  -V monofont="DejaVu Sans Mono" --toc
echo "wrote LAB.pdf"
