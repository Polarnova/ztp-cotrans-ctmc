#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/figures_tikz"

for fig in fig1_main fig2_main fig3_main fig4_main fig_supp_struct; do
  echo "[1/2] Compiling standalone vector figure ${fig}.tex..."
  pdflatex -interaction=nonstopmode "${fig}.tex" > /dev/null
  cp "${fig}.pdf" "../figures/${fig}.pdf"
done

cd "$SCRIPT_DIR"
echo "[2/2] Compiling manuscript ztp_cotrans_ctmc_report.tex..."
pdflatex -interaction=nonstopmode ztp_cotrans_ctmc_report.tex > /dev/null
bibtex ztp_cotrans_ctmc_report > /dev/null
pdflatex -interaction=nonstopmode ztp_cotrans_ctmc_report.tex > /dev/null
pdflatex -interaction=nonstopmode ztp_cotrans_ctmc_report.tex > /dev/null
echo "Done: $SCRIPT_DIR/ztp_cotrans_ctmc_report.pdf"
