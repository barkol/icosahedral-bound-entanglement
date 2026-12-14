#!/bin/sh
# Builds both documents (they cross-reference each other through xr).
set -e
cd "$(dirname "$0")"
for i in 1 2 3; do
  pdflatex -interaction=nonstopmode extended_derivations.tex > /dev/null
  pdflatex -interaction=nonstopmode additional_results.tex > /dev/null
done
