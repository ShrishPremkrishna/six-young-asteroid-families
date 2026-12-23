#!/bin/sh
# sh rebuild.sh         download the public inputs, repeat the search and tests, remake tables, figures and paper
# sh rebuild.sh quick   tables, figures and paper only, from the results stored in data/ (downloads the catalogue, 154 MB)
# sh rebuild.sh full    as the first, plus the orbit integrations behind the synthetic families and the ages (hours)
set -eu
cd "$(dirname "$0")/code"; PY=${PYTHON:-python3}; mode=${1:-normal}
export SOURCE_DATE_EPOCH=1798000000 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1
if [ "$mode" = quick ]; then $PY fetch.py catalogue; else $PY fetch.py; fi
if [ "$mode" != quick ]; then
  $PY check_integrator.py
  $PY search.py; $PY search.py more
  $PY blur.py
  $PY afp.py
  $PY newbodies.py
  if [ "$mode" = full ]; then $PY synth.py; $PY remeasure.py; $PY nodrift.py; fi
  $PY detect.py; $PY detect.py _5Myr; $PY detect.py _nodrift
  if [ "$mode" = full ]; then for s in census synth ours8; do $PY tracks.py $s; $PY age.py $s; done; $PY age.py ours8 1.5; fi
  $PY recipe.py
  $PY realism.py
fi
$PY tables.py
$PY figures.py
cd ../paper; if command -v pdflatex >/dev/null; then for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error paper.tex >/dev/null || { tail -30 paper.log; exit 1; }; done; else tectonic -X compile paper.tex; fi
cd .. && if [ -f SHA256SUMS ]; then sha256sum --quiet -c SHA256SUMS && echo "every file matches SHA256SUMS" || echo "listed files differ from the released ones"; fi
