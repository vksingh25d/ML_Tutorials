#!/usr/bin/env bash
# Runs the Silver pipeline in order and captures stdout for the video.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../../../.venv-ml/bin/python}
for s in profile_bronze dedup_types currency_timezone outliers plot_outliers pii_masking \
         quality_gate before_after nan_torch nan_tf; do
  echo "== $s"
  TF_CPP_MIN_LOG_LEVEL=3 $PY $s.py 2> "data/$s.err" | tee "../outputs/$s.txt"
done
