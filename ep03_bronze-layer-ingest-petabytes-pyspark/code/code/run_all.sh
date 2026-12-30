#!/usr/bin/env bash
# Runs every Episode 3 script in order and captures stdout for the video.
set -euo pipefail
cd "$(dirname "$0")"
PY=../../../../.venv-ml/bin/python
rm -rf data/lakehouse data/scratch spark-warehouse
for s in lakehouse read_formats bad_records ingest_bronze partitioning \
         delta_features storage_math bronze_to_tensors; do
  echo ">> $s"
  $PY "$s.py" > "../outputs/$s.txt" 2> "data/$s.err" || { tail -30 "data/$s.err"; exit 1; }
  cat "../outputs/$s.txt"
done
