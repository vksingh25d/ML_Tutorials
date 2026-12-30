#!/usr/bin/env bash
# Runs every Episode 20 demo and captures the real output used in the video.
set -e
PY=${PY:-python}
O=../outputs
$PY capstone_pipeline.py > $O/capstone_pipeline.txt
$PY torch_compile.py > $O/torch_compile.txt
for b in tensorflow torch jax; do $PY keras3_any_backend.py $b; done > $O/keras3_any_backend.txt
$PY jax_basics.py > $O/jax_basics.txt
$PY quantize_edge.py | grep -E "^(PyTorch|TFLite)" > $O/quantize_edge.txt   # drop TF export log
$PY slm_zero_shot.py > $O/slm_zero_shot.txt
$PY agent_tools.py > $O/agent_tools.txt
$PY responsible_ai.py > $O/responsible_ai.txt
$PY make_charts.py > $O/make_charts.txt
