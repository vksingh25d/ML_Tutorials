#!/usr/bin/env bash
# Re-run every Episode 9 script and capture the real outputs shown on screen.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../../../.venv-ml/bin/python}
O=../outputs
export TF_CPP_MIN_LOG_LEVEL=3 PYTHONWARNINGS=ignore
run() { local out=$1; shift; echo "== $out"; "$PY" "$@" 2>/dev/null | tee "$O/$out"; }
run rebuild_gold.txt rebuild_gold.py
run devices.txt devices.py
run precision.txt precision.py
: > "$O/bench.txt"
for m in fp32 amp compile; do "$PY" train_torch.py $m 2>/dev/null | tee -a "$O/bench.txt"; done
for m in fp32 mixed xla; do "$PY" train_keras.py $m 2>/dev/null | tee -a "$O/bench.txt"; done
: > "$O/ddp_scaling.txt"
for w in 1 2 4; do "$PY" ddp_train.py $w 2>/dev/null | grep "world=" | tee -a "$O/ddp_scaling.txt"; done
run ddp_train.txt ddp_train.py 4
run fsdp_train.txt fsdp_train.py
run tf_distribute.txt tf_distribute.py
run spark_handoff.txt spark_handoff.py
run stream_torch.txt stream_torch.py
run stream_tf.txt stream_tf.py
run webdataset_reviews.txt webdataset_reviews.py
run checkpoint_torch.txt checkpoint_torch.py
run checkpoint_keras.txt checkpoint_keras.py
"$PY" make_charts.py
