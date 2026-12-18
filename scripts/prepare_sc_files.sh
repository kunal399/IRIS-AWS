#!/usr/bin/env bash
# Copy inference/training files to ds_code root (same layout the SC products expect).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
INF="$ROOT/src/ds_code/inference"
TRN="$ROOT/src/ds_code/training"
DST="$ROOT/src/ds_code"

cp "$INF/data_fetch_preprocess.py" "$DST/data_fetch_preprocess.py"
cp "$INF/scheduled_process_batch_result.py" "$DST/scheduled_process_batch_result.py"
cp "$INF/arize-schema.json" "$DST/arize-schema.json"
cp "$INF/delayed_actuals.py" "$DST/delayed_actuals.py"
cp "$INF/batch_model_analysis.py" "$DST/batch_model_analysis.py"
cp "$INF/data_capture.py" "$DST/data_capture.py"
cp "$INF/config.py" "$DST/config.py"
cp "$INF/create_dataset.py" "$DST/create_dataset.py"
cp "$INF/fe.py" "$DST/fe.py"
cp "$INF/utils.py" "$DST/utils.py"
cp "$INF/preprocessor.py" "$DST/preprocessor.py"
cp "$INF/model.py" "$DST/model.py"
cp "$INF/loss_fn.py" "$DST/loss_fn.py"
cp "$TRN/train.py" "$DST/train.py"
cp "$TRN/evaluate.py" "$DST/evaluate.py"
echo "Copied inference + training files to src/ds_code root"
