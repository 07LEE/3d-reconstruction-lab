#!/bin/bash
set -euo pipefail

# [Step 02f] PGSR Training (Planar-based Gaussian Splatting for surface reconstruction)
# Uses the diff-plane-rasterization build that PlanarGS already installs

source "$(dirname "$0")/utils/train_stage.sh"

train_env pgsr "$@"
train_dataset pgsr "$@"
train_extra_args

log_info "Starting PGSR Training (Scene: $SCENE_NAME)..."
bench_start
train_run python third_party/PGSR/train.py \
    -s "$TARGET_DATA_DIR" \
    -m "$MODEL_OUTPUT" \
    -r "$DOWNSAMPLE_RATE" \
    --data_device "$DATA_DEVICE" \
    --iterations "${GS_ITERATIONS:-30000}" \
    "${EXTRA_TRAIN_ARGS[@]}"

train_finish pgsr_train "PGSR (Planar-based Gaussian Splatting)" "Stage 2f (Training)"
