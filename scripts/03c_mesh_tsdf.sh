#!/bin/bash
set -euo pipefail

# [Step 03c] TSDF Mesh Extraction Engine (2DGS or PGSR depth fusion)
# Renders depth from a trained 2DGS or PGSR model and extracts a TSDF mesh via Open3D

CONFIG_PATH="configs/default_config.sh"
if [ -f "$CONFIG_PATH" ]; then
    source "$CONFIG_PATH"
fi

source "$(dirname "$0")/utils/activate_backend.sh"
activate_backend tsdf

# Run patch & environment verification inside activated gs environment
"$(dirname "$0")/utils/verify_patches.sh" || { echo "[FATAL] Patch verification failed!"; exit 1; }

INPUT_DATASET="${1:-$DATA_DIR}"
SCENE_NAME=$(basename "$INPUT_DATASET")

if [ -n "${2:-}" ]; then
    SOURCE_MODEL_NAME="$2"
    if [ -d "$SOURCE_MODEL_NAME" ]; then
        MODEL_DIR="$SOURCE_MODEL_NAME"
        SOURCE_MODEL_NAME=$(basename "$MODEL_DIR")
    elif [ -d "${OUTPUT_DIR}/${SCENE_NAME}/${SOURCE_MODEL_NAME}" ]; then
        MODEL_DIR="${OUTPUT_DIR}/${SCENE_NAME}/${SOURCE_MODEL_NAME}"
    else
        echo "[FATAL] Source Gaussian model directory not found: '$2' (checked as exact path and in ${OUTPUT_DIR}/${SCENE_NAME}/$2)" >&2
        echo "Usage: ./scripts/03c_mesh_tsdf.sh [dataset_path] [source_model_path_or_subdir]" >&2
        exit 1
    fi
else
    SOURCE_MODEL_NAME="2dgs"
    MODEL_DIR="${OUTPUT_DIR}/${SCENE_NAME}/2dgs"
    if [ ! -d "$MODEL_DIR" ]; then
        echo "[FATAL] Default 2DGS model directory not found at: $MODEL_DIR" >&2
        echo "Usage: ./scripts/03c_mesh_tsdf.sh [dataset_path] [source_model_path_or_subdir]" >&2
        exit 1
    fi
fi

MESH_OUTPUT_DIR="${OUTPUT_DIR}/${SCENE_NAME}/mesh/${SOURCE_MODEL_NAME}"
mkdir -p "$MESH_OUTPUT_DIR"

# Detect active SfM pose source dynamically
ACTIVE_SFM="unknown"
if [ -L "${INPUT_DATASET}/sparse/0" ]; then
    ACTIVE_SFM=$(readlink "${INPUT_DATASET}/sparse/0" | xargs basename)
fi

echo "Starting TSDF Mesh Extraction (Scene: $SCENE_NAME, Source Model: $MODEL_DIR, Active SfM: $ACTIVE_SFM)..."
VOXEL_SIZE="$TSDF_VOXEL_SIZE"
DEPTH_TRUNC="$TSDF_DEPTH_TRUNC"

# A PGSR model is told apart by its path below the scene directory; everything else is rendered as 2DGS
case "/${MODEL_DIR#"${OUTPUT_DIR}/${SCENE_NAME}/"}" in
    */pgsr*)
        ENGINE="Open3D TSDF Voxel Integration (PGSR)"
        RENDERER=(third_party/PGSR/render.py --max_depth "$DEPTH_TRUNC" --num_cluster 50)
        MESH_DIR="$MODEL_DIR/mesh" MESH_PATTERN="tsdf_fusion" ;;
    *)
        ENGINE="Open3D TSDF Voxel Integration (2DGS)"
        RENDERER=(third_party/2d-gaussian-splatting/render.py --depth_trunc "$DEPTH_TRUNC")
        MESH_DIR="$MODEL_DIR/train" MESH_PATTERN="fuse" ;;
esac

bench_start
python "${RENDERER[@]}" \
    -m "$MODEL_DIR" \
    --data_device "$DATA_DEVICE" \
    --skip_test \
    --voxel_size "$VOXEL_SIZE" \
    $([ "$MESH_PATTERN" = "fuse" ] && echo --skip_train)

# Locate and sync exported TSDF mesh to canonical 3DRC mesh path
EXPORTED_MESH=$(find "$MESH_DIR" -name "*${MESH_PATTERN}*_post.ply" 2>/dev/null | head -n 1 || true)
if [ -z "$EXPORTED_MESH" ]; then
    EXPORTED_MESH=$(find "$MESH_DIR" -name "*${MESH_PATTERN}*.ply" 2>/dev/null | head -n 1 || true)
fi

if [ -n "$EXPORTED_MESH" ] && [ -f "$EXPORTED_MESH" ]; then
    cp "$EXPORTED_MESH" "${MESH_OUTPUT_DIR}/tsdf_mesh.ply"
    echo "TSDF Mesh Extraction Completed!"
    echo "Canonical Mesh saved to: ${MESH_OUTPUT_DIR}/tsdf_mesh.ply"

    bench_record "tsdf_mesh" "$SCENE_NAME" "$MESH_OUTPUT_DIR" \
        "source_model=$SOURCE_MODEL_NAME" "voxel_size=$VOXEL_SIZE" "depth_trunc=$DEPTH_TRUNC" "active_sfm=$ACTIVE_SFM"

    # Dynamically record execution provenance metadata
    cat <<EOF > "$MESH_OUTPUT_DIR/pipeline_meta.json"
{
  "stage": "Stage 3 (Mesh Extraction)",
  "engine": "$ENGINE",
  "source_model_path": "$MODEL_DIR",
  "source_model_type": "$SOURCE_MODEL_NAME",
  "source_dataset": "$INPUT_DATASET",
  "active_sfm": "$ACTIVE_SFM",
  "voxel_size": $VOXEL_SIZE,
  "depth_trunc": $DEPTH_TRUNC,
  "timestamp": "$(date '+%Y-%m-%d %H:%M:%S')"
}
EOF
else
    echo "[FATAL] TSDF mesh extraction failed: No fused mesh found in $MESH_DIR" >&2
    exit 1
fi
