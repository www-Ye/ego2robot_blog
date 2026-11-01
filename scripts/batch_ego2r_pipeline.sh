#!/usr/bin/env bash
# Usage: bash scripts/batch_ego2r_pipeline.sh SPLIT_DIR [NUM_GPUS] [NUM_CPU_WORKERS]
# The main pipeline owns stage ordering, sharding and failure handling.
set -euo pipefail

SPLIT_DIR=${1:?Provide SPLIT_DIR from batch_ego2r_prepare.sh}
SPLIT_CONFIG=$(cd "$SPLIT_DIR" && pwd)/pipeline_config.yaml
PROJECT_DIR=$(cd "$(dirname "$0")/.." && pwd)
NUM_CPU_WORKERS=${3:-4}

if [[ -n ${2:-} ]]; then
    NUM_GPUS=$2
    [[ $NUM_GPUS =~ ^[1-9][0-9]*$ ]] || { echo "NUM_GPUS must be positive" >&2; exit 1; }
    if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
        IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
        (( NUM_GPUS <= ${#devices[@]} )) || { echo "Requested more GPUs than visible" >&2; exit 1; }
    else
        mapfile -t devices < <(seq 0 $((NUM_GPUS - 1)))
    fi
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${devices[*]:0:NUM_GPUS}")
    export CUDA_VISIBLE_DEVICES
fi

export MUJOCO_GL=${MUJOCO_GL:-${PYOPENGL_PLATFORM:-osmesa}}
export PYOPENGL_PLATFORM="$MUJOCO_GL"
cd "$PROJECT_DIR"
exec "${PYTHON:-python}" scripts/run_pipeline.py \
    --config "$SPLIT_CONFIG" \
    --mode depth_pose,hand,action,smoothing,arm_segmentation,hand_inpaint,robot_inpaint \
    --n-processes "$NUM_CPU_WORKERS" \
    --stage-n-processes depth_pose=1,hand=1,arm_segmentation=1,hand_inpaint=1
