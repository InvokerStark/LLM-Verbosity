#!/bin/bash
set -euo pipefail
cd /workspace/verl

MODEL_DIRS=("/mnt/oss-write/opensource_models" "/mnt/oss-write/models" "/data/opensource_models" "/data/models")

resolve_model_path() {
    local name="$1"
    if [[ "$name" =~ ^([0-9]+)-([0-9]+)$ ]]; then
        local task_id="${BASH_REMATCH[1]}"
        local step="${BASH_REMATCH[2]}"
        for base in "${MODEL_DIRS[@]}"; do
            [ -d "${base}/${task_id}-${step}" ] && echo "${base}/${task_id}-${step}" && return 0
        done
        for base in "${MODEL_DIRS[@]}"; do
            [ -d "${base}/${task_id}/global_step_${step}" ] && echo "${base}/${task_id}/global_step_${step}" && return 0
        done
        echo "ERROR: checkpoint '${name}' not found" >&2
        return 1
    fi
    local name_lower="${name,,}"
    for base in "${MODEL_DIRS[@]}"; do
        for dir in "${base}"/*/; do
            [ -d "$dir" ] || continue
            dirname=$(basename "$dir")
            if [ "${dirname,,}" = "$name_lower" ]; then
                echo "${dir%/}"
                return 0
            fi
        done
    done
    echo "ERROR: model '${name}' not found in ${MODEL_DIRS[*]}" >&2
    return 1
}

MODEL="${MODEL:?Error: MODEL must be set (e.g. Qwen3-8B)}"
FT_MODEL="${FT_MODEL:-}"
STEERING_CONFIGS="${STEERING_CONFIGS:?Error: STEERING_CONFIGS must be set}"
TASKS="${TASKS:-humanevalplus}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/evaluation}"
VERL_ROOT="${VERL_ROOT:-/workspace/verl}"

declare -A TASK_DATA
TASK_DATA[humaneval]="/data/dataset/humaneval/humaneval-python.parquet"
TASK_DATA[humanevalplus]="/data/dataset/humanevalplus/humanevalplus-python.parquet"
TASK_DATA[humanevalplus-cr]="/data/dataset/humanevalplus/humanevalplus-cr-python.parquet"
TASK_DATA[mbpp]="/data/dataset/mbpp/mbpp-python.parquet"
TASK_DATA[mbppplus]="/data/dataset/mbppplus/mbppplus-python.parquet"
TASK_DATA[mbppplus-format]="/data/dataset/mbppplus-format/mbppplus-format-python.parquet"
TASK_DATA[mbppplus-format-cr]="/data/dataset/mbppplus-format/mbppplus-format-cr-python.parquet"

resolve_data_path() {
    local primary="$1"
    [ -f "$primary" ] && echo "$primary" && return 0
    local fallback="${primary/\/mnt\/oss-write\/users\//\/mnt\/group\/}"
    [ -f "$fallback" ] && echo "$fallback" && return 0
    echo "ERROR: data file not found: $primary (also tried $fallback)" >&2
    return 1
}

MODEL_PATH=$(resolve_model_path "$MODEL") || exit 1

FT_MODEL_PATH=""
if [ -n "$FT_MODEL" ]; then
    FT_MODEL_PATH=$(resolve_model_path "$FT_MODEL") || exit 1
fi

export MODEL_PATH
export FT_MODEL_PATH
export VERL_ROOT
export STEERING_CONFIGS
export MODEL_NAME="${MODEL}"
export FT_DEVICE="${FT_DEVICE:-cpu}"
export N_SAMPLES="${N_SAMPLES:-1}"
export TEMPERATURE="${TEMPERATURE:-0.85}"
export TOP_P="${TOP_P:-1.0}"
export MAX_TOKENS="${MAX_TOKENS:-20480}"
export OVERWRITE="${OVERWRITE:-false}"
NUM_GPUS="${NUM_GPUS:-1}"

IFS=',' read -ra task_list <<< "${TASKS}"

for task in "${task_list[@]}"; do
    DATA_PATH=$(resolve_data_path "${TASK_DATA[$task]}") || continue
    export DATA_PATH
    export OUTPUT_DIR
    export TASK_NAME="${task}"

    echo "=========================================="
    echo "  Per-Problem Steering Evaluation"
    echo "  TASK:         ${task}"
    echo "  BASE MODEL:   ${MODEL} → ${MODEL_PATH}"
    echo "  FT MODEL:     ${FT_MODEL} → ${FT_MODEL_PATH}"
    echo "  FT DEVICE:    ${FT_DEVICE}"
    echo "  DATA:         ${DATA_PATH}"
    echo "  CONFIGS:      ${STEERING_CONFIGS}"
    echo "  OUTPUT_DIR:   ${OUTPUT_DIR}"
    echo "  NUM_GPUS:     ${NUM_GPUS}"
    echo "=========================================="

    if [ "${NUM_GPUS}" -gt 1 ]; then
        pids=()
        for ((rank=0; rank<NUM_GPUS; rank++)); do
            RANK=$rank WORLD_SIZE=$NUM_GPUS CUDA_VISIBLE_DEVICES=$rank \
                python /workspace/verl/evaluation/eval_per_problem_steering.py &
            pids+=($!)
        done
        failed=0
        for pid in "${pids[@]}"; do
            wait "$pid" || ((failed++))
        done
        if [ "$failed" -gt 0 ]; then
            echo "WARNING: ${failed}/${NUM_GPUS} workers failed"
        fi
        python /workspace/verl/evaluation/merge_pps_results.py
    else
        python /workspace/verl/evaluation/eval_per_problem_steering.py
    fi
done
