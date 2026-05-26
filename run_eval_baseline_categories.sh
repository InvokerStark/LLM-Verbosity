#!/bin/bash
# Run four-category baseline evaluation for code generation.
#
# Usage:
#   CATEGORY=1 MODELS=Qwen3-8B,Qwen3-14B TASKS=humanevalplus,mbppplus-format \
#     bash run_eval_baseline_categories.sh
#
# Environment variables:
#   CATEGORY      — 1/2/3/4 (required)
#   TASKS         — comma-separated benchmark names (default: humanevalplus,mbppplus-format)
#   MODELS        — comma-separated model names or range syntax (e.g. "Qwen3-8B,gpt-5")
#   BEST_OF_N     — N for category 3 (default: 8)
#   ENABLE_THINKING — true/false (default: true)
#   OUTPUT_DIR    — output directory (default: /data/evaluation-baseline)
#   OVERWRITE     — true/false (default: false)
#   Other env vars are passed through (TEMPERATURE, TOP_P, MAX_TOKENS, etc.)

cd /workspace/verl

declare -A TASK_DATA
TASK_DATA[humaneval]="/data/dataset/humaneval/humaneval-python.parquet"
TASK_DATA[humanevalplus]="/data/dataset/humanevalplus/humanevalplus-python.parquet"
TASK_DATA[mbpp]="/data/dataset/mbpp/mbpp-python.parquet"
TASK_DATA[mbppplus]="/data/dataset/mbppplus/mbppplus-python.parquet"
TASK_DATA[mbppplus-format]="/data/dataset/mbppplus-format/mbppplus-format-python.parquet"

_RAW_CATEGORIES="${CATEGORIES:-${CATEGORY:-}}"
[ -z "$_RAW_CATEGORIES" ] && echo "ERROR: CATEGORY or CATEGORIES must be set (1/2/3/4)" >&2 && exit 1
OUTPUT_DIR="${OUTPUT_DIR:-/data/evaluation-baseline}"

resolve_data_path() {
    local primary="$1"
    [ -f "$primary" ] && echo "$primary" && return 0
    local fallback="${primary/\/mnt\/oss-write\/users\//\/mnt\/group\/}"
    [ -f "$fallback" ] && echo "$fallback" && return 0
    echo "ERROR: data file not found: $primary (also tried $fallback)" >&2
    return 1
}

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

API_MODELS="deepseek-v3 deepseek-v3.1 deepseek-v3.1-250821 deepseek-v4-flash deepseek-v4-pro qwen3-235b-a22b gemini-2.5-flash gemini-2.5-flash-lite gemini-2.5-pro gemini-3.0-flash gemini-3.1-pro gpt-4o gpt-5 gpt-5.5 claude-4.1-opus claude-4.1-opus-uncensored claude-4.6-opus"

is_api_model() {
    local name="$1"
    for m in $API_MODELS; do
        [ "$m" = "$name" ] && return 0
    done
    return 1
}

IFS=',' read -ra tasks <<< "${TASKS:-humanevalplus,mbppplus-format}"
IFS=',' read -ra _raw_models <<< "${MODELS}"

models=()
for entry in "${_raw_models[@]}"; do
    if [[ "$entry" =~ ^([0-9]+):([0-9]+)-([0-9]+):([0-9]+)$ ]]; then
        tid="${BASH_REMATCH[1]}"
        start="${BASH_REMATCH[2]}"
        end="${BASH_REMATCH[3]}"
        inc="${BASH_REMATCH[4]}"
        for ((s=start; s<=end; s+=inc)); do
            models+=("${tid}-${s}")
        done
    else
        models+=("$entry")
    fi
done

OVERWRITE="${OVERWRITE:-false}"
export ENABLE_THINKING="${ENABLE_THINKING:-true}"
export BEST_OF_N="${BEST_OF_N:-8}"

IFS=',' read -ra _categories <<< "$_RAW_CATEGORIES"
echo "Categories: ${_categories[*]}"
echo "Models: ${models[*]}"
echo "Tasks: ${tasks[*]}"
echo "OVERWRITE: ${OVERWRITE}"
echo "ENABLE_THINKING: ${ENABLE_THINKING}"

for CATEGORY in "${_categories[@]}"; do
export CATEGORY
echo ""
echo "############################################"
echo "# Category: ${CATEGORY}"
echo "############################################"
[ "$CATEGORY" = "3" ] && echo "BEST_OF_N: ${BEST_OF_N}"

for model_name in "${models[@]}"; do
    for task in "${tasks[@]}"; do
        DATA_PATH=$(resolve_data_path "${TASK_DATA[$task]}") || continue
        export DATA_PATH

        suffix="cat${CATEGORY}"
        [ "$CATEGORY" = "3" ] && suffix="cat3_n${BEST_OF_N}"
        export OUTPUT_JSON="${OUTPUT_DIR}/${task}_${model_name}_${suffix}.json"

        echo "=========================================="
        echo "  Task    : $task"
        echo "  Model   : $model_name"
        echo "  Category: $CATEGORY"
        echo "  Out     : $OUTPUT_JSON"
        echo "=========================================="

        if [ "$OVERWRITE" != "true" ] && [ -f "$OUTPUT_JSON" ]; then
            echo "  SKIP: $OUTPUT_JSON already exists (set OVERWRITE=true to re-run)"
            continue
        fi

        if is_api_model "$model_name"; then
            export API_MODEL="$model_name"
            python /workspace/verl/evaluation/eval_baseline_categories.py
        else
            model_path=$(resolve_model_path "$model_name") || continue
            export MODEL_PATH="$model_path"
            python /workspace/verl/evaluation/eval_baseline_categories_local.py
        fi
    done
done
done
