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
MODEL_PATH=$(resolve_model_path "$MODEL") || exit 1

DIMS="${DIMS:-1838,2276}"
LAYERS="${LAYERS:-0-35}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/analysis}"
CODE_SOURCE="${CODE_SOURCE:-}"

# 找数据文件
DATA_CANDIDATES=(
    "/data/dataset/humanevalplus/humanevalplus-python.parquet"
    "/data/dataset/humanevalplus/humanevalplus-python.parquet"
)
DATA_PATH=""
for f in "${DATA_CANDIDATES[@]}"; do
    [ -f "$f" ] && DATA_PATH="$f" && break
done
[ -z "$DATA_PATH" ] && echo "ERROR: 未找到 humanevalplus parquet" && exit 1

# 找 code_source 文件
CODE_SOURCE_ARG=""
if [ -n "$CODE_SOURCE" ]; then
    if [ -f "$CODE_SOURCE" ]; then
        CODE_SOURCE_ARG="--code_source ${CODE_SOURCE}"
    else
        # 尝试在 evaluation-baseline 目录找
        for base in "/data/evaluation-baseline" "/data/evaluation-baseline"; do
            if [ -f "${base}/${CODE_SOURCE}" ]; then
                CODE_SOURCE_ARG="--code_source ${base}/${CODE_SOURCE}"
                break
            fi
        done
        if [ -z "$CODE_SOURCE_ARG" ]; then
            echo "WARNING: CODE_SOURCE '${CODE_SOURCE}' not found, running without code"
        fi
    fi
fi

OUTPUT_FILE="${OUTPUT_DIR}/dim_activations_${MODEL}_withcode.json"

echo "=========================================="
echo "  逐 Token 维度激活分析 (prompt + code)"
echo "  MODEL:       ${MODEL} → ${MODEL_PATH}"
echo "  DIMS:        ${DIMS}"
echo "  LAYERS:      ${LAYERS}"
echo "  DATA:        ${DATA_PATH}"
echo "  CODE_SOURCE: ${CODE_SOURCE:-none}"
echo "  OUTPUT:      ${OUTPUT_FILE}"
echo "=========================================="

python /workspace/verl/evaluation/analyze_dim_activations.py \
    --model_path "${MODEL_PATH}" \
    --data_path "${DATA_PATH}" \
    --dims "${DIMS}" \
    --layers "${LAYERS}" \
    --output "${OUTPUT_FILE}" \
    ${CODE_SOURCE_ARG} \
    2>&1 | tee /workspace/verl/dim_activations_analysis.log

echo ""
echo "=========================================="
echo "  分析完成!"
echo "  日志: /workspace/verl/dim_activations_analysis.log"
echo "  数据: ${OUTPUT_FILE}"
echo "=========================================="
