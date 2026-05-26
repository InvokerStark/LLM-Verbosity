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

BASE_PATH=$(resolve_model_path "$MODEL") || exit 1

# 分析的维度 (可通过环境变量覆盖)
DIMS="${DIMS:-1838,2276}"

# RL 模型列表 (可通过环境变量覆盖, 逗号分隔)
FT_MODELS_STR="${FT_MODELS:-5875938-700,5888693-700}"
IFS=',' read -ra FT_MODELS <<< "${FT_MODELS_STR}"

echo "=========================================="
echo "  Magic Dims 语义解码分析"
echo "  BASE MODEL: ${MODEL} → ${BASE_PATH}"
echo "  DIMS:       ${DIMS}"
echo "  FT MODELS:  ${FT_MODELS_STR}"
echo "=========================================="

# 1. 先单独分析 base 模型
echo ""
echo ">>> 分析 Base 模型 lm_head..."
python /workspace/verl/evaluation/analyze_magic_dims.py \
    --model_path "${BASE_PATH}" \
    --dims "${DIMS}" \
    --top_k 30 \
    2>&1 | tee /workspace/verl/magic_dims_base.log

# 2. 逐个 FT 模型对比
for ft_model in "${FT_MODELS[@]}"; do
    FT_PATH=$(resolve_model_path "$ft_model") || continue
    echo ""
    echo ">>> 对比 Base vs ${ft_model} (${FT_PATH})..."
    python /workspace/verl/evaluation/analyze_magic_dims.py \
        --model_path "${BASE_PATH}" \
        --ft_path "${FT_PATH}" \
        --dims "${DIMS}" \
        --top_k 30 \
        2>&1 | tee /workspace/verl/magic_dims_vs_${ft_model}.log
done

echo ""
echo "=========================================="
echo "  分析完成! 日志文件:"
echo "    /workspace/verl/magic_dims_base.log"
for ft_model in "${FT_MODELS[@]}"; do
    echo "    /workspace/verl/magic_dims_vs_${ft_model}.log"
done
echo "=========================================="
