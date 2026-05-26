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

base_path=$(resolve_model_path "${BASE_MODEL}") || exit 1
ft_path=$(resolve_model_path "${FT_MODEL}") || exit 1

export BASE_MODEL_PATH="$base_path"
export FT_MODEL_PATH="$ft_path"

echo "=========================================="
echo "  Base : ${BASE_MODEL} → ${BASE_MODEL_PATH}"
echo "  FT   : ${FT_MODEL} → ${FT_MODEL_PATH}"
echo "  Data : ${DATA_PATH}"
echo "  Out  : ${OUTPUT_PATH}"
echo "  Layers: ${LAYERS:-36}"
echo "=========================================="

python /workspace/verl/evaluation/extract_steering_vector.py
