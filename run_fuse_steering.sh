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

if [ -z "$STEERING_LAYER" ]; then
    echo "ERROR: STEERING_LAYER not set" >&2
    exit 1
fi
if [ -z "$STEERING_DIMS" ]; then
    echo "ERROR: STEERING_DIMS not set" >&2
    exit 1
fi
if [ -z "$STEERING_ALPHA" ]; then
    echo "ERROR: STEERING_ALPHA not set" >&2
    exit 1
fi
if [ -z "$STEERING_VEC_PATH" ]; then
    echo "ERROR: STEERING_VEC_PATH not set" >&2
    exit 1
fi

model_path=$(resolve_model_path "${MODEL}") || exit 1
export MODEL_PATH="$model_path"

echo "=========================================="
echo "  Fuse Steering Vector"
echo "  Model : ${MODEL} → ${MODEL_PATH}"
echo "  Vector: ${STEERING_VEC_PATH}"
echo "  Layer : ${STEERING_LAYER}"
echo "  Dims  : ${STEERING_DIMS}"
echo "  Alpha : ${STEERING_ALPHA}"
echo "  Output: ${OUTPUT_MODEL_PATH}"
echo "=========================================="

python /workspace/verl/evaluation/fuse_steering_vector.py
