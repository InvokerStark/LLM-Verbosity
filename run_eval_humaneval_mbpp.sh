cd /workspace/verl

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

MODEL_DIRS=("/mnt/oss-write/opensource_models" "/mnt/oss-write/models" "/data/opensource_models" "/data/models")

resolve_model_path() {
    local name="$1"
    # Pattern: {task_id}-{step}  (e.g. 5877516-50)
    if [[ "$name" =~ ^([0-9]+)-([0-9]+)$ ]]; then
        local task_id="${BASH_REMATCH[1]}"
        local step="${BASH_REMATCH[2]}"
        # Try direct folder: models/{task_id}-{step}
        for base in "${MODEL_DIRS[@]}"; do
            [ -d "${base}/${task_id}-${step}" ] && echo "${base}/${task_id}-${step}" && return 0
        done
        # Try checkpoint folder: models/{task_id}/global_step_{step}
        for base in "${MODEL_DIRS[@]}"; do
            [ -d "${base}/${task_id}/global_step_${step}" ] && echo "${base}/${task_id}/global_step_${step}" && return 0
        done
        echo "ERROR: checkpoint '${name}' not found (tried {task_id}-{step} and {task_id}/global_step_*)" >&2
        return 1
    fi
    # Normal model name: case-insensitive search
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
    echo "ERROR: model '${name}' not found (case-insensitive) in ${MODEL_DIRS[*]}" >&2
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

IFS=',' read -ra tasks <<< "${TASKS}"
IFS=',' read -ra _raw_models <<< "${MODELS}"

# Expand range syntax: "5877516:50-700:50" → 5877516-50,5877516-100,...,5877516-700
# Also keeps plain entries: "5877516-50", "Qwen3-8B", "gemini-2.5-pro"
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
COMPRESS_RATES_LIST="${COMPRESS_RATES_LIST:-}"
echo "Expanded MODELS: ${models[*]}"
echo "OVERWRITE: ${OVERWRITE}"

if [ -n "$COMPRESS_RATES_LIST" ]; then
    rates_list=($COMPRESS_RATES_LIST)
else
    rates_list=("_single")
fi

for rates_entry in "${rates_list[@]}"; do

if [ "$rates_entry" != "_single" ]; then
    export COMPLEXITY_COMPRESS_RATES="$rates_entry"
    echo ""
    echo "############################################"
    echo "# COMPLEXITY_COMPRESS_RATES: ${COMPLEXITY_COMPRESS_RATES}"
    echo "############################################"
fi

for model_name in "${models[@]}"; do
    for task in "${tasks[@]}"; do
        DATA_PATH=$(resolve_data_path "${TASK_DATA[$task]}") || continue
        export DATA_PATH
        if [ -n "$COMPLEXITY_COMPRESS_RATES" ]; then
            _suffix="${COMPLEXITY_COMPRESS_RATES//:/}"
            _suffix="${_suffix//,/_}"
        else
            _suffix="crl"
        fi
        export OUTPUT_JSON="${OUTPUT_DIR}/${task}_${model_name}_${_suffix}.json"
        echo "=========================================="
        echo "  Task : $task"
        echo "  Model: $model_name"
        echo "  Rate : ${COMPLEXITY_COMPRESS_RATES:-none}"
        echo "  Out  : $OUTPUT_JSON"
        echo "=========================================="
        if [ "$OVERWRITE" != "true" ] && [ -f "$OUTPUT_JSON" ]; then
            echo "  SKIP: $OUTPUT_JSON already exists (set OVERWRITE=true to re-run)"
            continue
        fi
        if is_api_model "$model_name"; then
            export API_MODEL="$model_name"
            python /workspace/verl/evaluation/eval_humaneval_mbpp_api.py
        else
            model_path=$(resolve_model_path "$model_name") || continue
            export MODEL_PATH="$model_path"
            python /workspace/verl/evaluation/eval_humaneval_mbpp.py
        fi
    done
done
done
