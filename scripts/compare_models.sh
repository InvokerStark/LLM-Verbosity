#!/bin/bash
# 通过环境变量传参:
#   BASE_MODEL: base 模型目录
#   TRAINED_MODELS: 逗号分隔的训练后模型目录列表
# 也支持命令行: bash compare_models.sh <base> <trained_1> [trained_2] ...

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PLOT_DIR="${PLOT_DIR:-/workspace/verl/plots}"
mkdir -p "${PLOT_DIR}"

if [ -n "${BASE_MODEL}" ] && [ -n "${TRAINED_MODELS}" ]; then
    BASE=${BASE_MODEL}
    IFS=',' read -ra MODELS <<< "${TRAINED_MODELS}"
else
    ARGS=()
    for arg in "$@"; do
        [[ "$arg" != ++* ]] && ARGS+=("$arg")
    done
    if [ ${#ARGS[@]} -ge 2 ]; then
        BASE=${ARGS[0]}
        MODELS=("${ARGS[@]:1}")
    else
        echo "用法: 设置环境变量 BASE_MODEL 和 TRAINED_MODELS（逗号分隔）"
        echo "  或: $0 <base_model_dir> <trained_1> [trained_2] ..."
        exit 1
    fi
fi

echo "Base model: ${BASE}"
echo "Trained models: ${MODELS[*]}"
echo "Plot output dir: ${PLOT_DIR}"
echo ""

for trained in "${MODELS[@]}"; do
    # 从路径提取名字用于图片文件名
    plot_name=$(echo "$trained" | tr '/' '_' | sed 's/^_//;s/_$//')
    plot_path="${PLOT_DIR}/${plot_name}.png"

    echo "================================================================"
    echo "Comparing: ${trained} vs base"
    echo "================================================================"
    python3 "${SCRIPT_DIR}/compare_model_params.py" \
        --base "$BASE" \
        --trained "$trained" \
        --plot "$plot_path"
    echo ""
done

echo "All plots saved to: ${PLOT_DIR}"
