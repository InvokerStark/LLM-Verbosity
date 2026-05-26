set -ex
set -o pipefail

MODEL_PATH="${MODEL_PATH:?Error: MODEL_PATH must be set}"
INPUT_PATH="${INPUT_PATH:?Error: INPUT_PATH must be set}"
OUTPUT_PATH="${OUTPUT_PATH:-/data/test_pass_ratio_results.csv}"

N_SAMPLES="${N_SAMPLES:-32}"
N_ROLLOUTS="${N_ROLLOUTS:-8}"
TP_SIZE="${TP_SIZE:-8}"
MAX_TOKENS="${MAX_TOKENS:-20480}"

echo "================================="
echo "test_pass_ratio_parsing"
echo "MODEL_PATH:   ${MODEL_PATH}"
echo "INPUT_PATH:   ${INPUT_PATH}"
echo "OUTPUT_PATH:  ${OUTPUT_PATH}"
echo "N_SAMPLES:    ${N_SAMPLES}"
echo "N_ROLLOUTS:   ${N_ROLLOUTS}"
echo "TP_SIZE:      ${TP_SIZE}"
echo "================================="

# Verify paths exist
ls -la "${INPUT_PATH}"
ls -ld "${MODEL_PATH}"

export N_SAMPLES N_ROLLOUTS TP_SIZE MAX_TOKENS INPUT_PATH OUTPUT_PATH MODEL_PATH
export VLLM_WORKER_MULTIPROC_METHOD=spawn

mkdir -p /model_dir

python3 examples/data_preprocess/test_pass_ratio_parsing.py 2>&1 | tee /model_dir/test_pass_ratio.log
