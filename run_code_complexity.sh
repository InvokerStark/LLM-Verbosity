set -o pipefail

TASK_TYPE="${TASK_TYPE:-master}"
MODEL_PATH="${MODEL_PATH:?Error: MODEL_PATH must be set}"
DATA_PATH="${DATA_PATH:?Error: DATA_PATH must be set}"
RESUME_MODEL_PATH="${RESUME_MODEL_PATH:-}"
TRAIN_FILE="${TRAIN_FILE:-train.parquet}"
TEST_FILE="${TEST_FILE:-test.parquet}"

# Parse extra args from ARG_PACKS (comma-separated files) and CLI
ARG_PACKS="${ARG_PACKS:-}"
USE_HYDRA=1

if [ -z "$ARG_PACKS" ]; then
    echo "ARG_PACKS is not set, no extra parameter file provided."
    arg_pack_files=()
else
    IFS=',' read -r -a arg_pack_files <<< "$ARG_PACKS"
fi

_EXTRA_ARGS=()
for file in "${arg_pack_files[@]}"; do
    if [ ! -f "$file" ]; then
        echo "Args pack file not found: $file"
        continue
    fi
    while IFS= read -r line || [ -n "$line" ]; do
        if [[ -z "$line" || "$line" =~ ^[[:space:]]*# ]]; then
            continue
        fi
        if [ "${USE_HYDRA}" -ne "0" ] && [[ $line == --* ]]; then
            _EXTRA_ARGS+=( "++${line:2}" )
        else
            _EXTRA_ARGS+=( "$line" )
        fi
    done < "$file"
done

for arg in "$@"; do
    if [ "${USE_HYDRA}" -ne "0" ] && [[ $arg == --* ]]; then
        _EXTRA_ARGS+=( "++${arg:2}" )
    else
        _EXTRA_ARGS+=( "$arg" )
    fi
done

echo "================================="
echo "Code Complexity Compression Training"
echo "MODEL_PATH:  ${MODEL_PATH}"
echo "DATA_PATH:   ${DATA_PATH}"
echo "TRAIN_FILE:  ${TRAIN_FILE}"
echo "TEST_FILE:   ${TEST_FILE}"
echo "Parsed _EXTRA_ARGS:"
for arg in "${_EXTRA_ARGS[@]}"; do
    echo "  $arg"
done
echo "================================="

if [ -n "$INSTALL_EXTRA_REQS" ] && [ -f "$INSTALL_EXTRA_REQS" ]; then
    echo "Installing requirements from $INSTALL_EXTRA_REQS"
    pip install -r $INSTALL_EXTRA_REQS -i https://pypi.org/simple
fi

export NCCL_TIMEOUT=7200

# S3 fallback base paths
S3_DATA_BASE="s3://bucket/data"
S3_MODEL_BASE="s3://bucket/model"

# --- Data: local first, fallback to S3 ---
if [ -f "${DATA_PATH}/${TRAIN_FILE}" ]; then
    echo "Using local data: ${DATA_PATH}/${TRAIN_FILE}"
else
    DATA_NAME=$(basename "${DATA_PATH}")
    S3_DATA_DIR="${S3_DATA_BASE}/${DATA_NAME}"
    echo "Local data not found, downloading from S3..."
    echo "  ${S3_DATA_DIR}/${TRAIN_FILE} -> ${DATA_PATH}/${TRAIN_FILE}"
    mkdir -p "${DATA_PATH}"
    python3 verl/utils/transfer.py \
        --config=/workspace/verl/credentials.toml \
        --source="${S3_DATA_DIR}/${TRAIN_FILE}" \
        --dest="${DATA_PATH}/${TRAIN_FILE}"
    if [ -n "${TEST_FILE}" ]; then
        echo "  ${S3_DATA_DIR}/${TEST_FILE} -> ${DATA_PATH}/${TEST_FILE}"
        python3 verl/utils/transfer.py \
            --config=/workspace/verl/credentials.toml \
            --source="${S3_DATA_DIR}/${TEST_FILE}" \
            --dest="${DATA_PATH}/${TEST_FILE}"
    fi
    if [ ! -f "${DATA_PATH}/${TRAIN_FILE}" ]; then
        echo "Error: Failed to download training file from ${S3_DATA_DIR}/${TRAIN_FILE}"
        exit 1
    fi
fi

# --- Model: local first, fallback to S3 ---
if [ -d "${MODEL_PATH}" ]; then
    echo "Using local model: ${MODEL_PATH}"
else
    MODEL_NAME=$(basename "${MODEL_PATH}")
    S3_MODEL_DIR="${S3_MODEL_BASE}/${MODEL_NAME}"
    echo "Local model not found, downloading from S3..."
    echo "  ${S3_MODEL_DIR} -> ${MODEL_PATH}"
    python3 verl/utils/transfer.py \
        --config=/workspace/verl/credentials.toml \
        --source="${S3_MODEL_DIR}" \
        --dest="${MODEL_PATH}"
    if [ ! -d "${MODEL_PATH}" ]; then
        echo "Error: Failed to download model from ${S3_MODEL_DIR}"
        exit 1
    fi
fi

# --- Checkpoint: download from S3 and resume ---
if [ -n "$RESUME_MODEL_PATH" ]; then
    LOCAL_CKPT_PATH="/workspace/checkpoints/${RESUME_MODEL_PATH}"
    if [ ! -d "$LOCAL_CKPT_PATH" ]; then
        S3_CKPT_PATH="s3://bucket/models/${RESUME_MODEL_PATH}"
        echo "Downloading checkpoint from S3..."
        echo "  ${S3_CKPT_PATH} -> ${LOCAL_CKPT_PATH}"
        python3 verl/utils/transfer.py \
            --config=/workspace/verl/credentials.toml \
            --source="${S3_CKPT_PATH}" \
            --dest="${LOCAL_CKPT_PATH}"
        if [ ! -d "$LOCAL_CKPT_PATH" ]; then
            echo "Error: Failed to download checkpoint from ${S3_CKPT_PATH}"
            exit 1
        fi
    fi
    LATEST_STEP=$(cat "${LOCAL_CKPT_PATH}/latest_checkpointed_iteration.txt" 2>/dev/null || echo "?")
    echo "Resuming from checkpoint: ${LOCAL_CKPT_PATH} (step ${LATEST_STEP})"
    if [ "${RESUME_CLEAN_DATA:-false}" = "true" ]; then
        find "${LOCAL_CKPT_PATH}" -name "data.pt" -delete 2>/dev/null && \
            echo "  Removed data.pt (dataloader state) — will read new dataset from beginning"
    else
        echo "  Keeping data.pt (preserving lambda / dataloader state)"
    fi
    _EXTRA_ARGS+=( "++trainer.resume_from_path=True" )
    _EXTRA_ARGS+=( "++trainer.resume_mode=${LOCAL_CKPT_PATH}" )
fi

# Skip Ray setup - connect to existing cluster managed by the infrastructure
echo "Skipping Ray setup, will connect to existing Ray cluster."

if [ "${TASK_TYPE}" == "master" ]; then
    export WANDB_MODE="offline"
    python3 -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        data.train_files="${DATA_PATH}/${TRAIN_FILE}" \
        data.val_files="${DATA_PATH}/${TEST_FILE}" \
        data.train_batch_size=32 \
        data.val_batch_size=32 \
        data.max_prompt_length=2048 \
        data.max_response_length=8192 \
        data.shuffle=False \
        data.filter_overlong_prompts=True \
        actor_rollout_ref.model.path=$MODEL_PATH \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.ppo_mini_batch_size=256 \
        actor_rollout_ref.actor.use_dynamic_bsz=True \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.001 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.actor.clip_ratio_low=0.2 \
        actor_rollout_ref.actor.clip_ratio_high=0.28 \
        actor_rollout_ref.actor.entropy_coeff=0.001 \
        actor_rollout_ref.actor.grad_clip=1.0 \
        actor_rollout_ref.actor.use_token_level_loss=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
        actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
        actor_rollout_ref.rollout.n=32 \
        actor_rollout_ref.rollout.temperature=1.0 \
        actor_rollout_ref.rollout.top_k=-1 \
        actor_rollout_ref.rollout.top_p=1.0 \
        actor_rollout_ref.rollout.enable_chunked_prefill=True \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        algorithm.kl_ctrl.kl_coef=0.001 \
        custom_reward_function.overlong_buffer.enable=False \
        reward_model.reward_manager=prime \
        reward_model.prime_num_processes=32 \
        reward_model.prime_batch_size=512 \
        reward_model.use_llm_verify=False \
        trainer.critic_warmup=0 \
        trainer.logger=['console','tensorboard'] \
        trainer.project_name='GRPO_CODE_COMPLEXITY' \
        trainer.experiment_name='code_complexity' \
        trainer.n_gpus_per_node=8 \
        trainer.nnodes=4 \
        trainer.default_hdfs_dir=null \
        trainer.save_freq=200 \
        trainer.test_freq=50 \
        trainer.total_epochs=1 \
        trainer.val_before_train=True \
        "${_EXTRA_ARGS[@]}" \
        +hydra.job.config.allow_unknown_args=True 2>&1 | tee /model_dir/code_complexity_grpo.log
else
    sleep infinity
fi
