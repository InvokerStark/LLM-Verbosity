#!/bin/bash
set -eux

cd /workspace/verl
# pip install cognitive_complexity radon -i https://pypi.org/simple

export VLLM_WORKER_MULTIPROC_METHOD=spawn
python examples/data_preprocess/rollout.py
