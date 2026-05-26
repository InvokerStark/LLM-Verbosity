# Copyright 2024 PRIME team and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
import torch
from verl import DataProto
from verl.utils.reward_score import _default_compute_score
# from verl.utils.global_config import get_config_obj  # removed for anonymization
import time


@asynccontextmanager
async def managed_process_pool(max_workers: int):
    """安全地管理进程池的生命周期

    Args:
        max_workers: 最大工作进程数

    Yields:
        ProcessPoolExecutor: 进程池执行器
    """
    executor = ProcessPoolExecutor(max_workers=max_workers)
    try:
        yield executor
    except Exception as e:
        print(f"Process pool error: {e}")
        raise
    finally:
        print("Shutting down process pool...")
        for pid, proc in executor._processes.items():
            try:
                proc.kill()
                print(f"Killed process {pid}")
            except Exception as kill_err:
                print(f"Failed to kill process {pid}: {kill_err}")
        executor.shutdown(wait=False)
        print("Process pool shutdown completed")


async def single_compute_score(evaluation_func, completion, reference, task, task_extra_info, executor, timeout=300.):
    loop = asyncio.get_running_loop()
    try:
        result = await asyncio.wait_for(
            loop.run_in_executor(
                executor,
                partial(evaluation_func, task, completion, reference, task_extra_info)
            ),
            timeout=timeout
        )

        # 处理结果
        if isinstance(result, tuple):
            # score, token_diff, format_bool, logs = result
            score, think_budget_ratio, think_length_success, answer_change_ratio, answer_length_success, logs = result
            print("index_prime_long2short think_budget_ratio", think_budget_ratio)
            if logs:
                print(f"[Evaluation Logs]\n{logs}")
        else:
            score = result
            # token_diff = 0
            # format_bool = False
            think_budget_ratio = 0.0
            think_length_success = False
            answer_change_ratio = 0.0
            answer_length_success = False

        return float(score), think_budget_ratio, think_length_success, answer_change_ratio, answer_length_success  # 确保返回浮点数
    except asyncio.TimeoutError:
        print(f"Timeout occurred for completion: {completion}")
        # return 0.0, 0, False  # Default value for timed-out rows
        return 0.0, 0.0, False, 0.0, False  # Default value for timed-out rows
    except Exception as e:
        print(f"Error processing completion: {completion}, Error: {e}")
        # return 0.0, 0, False  # Default value for failed rows
        return 0.0, 0.0, False, 0.0, False  # Default value for failed rows


async def parallel_compute_score_async(evaluation_func,
                                       completions,
                                       references,
                                       tasks,
                                       extra_info=None,
                                       num_processes=64):
    scores = []
    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        if extra_info is None:
            extra_info = [None] * len(tasks)
        # Create tasks for all rows
        tasks_async = [
            single_compute_score(evaluation_func, completion, reference, task, task_extra_info, executor, timeout=300.)
            for completion, reference, task, task_extra_info in zip(completions, references, tasks, extra_info)
        ]
        # to prevent very occasional starvation caused by some anomalous programs ( like infinite loop ), the exceptions in async programs will instantly halt the evaluation, and all summoned processes will be killed.
        try:
            results = await asyncio.gather(*tasks_async, return_exceptions=False)
        except:
            for pid, proc in executor._processes.items():
                try:
                    proc.kill()
                except Exception as kill_err:
                    print('shut down failed: ' + str(kill_err))
            raise

    # 处理结果，因为 single_compute_score 始终返回 float 类型，所以直接添加
    for result in results:
        # 如果结果为 None 或异常则返回默认值 0.0，否则直接添加结果
        if result is None or isinstance(result, Exception):
            # scores.append((0.0, 0, False))
            print("结果为 None 或异常则返回默认值 0.0")
            scores.append((0.0, 0.0, False, 0.0, False))
        else:
            print("index_prime_long2short result", result)
            scores.append(result)
    return scores


class PrimeLong2ShortRewardManager:
    """
    The Reward Manager used in https://github.com/PRIME-RL/PRIME
    """

    def __init__(self, tokenizer, num_examine, compute_score=None) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = _default_compute_score
        whole_config = get_config_obj()
        self.prime_num_processes = whole_config.reward_model.prime_num_processes

    def __call__(self, data: DataProto):
        """We will expand this function gradually based on the available datasets"""

        # data.save_to_disk(f"/workspace/verl/prime_data_proto_{time.time()}.pkl")

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        # token_diff_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        # format_bool_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        think_budget_ratio_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        think_length_success_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.bool)
        answer_change_ratio_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        answer_length_success_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.bool)

        already_print_data_sources = {}

        # batched scoring
        prompt_ids = data.batch['prompts']
        prompt_length = prompt_ids.shape[-1]

        response_ids = data.batch['responses']
        valid_response_length = data.batch['attention_mask'][:, prompt_length:].sum(dim=-1)
        response_str = self.tokenizer.batch_decode(response_ids, skip_special_tokens=True)
        ground_truth = response_ids
        data_sources = data.non_tensor_batch['data_source']
        extra_info = data.non_tensor_batch.get('extra_info', [None] * len(data_sources))

        assert len(response_str) == len(ground_truth) == len(data_sources) == len(extra_info)
        try:
            scores = asyncio.run(
                parallel_compute_score_async(self.compute_score,
                                             response_str,
                                             ground_truth,
                                             data_sources,
                                             extra_info,
                                             num_processes=self.prime_num_processes))
        except asyncio.TimeoutError as e:
            print('Global timeout in reward computing! Setting all as 0.')
            scores = [0. for _ in range(len(response_str))]
        except Exception as e:
            print(f"Unexpected error in batched reward computing. Setting all as 0.: {e}")
            scores = [0. for _ in range(len(response_str))]

        for i in range(len(data)):
            data_source = data_sources[i]
            # print("index_prime_long2short scores", scores[i])
            # print("index_prime_long2short valid_response_length", valid_response_length[i])
            # reward_tensor[i, valid_response_length[i].item() - 1], token_diff_tensor[i, valid_response_length[i].item() - 1], format_bool_tensor[i, valid_response_length[i].item() - 1] = scores[i]
            reward_tensor[i, valid_response_length[i].item() - 1], think_budget_ratio_tensor[i, valid_response_length[i].item() - 1], think_length_success_tensor[i, valid_response_length[i].item() - 1], answer_change_ratio_tensor[i, valid_response_length[i].item() - 1], answer_length_success_tensor[i, valid_response_length[i].item() - 1] = scores[i]
            # print("index_prime_long2short reward_tensor", reward_tensor)
            # print("index_prime_long2short reward_tensor.shape", reward_tensor.shape)  # [98, 16384]
            # print(reward_tensor.sum(-1))
            # print(torch.mean(reward_tensor.sum(-1)).detach().item())
            # print("index_prime_long2short think_budget_ratio_tensor", think_budget_ratio_tensor)
            # print("index_prime_long2short think_budget_ratio_tensor.shape", think_budget_ratio_tensor.shape)
            # print(think_budget_ratio_tensor.sum(-1))
            # print(torch.mean(think_budget_ratio_tensor.sum(-1)).detach().item())

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print("[Response]", response_str[i])

        # return reward_tensor, token_diff_tensor, format_bool_tensor
        return reward_tensor, think_budget_ratio_tensor, think_length_success_tensor, answer_change_ratio_tensor, answer_length_success_tensor


"""
python3 verl/utils/transfer.py \
    --config=/workspace/verl/credentials.toml \
    --source=s3://llm-data/benjamin/debug/prime_data_protos \
    --dest=/workspace/verl/prime_data_protos

python3 verl/utils/transfer.py \
    --config=/workspace/verl/credentials.toml \
    --source=s3://bucket/Qwen2.5-7B-Instruct-1M \
    --dest=/workspace/models/Qwen2.5-7B-Instruct-1M

python3 verl/workers/reward_manager/index_prime.py
"""
if __name__ == '__main__':
    import os
    import json
    from verl.utils.fs import copy_to_local
    from verl.utils import hf_tokenizer
    from verl.utils.reward_score import sandbox, orz, kk
    # from verl.utils.global_config import init_global_config  # removed for anonymization
    from omegaconf import OmegaConf

    hydra_config_json = {
        'reward_model': {
            'prime_num_processes': 32,
        }
    }
    omegaconf = OmegaConf.create(hydra_config_json)
    init_global_config(omegaconf)

    tokenizer = hf_tokenizer("/workspace/models/Qwen2.5-7B-Instruct-1M")
    TRAIN_BATCH_PATH = "/workspace/verl/prime_data_protos/prime_data_proto_1742198567.6746576.pkl"  # [8722, 2048]
    VAL_BATCH_PATH = "/workspace/verl/prime_data_protos/prime_data_proto_1742197655.5440476.pkl"  # [128, 2048]

    data_proto_path = os.path.join(VAL_BATCH_PATH)
    data = DataProto().load_from_disk(data_proto_path)


    def mixture_compute_score(data_source, solution_str, ground_truth, extra_info=None):
        if 'sandbox' in data_source:
            return sandbox.compute_score(solution_str, ground_truth)
        elif 'orz' in data_source:
            return orz.compute_score(solution_str, ground_truth)
        elif 'kk' in data_source:
            res = kk.compute_score(solution_str, ground_truth)
            return float(res), None


    print(f"Data prompt shape = {data.batch['prompts'].shape}")
    prime_worker = PrimeRewardManager(tokenizer=tokenizer, num_examine=0, compute_score=mixture_compute_score)

    tic = time.time()
    reward_tensor = prime_worker(data)
    time_cost = time.time() - tic

    print(f"\n\nPrime reward cost time = {time_cost}")


