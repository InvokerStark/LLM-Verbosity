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

import copy
import asyncio
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
import torch
from verl import DataProto
from verl.utils.reward_score import _default_compute_score
# from verl.utils.global_config import get_config_obj  # removed for anonymization
import time
from collections import defaultdict


async def single_compute_score(evaluation_func, completion, reference, task, task_extra_info, executor, timeout=120.):
    loop = asyncio.get_running_loop()
    # print("origin completion: \n", completion)
    # print("origin reference: \n", reference)
    # print("origin task_extra_info: \n", task_extra_info)
    try:
        result = await asyncio.wait_for(
            loop.run_in_executor(
                executor,
                partial(evaluation_func, task, completion, reference, task_extra_info)
            ),
            timeout=timeout
        )
        
        # 处理结果
        score, logs = result
        if logs:
            print(f"[Evaluation Logs]\n{logs}")
            
        return score
    except asyncio.TimeoutError:
        print(f"Timeout occurred for completion: {completion}")
        return {"score": 0.0}
    except Exception as e:
        print(f"Error processing completion: {completion}, Error: {e}, Exception type: {type(e)}")
        return {"score": 0.0}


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
            single_compute_score(evaluation_func, completion, reference, task, task_extra_info, executor, timeout=3600.)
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
            scores.append({"score": 0.0})
        else:
            scores.append(result)
    return scores


class PrimeRewardManager:
    """
    The Reward Manager used in https://github.com/PRIME-RL/PRIME
    """

    def __init__(self, tokenizer, num_examine, compute_score=None) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = _default_compute_score
        whole_config = get_config_obj()
        self.prime_num_processes = whole_config.reward_model.prime_num_processes
        self.overlong_buffer_cfg = whole_config.custom_reward_function.overlong_buffer
        self.max_resp_len = whole_config.data.max_response_length
        self.use_llm_verify = whole_config.reward_model.use_llm_verify
        self.llm_server_ip = whole_config.reward_model.llm_server_ip
        self.llm_server_port = whole_config.reward_model.llm_server_port

        anchors_raw = whole_config.data.get('complexity_sigmoid_anchors', None)
        if anchors_raw is not None:
            a = list(anchors_raw)
            self.sigmoid_anchors = {
                "cc_low": float(a[0]), "cc_high": float(a[1]),
                "sloc_low": float(a[2]), "sloc_high": float(a[3]),
                "cog_low": float(a[4]), "cog_high": float(a[5]),
            }
            if len(a) >= 8:
                self.sigmoid_anchors["code_len_low"] = float(a[6])
                self.sigmoid_anchors["code_len_high"] = float(a[7])
        else:
            self.sigmoid_anchors = None

        constraint_cfg = whole_config.algorithm.get('constraint', {})
        self.constraint_enable = constraint_cfg.get('enable', False)
        if self.constraint_enable:
            self.constraint_enabled_metrics = set(constraint_cfg.get('enabled_metrics', ['cc', 'sloc', 'cog']))
            self.b_answer = float(constraint_cfg.get('b_answer', 0.8))

        if self.overlong_buffer_cfg is not None:
            assert self.max_resp_len is not None, f"max_resp_len must be provided if overlong_buffer_cfg={self.overlong_buffer_cfg}, but got None"
        
    def __call__(self, data: DataProto, return_dict: bool = False):
        """We will expand this function gradually based on the available datasets"""

        # data.save_to_disk(f"/workspace/verl/prime_data_proto_{time.time()}.pkl")

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

        already_print_data_sources = {}

        # batched scoring
        prompt_ids = data.batch['prompts']
        prompt_length = prompt_ids.shape[-1]

        response_ids = data.batch['responses']
        valid_response_length = data.batch['attention_mask'][:, prompt_length:].sum(dim=-1)
        response_str = self.tokenizer.batch_decode(response_ids, skip_special_tokens=True)
        ground_truth = [data_item.non_tensor_batch['reward_model']['ground_truth'] for data_item in data]
        data_sources = data.non_tensor_batch['data_source']
        extra_info = data.non_tensor_batch.get('extra_info', [None] * len(data_sources))

        # Read top-level keys (new format), fall back to extra_info (old format)
        top_tasks = data.non_tensor_batch.get('task', None)
        top_token_uppers = data.non_tensor_batch.get('token_upper', None)
        top_answer_token_origins = data.non_tensor_batch.get('answer_token_origin', None)

        assert len(response_str) == len(ground_truth) == len(data_sources) == len(extra_info)
        print("response_str length: \n", len(response_str))

        extra_info_process = []
        for i, (info, response) in enumerate(zip(extra_info, response_str)):
            if isinstance(info, dict):
                # 由于代码中的repeat逻辑，这这里不能直接修改info，需要copy一份
                copied_info = copy.deepcopy(info)
            else:
                copied_info = {}

            # Inject top-level keys into copied_info for downstream scorers
            if top_tasks is not None:
                copied_info["task"] = str(top_tasks[i])
            if top_token_uppers is not None:
                copied_info["token_upper"] = int(top_token_uppers[i])
            elif "token_upper" not in copied_info:
                copied_info["token_upper"] = 32768
            if top_answer_token_origins is not None:
                copied_info["answer_token_origin"] = int(top_answer_token_origins[i])
            elif "answer_token_origin" not in copied_info:
                copied_info["answer_token_origin"] = 0

            copied_info["response_id"] = torch.tensor(self.tokenizer.encode(response, add_special_tokens=False))
            if self.sigmoid_anchors is not None:
                copied_info["sigmoid_anchors"] = self.sigmoid_anchors
            copied_info["use_llm_verify"] = self.use_llm_verify
            copied_info["llm_server_ip"] = self.llm_server_ip
            copied_info["llm_server_port"] = self.llm_server_port
            extra_info_process.append(copied_info)

        assert len(extra_info_process) == len(response_str)

        try:
            scores = asyncio.run(
                parallel_compute_score_async(self.compute_score,
                                             response_str,
                                             ground_truth,
                                             data_sources,
                                             extra_info_process,
                                             num_processes=self.prime_num_processes))
        except asyncio.TimeoutError as e:
            print('Global timeout in reward computing! Setting all as 0.')
            scores = [{"score": 0.0} for _ in range(len(response_str))]
        except Exception as e:
            print(f"Unexpected error in batched reward computing. Setting all as 0.: {e}")
            scores = [{"score": 0.0} for _ in range(len(response_str))]

        assert len(scores) == len(data)
                    
        final_reward_list = []
        reward_extra_info = defaultdict(list)
        for i in range(len(scores)):
            data_source = data_sources[i]
            info = extra_info[i]
            # Read from top-level keys (new format), fall back to extra_info (old format)
            think_token_budget = int(top_token_uppers[i]) if top_token_uppers is not None else (info["token_upper"] if isinstance(info, dict) else 32768)
            answer_token_origin = int(top_answer_token_origins[i]) if top_answer_token_origins is not None else (info["answer_token_origin"] if isinstance(info, dict) else 0)
            final_reward = scores[i]['score']
            if 'extra_info' in scores[i]:
                error_ = 0
                answer_score = scores[i]['extra_info']['answer_score']
                format_score = scores[i]['extra_info']['format_score']
                length_score = scores[i]['extra_info']['length_score']
                rm_response = scores[i]['extra_info']['rm_response']
                think_length_success = scores[i]['extra_info']['think_length_success']
                answer_length_success = scores[i]['extra_info']['answer_length_success']
                think_token_count = scores[i]['extra_info']['think_token_count']
                answer_token_count = scores[i]['extra_info']['answer_token_count']
                llm_equal = scores[i]['extra_info'].get("llm_equal", 0)
                if_llm_equal = scores[i]['extra_info'].get("if_llm_equal", 0)
                llm_response = scores[i]['extra_info'].get("llm_response", "")
                pass_ratio = scores[i]['extra_info'].get("pass_ratio", 0.0)
                complexity = scores[i]['extra_info'].get("complexity", 0.0)
                avg_cyclomatic = scores[i]['extra_info'].get("avg_cyclomatic", 0.0)
                max_cyclomatic = scores[i]['extra_info'].get("max_cyclomatic", 0.0)
                sloc = scores[i]['extra_info'].get("sloc", 0)
                cognitive_complexity_val = scores[i]['extra_info'].get("cognitive_complexity", 0)
                cc_reward = scores[i]['extra_info'].get("cc_reward", 0.0)
                sloc_reward = scores[i]['extra_info'].get("sloc_reward", 0.0)
                cog_reward = scores[i]['extra_info'].get("cog_reward", 0.0)
                code_len = scores[i]['extra_info'].get("code_len", 0)
                code_len_reward = scores[i]['extra_info'].get("code_len_reward", 0.0)

                overlong_reward = 0.0
                overlong_cost = 0.0
                len_score = 0.0
                if self.constraint_enable:
                    n_metrics = len(self.constraint_enabled_metrics)
                    complexity_reward = 0.0
                    if n_metrics > 0:
                        w = 1.0 / n_metrics
                        if 'cc' in self.constraint_enabled_metrics:
                            complexity_reward += w * cc_reward
                        if 'sloc' in self.constraint_enabled_metrics:
                            complexity_reward += w * sloc_reward
                        if 'cog' in self.constraint_enabled_metrics:
                            complexity_reward += w * cog_reward
                        if 'code_len' in self.constraint_enabled_metrics:
                            complexity_reward += w * code_len_reward
                    if self.overlong_buffer_cfg.enable:
                        overlong_buffer_len = self.overlong_buffer_cfg.len
                        expected_len = self.max_resp_len - overlong_buffer_len
                        exceed_len = valid_response_length[i].item() - expected_len
                        overlong_cost = max(0.0, exceed_len / overlong_buffer_len)
                        len_score = -min(1.0, overlong_cost)
                    final_reward = format_score + answer_score * complexity_reward + len_score
                elif self.overlong_buffer_cfg.enable:
                    overlong_buffer_len = self.overlong_buffer_cfg.len
                    expected_len = self.max_resp_len - overlong_buffer_len
                    exceed_len = valid_response_length[i].item() - expected_len
                    overlong_penalty_factor = self.overlong_buffer_cfg.penalty_factor
                    overlong_reward = min(-exceed_len / overlong_buffer_len * overlong_penalty_factor, 0)
                    final_reward += overlong_reward

            else:
                error_ = 1
                answer_score = 0.0
                format_score = 0.0
                length_score = 0.0
                rm_response = ""
                think_length_success = False
                answer_length_success = False
                think_token_count = 0
                answer_token_count = 0
                llm_equal = 0
                if_llm_equal = 0
                overlong_reward = 0.0
                overlong_cost = 0.0
                len_score = 0.0
                llm_response = ""
                pass_ratio = 0.0
                complexity = 0.0
                avg_cyclomatic = float('nan')
                max_cyclomatic = float('nan')
                sloc = float('nan')
                cognitive_complexity_val = float('nan')
                cc_reward = 0.0
                sloc_reward = 0.0
                cog_reward = 0.0
                code_len = 0
                code_len_reward = 0.0
                if self.constraint_enable:
                    final_reward = format_score + len_score

            reward_extra_info["data_source"].append(data_source)
            reward_extra_info["error"].append(error_)
            reward_extra_info["answer_score"].append(answer_score)
            reward_extra_info["format_score"].append(format_score)
            reward_extra_info["length_score"].append(length_score)
            reward_extra_info["rm_response"].append(rm_response)
            reward_extra_info["think_length_success"].append(int(think_length_success))
            reward_extra_info["answer_length_success"].append(int(answer_length_success))
            reward_extra_info["think_token_count"].append(think_token_count)
            reward_extra_info["think_token_budget"].append(think_token_budget)
            reward_extra_info["answer_token_count"].append(answer_token_count)
            reward_extra_info["answer_token_origin"].append(answer_token_origin)
            reward_extra_info["llm_equal"].append(llm_equal)
            reward_extra_info["if_llm_equal"].append(if_llm_equal)
            reward_extra_info["overlong_reward"].append(overlong_reward)
            reward_extra_info["llm_response"].append(llm_response)
            reward_extra_info["pass_ratio"].append(pass_ratio)
            reward_extra_info["complexity"].append(complexity)
            reward_extra_info["avg_cyclomatic"].append(avg_cyclomatic)
            reward_extra_info["max_cyclomatic"].append(max_cyclomatic)
            reward_extra_info["sloc"].append(sloc)
            reward_extra_info["cognitive_complexity"].append(cognitive_complexity_val)
            reward_extra_info["cc_reward"].append(cc_reward)
            reward_extra_info["sloc_reward"].append(sloc_reward)
            reward_extra_info["cog_reward"].append(cog_reward)
            reward_extra_info["code_len"].append(code_len)
            reward_extra_info["code_len_reward"].append(code_len_reward)
            reward_extra_info["overlong_cost"].append(overlong_cost)
            reward_extra_info["len_score"].append(len_score)

            # if self.overlong_buffer_cfg.enable:
            #     overlong_buffer_len = self.overlong_buffer_cfg.len
            #     expected_len = self.max_resp_len - overlong_buffer_len
            #     exceed_len = valid_response_length[i].item() - expected_len
            #     overlong_penalty_factor = self.overlong_buffer_cfg.penalty_factor
            #     overlong_reward = min(-exceed_len / overlong_buffer_len * overlong_penalty_factor, 0)
            #     final_reward += overlong_reward
            #     if self.overlong_buffer_cfg.log:
            #         reward_extra_info["overlong_reward"].append(overlong_reward)
            #         reward_extra_info["overlong"].append(overlong_reward < 0)
                
            final_reward_list.append(final_reward)

        if self.constraint_enable:
            answer_cost_tensor = torch.zeros_like(reward_tensor)

        for i in range(len(data)):
            data_source = data_sources[i]
            eos_pos = valid_response_length[i].item() - 1
            reward_tensor[i, eos_pos] = final_reward_list[i]

            if self.constraint_enable:
                answer_cost_tensor[i, eos_pos] = reward_extra_info["answer_score"][i]

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print("[Response]", response_str[i])

        if return_dict:
            result = {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
            if self.constraint_enable:
                result["answer_cost_tensor"] = answer_cost_tensor
            return result
        else:
            return reward_tensor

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
    TRAIN_BATCH_PATH = "/workspace/verl/prime_data_protos/prime_data_proto_1742198567.6746576.pkl"   # [8722, 2048]
    VAL_BATCH_PATH = "/workspace/verl/prime_data_protos/prime_data_proto_1742197655.5440476.pkl"     # [128, 2048]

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
    time_cost =time.time() - tic

    print(f"\n\nPrime reward cost time = {time_cost}")


