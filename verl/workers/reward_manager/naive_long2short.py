# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

from verl import DataProto
from verl.utils.reward_score import _default_compute_score
import torch
import re


def extract_reasoning(solution):
    # 定义可能的分隔符模式
    assistant_patterns = [
        r"Assistant:\s*(.*)",  # 匹配 "Assistant:" 后的内容
        r"<\|im_start\|>assistant\s*(.*)",  # 匹配 "<|im_start|>assistant" 后的内容
        r"## Assistant\s*(.*)",  # 匹配 "## Assistant" 后的内容
    ]

    # 尝试匹配助手输出的内容
    processed_str = None
    for pattern in assistant_patterns:
        match = re.search(pattern, solution, re.DOTALL)
        if match:
            processed_str = match.group(1).strip()
            break

    # 如果没有匹配到任何分隔符，返回原始字符串
    if not processed_str:
        print("[Warning] Failed to locate model response header. Using the full response as processed string.")
        processed_str = solution

    # 匹配答案标签
    think_pattern = r"<think>.*?</think>"
    think_matches = list(re.finditer(think_pattern, processed_str, re.DOTALL))

    if not think_matches:
        print("[Warning] No valid think tags found. Returning the processed string without think extraction.")
        return processed_str, processed_str

    # 提取最后一个 <think> 标签中的内容
    final_think = think_matches[-1].group(0).strip()

    answer_pattern = r"<answer>.*?</answer>"
    answer_matches = list(re.finditer(answer_pattern, processed_str, re.DOTALL))

    if not answer_matches:
        print("[Warning] No valid answer tags found. Returning the processed string without answer extraction.")
        return processed_str, processed_str

    # 提取最后一个 <answer> 标签中的内容
    final_answer = answer_matches[-1].group(0).strip()

    return final_think, final_answer


class NaiveLong2ShortRewardManager:
    """The reward manager.
    """

    def __init__(self, tokenizer, num_examine, compute_score=None) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or _default_compute_score

    def __call__(self, data: DataProto):
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

        already_print_data_sources = {}

        # 第一阶段：收集所有序列的长度
        data_items_info = []
        lengths = []
        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch['prompts']

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)
            reasoning_str, answer_str = extract_reasoning(sequences_str)
            think_length = len(reasoning_str)
            answer_length = len(answer_str)
            all_length = think_length + answer_length
            lengths.append(all_length)

            # 保存必要信息供第二阶段使用
            data_items_info.append({
                'i': i,
                'valid_response_length': valid_response_length,
                'sequences_str': sequences_str,
                'reasoning_length': think_length,
                'answer_length': answer_length,
                'data_source': data_item.non_tensor_batch['data_source'],
                'ground_truth': data_item.non_tensor_batch['reward_model']['ground_truth'],
                'extra_info': data_item.non_tensor_batch.get('extra_info', None),
            })

            # 打印逻辑（保持原样）
            data_source = data_item.non_tensor_batch['data_source']
            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(sequences_str)

        # 计算全局最大和最小长度
        max_length = max(lengths) if lengths else 0
        min_length = min(lengths) if lengths else 0

        # 第二阶段：计算每个样本的奖励
        for info in data_items_info:
            i = info['i']
            valid_response_length = info['valid_response_length']
            sequences_str = info['sequences_str']
            reasoning_length = info['reasoning_length']
            answer_length = info['answer_length']
            data_source = info['data_source']
            ground_truth = info['ground_truth']
            extra_info = info['extra_info']
            think_length = reasoning_length
            all_length = think_length + answer_length

            # 计算原始得分
            score, logs = self.compute_score(
                data_source=data_source,
                solution_str=sequences_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )

            if logs:
                print(f"[Evaluation Logs]\n{logs}")

            # 计算长度奖励
            # if max_length != min_length:
            #     normalized = (all_length - min_length) / (max_length - min_length)
            # else:
            #     normalized = 0.0
            # lambda_val = 0.5 - normalized
            #
            # if score == 1.0:
            #     length_reward = lambda_val
            # else:
            #     length_reward = min(0.0, lambda_val)
            #
            # if max_length == min_length:
            #     length_reward = 0.0

            if think_length > 2048:
                length_reward = -0.5
            else:
                length_reward = 0.0

            # 更新奖励张量，合并原始得分和长度奖励
            reward_tensor[i, valid_response_length - 1] = score + length_reward

        return reward_tensor
