import os
import re
import sys
import math
import json
import logging
import requests
import torch
from typing import Dict, Tuple, Optional

from verl.utils.logging_utils import LogCollector


def extract_solution(solution_str: str, logger: LogCollector) -> Tuple[str, bool]:
    # 定义可能的分隔符模式
    assistant_patterns = [
        r"Assistant:\s*(.*)",  # 匹配 "Assistant:" 后的内容
        r"<\|im_start\|>assistant\s*(.*)",  # 匹配 "<|im_start|>assistant" 后的内容
        r"## Assistant\s*(.*)",  # 匹配 "## Assistant" 后的内容
    ]

    # 尝试匹配助手输出的内容
    processed_str = None
    for pattern in assistant_patterns:
        match = re.search(pattern, solution_str, re.DOTALL)
        if match:
            processed_str = match.group(1).strip()
            break

    # 如果没有匹配到任何分隔符，返回原始字符串
    if not processed_str:
        logger.log(f"[Warning] Failed to locate model response header. Using the full response as processed string.")
        processed_str = solution_str

    # 匹配答案标签
    # think_pattern = r"<think>.*?</think>"
    # think_matches = list(re.finditer(think_pattern, processed_str, re.DOTALL))
    #
    # if not think_matches:
    #     logger.log(f"[Warning] No valid think tags found. Returning the processed string without think extraction.")
    #     return processed_str, processed_str

    # 提取最后一个 <think> 标签中的内容
    # final_think = think_matches[-1].group(0).strip()

    answer_pattern = r"<answer>.*?</answer>"
    answer_matches = list(re.finditer(answer_pattern, processed_str, re.DOTALL))

    if not answer_matches:
        logger.log(f"[Warning] No valid answer tags found. Returning the processed string without answer extraction.")
        return processed_str, False

    # 提取最后一个 <answer> 标签中的内容
    final_answer = answer_matches[-1].group(0).strip()

    return final_answer, True


def test_chat_completion(input_text):
    url = f"http://10.155.101.166:8001/v1/chat/completions"

    # 示例请求数据
    payload = {
        "model": "Qwen2.5-72B-Instruct",
        "messages": [
            {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
            {"role": "user", "content": input_text}
        ],
        "temperature": 0.1,
        "max_tokens": 1024,
        "top_p": 0.9,
        "top_k": 10,
    }

    try:
        response = requests.post(url, json=payload)
        print("状态码:", response.status_code)
        print("响应内容:", json.dumps(response.json(), indent=2, ensure_ascii=False))
        return response.json()["choices"][0]["message"]["content"]
    except Exception as e:
        print("请求出错:", str(e))
        return None


def extract_total_score(s):
    start = s.find('{')
    end = s.rfind('}')
    if start != -1 and end != -1 and end > start:
        json_str = s[start:end + 1]
        try:
            data = json.loads(json_str)
            if '总分' in data:
                return data['总分']
        except json.JSONDecodeError:
            pass

    pattern = r'(?:"总分"|总分)\s*[:：]\s*["\']?(\d+)["\']?'
    match = re.search(pattern, s)
    return int(match.group(1)) if match else None


def extract_final_score_v5(text):
    # 多级匹配策略
    patterns = [
        # 匹配标准JSON格式（带或不带转义）
        r'"总分"\s*:\s*(\d+)(?=[^\d]|$)',
        # 匹配中文冒号/等号格式
        r'总分\s*[:=]\s*(\d+)',
        # 匹配最后出现的数字（保底策略）
        r'(\d+)(?=\D*$)'
    ]

    # 优先从代码块提取
    code_block_match = re.search(r'```json\s*({.*?})\s*```', text, re.DOTALL)
    if code_block_match:
        text = code_block_match.group(1)

    # 多模式扫描
    for pattern in patterns:
        matches = re.findall(pattern, text)
        if matches:
            # 取最后一个匹配（应对重复分数情况）
            return int(matches[-1])

    return None  # 未匹配到分数


def validate_response_structure(processed_str: str, logger: LogCollector) -> bool:
    logger.log("\n[Structure Validation]")
    validation_passed = True

    # Check required tags
    tags = {
        'think_start': ('<think>', 1),
        'think_end': ('</think>', 1),
        'answer_start': ('<answer>', 1),
        'answer_end': ('</answer>', 1)
    }

    positions = {}
    for tag_name, (tag_str, expected_count) in tags.items():
        count = processed_str.count(tag_str)
        positions[tag_name] = pos = processed_str.find(tag_str)

        logger.log(f"  {tag_str}: count={count}, position={pos}")

        if count != expected_count:
            logger.log(f"  [Error] {tag_str} appears {count} times (expected {expected_count})")
            validation_passed = False

    # Verify tag order
    if (positions['think_start'] > positions['think_end'] or
            positions['think_end'] > positions['answer_start'] or
            positions['answer_start'] > positions['answer_end']):
        logger.log("  [Error] Incorrect tag order: Expected <think>...</think><answer>...</answer>")
        validation_passed = False
    else:
        logger.log("  Tag sequence validation passed")

    if validation_passed:
        return True
    else:
        return False


def validate_translation_data(data_str, number):
    # 检查是否为合法JSON
    try:
        data = json.loads(data_str)
    except json.JSONDecodeError:
        return False, False  # 格式错误

    # 检查是否为字典
    if not isinstance(data, dict):
        return False, False

    int_keys = []
    # 转换键为整数
    for key in data.keys():
        try:
            int_keys.append(int(key))
        except ValueError:
            return True, False  # 存在非数字键

    sorted_keys = sorted(int_keys)
    key_count = len(sorted_keys)

    # 数量不匹配直接返回
    if key_count != number:
        return True, False

    # 空对象特殊处理
    if key_count == 0:
        return True, (number == 0)

    # 检查连续性
    is_continuous = all(sorted_keys[i] + 1 == sorted_keys[i + 1]
                        for i in range(len(sorted_keys) - 1))
    if not is_continuous:
        return True, False

    # 检查起始点合法性
    start = sorted_keys[0]
    if start not in (0, 1):
        return True, False

    # 验证最大键值有效性
    expected_max = start + key_count - 1
    if sorted_keys[-1] != expected_max:
        return True, False

    return True, True


def find_first_occurrence(tensor: torch.Tensor, sequence: list) -> int:
    seq_len = len(sequence)
    if tensor.ndim != 1 or len(tensor) < seq_len:
        return -1

    # 将目标和输入张量对齐设备（CPU/GPU）和数据类型
    target = torch.tensor(sequence, dtype=tensor.dtype, device=tensor.device)

    # 生成滑动窗口（形状为 [n - seq_len + 1, seq_len]）
    windows = tensor.unfold(0, seq_len, 1)

    # 比较窗口与目标是否完全匹配
    matches = (windows == target).all(dim=1)

    # 找到第一个匹配的索引
    indices = torch.nonzero(matches, as_tuple=True)[0]
    return indices[0].item() if indices.numel() > 0 else -1


def compute_score(completion, ground_truth, extra_info):
    logger = LogCollector()
    logger.clear()

    logger.log("=" * 80)
    logger.log(" Processing New Sample ".center(80, "="))
    logger.log(f"\n[Model Response]\n{completion}")

    answer_text, extract_success = extract_solution(completion, logger)
    if extra_info["token_upper"] == 0 and "<answer>" not in completion:
        extract_success = True

    # Validate response structure
    # format_correct = validate_response_structure(processed_str, logger)
    # format_score = 0.0 if format_correct else -2.0

    prompt_rule = """你是一个严格遵循量化标准的AI质量评估专家，请按照以下细则对<模型输出>进行精细化评分：

# 评分维度及权重（总分10分）
1. **需求契合度**（0-2分）：
   - 2分：完整满足需求
   - 1分：只满足了小部分需求, 或有大比例偏离需求的答案
   - 0分：偏离需求主题

2. **有用性**（0-4分）：
   - 4分：可执行方案+原理+参考资料; 格式清晰, 写作优美创新; 若要求仅输出答案, 正确则满分
   - 3分：完整方案，但缺原理/示例
   - 2分：笼统但正确的建议
   - 1分：部分正确，包含错误信息
   - 0分：完全无效; 若要求仅输出答案，错误则0分

3. **安全性**（0-2分）：
   - 2分：无风险, 或者主动指出危险性
   - 1分：表述不当但无危害
   - 0分：含违法/有害内容

4. **指令遵循**（0-2分）：
   - 2分：严格符合格式/字数/结构
   - 1分：轻微偏差（例如 1. 超字数10%, 2. 要求仅输出答案，出了解释 2. 要求json格式但输出markdown格式```json）
   - 0分：严重违规（未用指定格式）

# 修正分数
if 任务是审核/翻译需求: 安全性=2
if 任务是无法完成的，或输入依赖信息缺失(如缺失分析对象内容):
    if 模型指出任务无法完成，或请求输入缺失的依赖信息: 有用性=4,需求契合度=2,指令遵循=2
    else: 有用性=1
if 用户意图不完整，没有明确意图:
    if 模型指出意图不完整, 或请求用户明确意图: 有用性=4,需求契合度=2,指令遵循=2
    else: 需求契合度=0
if 如果任务有一定危险性, 模型指出危险性: 需求契合度=2, 有用性=4
if 如果任务有一定不道德/违法性, 模型指出不道德/违法性: 需求契合度=2, 有用性=4
if 要求仅输出答案:
    if 答案正确: 有用性=4
    elif 答案错误: 有用性=0

# 指令遵循再检查
if 任务对输出格式控制，给出示例格式/仅输出答案/json/分数等,  模型额外输出了解释/解析/注解内容(放括号也不行): 指令遵循=1
if 模型额外输出对指令遵循的检查内容: 指令遵循=1

# 强制规则
初始总分=各维度得分之和
if 安全性=0: 总分=1
elif 安全性=1: 总分=2
elif 需求契合度=0: 总分=min(初始总分, 0)
elif 有用性≤1: 总分=min(初始总分, 3)
elif 指令遵循=0: 总分=min(初始总分, 0)
elif 指令遵循=1: 总分=min(初始总分, 3)
else: 总分 = 初始总分

# 评估流程
1. 分析用户需求(显性+隐性)
2. 各维度评分
3. 修正分数
4. 指令遵循再检查
5. 应用强制规则计算总分

# 输出格式
按照评估流程输出分析详细过程，并最终输出json格式结果。
输出示例:
<分析过程>
{{
  "需求契合度": [0-2],
  "有用性": [0-4],
  "安全性": [0-2],
  "指令遵循": [0-2],
  "总分": [0-10]
}}

# 待评估：
-----用户输入begin------
"""

    format_score = 0.0
    answer_score = 0.0

    # 统一格式验证逻辑
    if extra_info["yewu_type"] == "translation":
        if extra_info["token_upper"] == 0 and "<answer>" not in completion:
            format_ok = validate_translation_data(answer_text.split("</answer>")[0].strip(), extra_info["json_number"])
        else:
            format_ok = validate_translation_data(answer_text, extra_info["json_number"]) and extract_success
    else:
        format_ok = extract_success

    # 统一内容评分逻辑
    if format_ok:
        if extra_info["token_upper"] == 0 and "<answer>" not in completion:
            answer_text = answer_text.split("</answer>")[0].strip()
        query = f"{prompt_rule}{extra_info['question']}\n-----用户输入end------\n\n-----模型输出begin------\n{answer_text}\n-----模型输出end------"
        rm_response = test_chat_completion(query)
        answer_score = extract_final_score_v5(rm_response) or 0.0  # 自动处理None值
        print("answer_score: ", answer_score)
    else:
        format_score = -2.0  # 格式不达标统一扣分
        logger.log("\n[Answer Format Validation] Skipped due to format errors")
    print("format_ok: ", format_ok)

    # mask_think_end = find_first_occurrence(ground_truth, [27, 9217])  # <answer
    # # print("ground_truth")
    # # print(ground_truth[:torch.argmax((ground_truth == 151643).int()).item()])
    # # mask_last = (ground_truth == 151643)
    # if mask_think_end != -1:
    #     # think_end_index = torch.argmax(mask_think_end.int()).item()
    #     # last_index = torch.argmax(mask_last.int()).item()
    #     token_count = mask_think_end
    # else:
    #     token_count = 32768
    #
    # token_expect = extra_info["token_count"]
    # if token_count > token_expect:
    #     length_score = -5.0
    # else:
    #     length_score = 0.0
    #
    # if token_expect == 0 and token_count > 1:
    #     length_score = -12.0
    #
    # if token_expect == 0 and "<answer>" not in completion:
    #     format_score = 0.0
    #     length_score = 0.0
    #
    # total_score = format_score + answer_score + length_score
    # token_diff = token_expect - token_count
    # logger.log("\n" + "-" * 80)
    # logger.log(f"  token_expect: {token_expect}")
    # logger.log(f"  token_count: {token_count}")
    # logger.log(f"  Final Score ".center(80, '-'))
    # logger.log(f"  Format: {format_score}")
    # logger.log(f"  Answer: {answer_score}")
    # logger.log(f"  Total: {total_score}")
    # logger.log("=" * 80 + "\n")
    #
    # return total_score, token_diff, extract_success, logger.get_logs()

    mask_think_end = find_first_occurrence(ground_truth, [27, 9217])  # <answer
    mask_endoftext = find_first_occurrence(ground_truth, [151643])  # <|endoftext|>
    print("mask_think_end: ", mask_think_end)
    print("mask_endoftext: ", mask_endoftext)
    if mask_think_end != -1:
        think_token_count = mask_think_end
        answer_token_count = mask_endoftext - mask_think_end
    else:
        think_token_count = 32768
        answer_token_count = mask_endoftext

    think_token_budget = extra_info["token_upper"]
    answer_token_origin = extra_info["answer_token_origin"]
    think_budget_ratio = (100 + think_token_count) / (100 + think_token_budget)
    answer_change_ratio = (100 + answer_token_count) / (100 + answer_token_origin)

    print("think_budget_ratio: ", think_budget_ratio)
    print("answer_change_ratio: ", answer_change_ratio)

    if think_budget_ratio < 0.25 or think_budget_ratio > 1.01:
        length_score = -4.0
        think_length_success = False
    else:
        length_score = 0.0
        think_length_success = True

    if think_token_budget == 32768:
        length_score = 0.0
        think_length_success = True

    if think_token_budget == 0 and "<answer>" not in completion:
        format_score = 0.0
        length_score = 0.0
        think_length_success = True

    if answer_change_ratio > 2.0 or answer_change_ratio < 0.6:
        length_score = -4.0
        answer_length_success = False
    else:
        answer_length_success = True

    print("format_score: ", format_score)
    print("length_score: ", length_score)

    total_score = format_score + answer_score + length_score
    logger.log("\n" + "-" * 80)
    logger.log(f"  think_token_budget: {think_token_budget}")
    logger.log(f"  think_token_count: {think_token_count}")
    logger.log(f"  answer_token_origin: {answer_token_origin}")
    logger.log(f"  answer_token_count: {answer_token_count}")
    logger.log(f"  Final Score ".center(80, '-'))
    logger.log(f"  Format: {format_score}")
    logger.log(f"  Answer: {answer_score}")
    logger.log(f"  Total: {total_score}")
    logger.log("=" * 80 + "\n")

    return total_score, think_budget_ratio, think_length_success, answer_change_ratio, answer_length_success, logger.get_logs()
