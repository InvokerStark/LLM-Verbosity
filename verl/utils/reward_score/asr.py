# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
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
# Adapted from https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/hendrycks_math/utils.py
import re
from typing import Dict, Tuple, Optional
from itertools import islice, zip_longest
from sympy.parsing.latex import parse_latex
from verl.utils.logging_utils import LogCollector
from verl.utils.reward_score.long2short import long2short_compute_score


def validate_response_structure(processed_str: str, logger: LogCollector) -> bool:
    """Performs comprehensive validation of response structure.

    Args:
        processed_str: Processed response string from the model

    Returns:
        Boolean indicating whether all formatting requirements are met
    """
    logger.log("\n[Structure Validation]")
    validation_passed = True

    # Check required tags
    tags = {
        'think_start': ('<think>', 1),
        'think_end': ('</think>', 1),
        # 'answer_start': ('<answer>', 1),
        # 'answer_end': ('</answer>', 1)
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
    # if (positions['think_start'] > positions['think_end'] or
    #     positions['think_end'] > positions['answer_start'] or
    #     positions['answer_start'] > positions['answer_end']):
    if positions['think_start'] > positions['think_end']:
        logger.log("  [Error] Incorrect tag order: Expected <think>...</think>")
        validation_passed = False
    else:
        logger.log("  Tag sequence validation passed")

    # Verify box位置
    if validation_passed:
        return True
    else:
        return False


def extract_solution(solution_str: str, logger: LogCollector) -> Tuple[Optional[str], str]:
    # # 定义可能的分隔符模式
    # assistant_patterns = [
    #     r"Assistant:\s*(.*)",  # 匹配 "Assistant:" 后的内容
    #     r"<\|im_start\|>assistant\s*(.*)",  # 匹配 "<|im_start|>assistant" 后的内容
    #     r"## Assistant\s*(.*)",  # 匹配 "## Assistant" 后的内容
    # ]
    #
    # # 尝试匹配助手输出的内容
    # processed_str = None
    # for pattern in assistant_patterns:
    #     match = re.search(pattern, solution_str, re.DOTALL)
    #     if match:
    #         processed_str = match.group(1).strip()
    #         break
    #
    # # 如果没有匹配到任何分隔符，返回原始字符串
    # if not processed_str:
    #     logger.log("[Warning] Failed to locate model response header. Using the full response as processed string.")
    #     processed_str = solution_str
    #
    # # 匹配答案标签
    # answer_pattern = r"<answer>.*?(\\boxed{.*}).*?</answer>"
    # matches = list(re.finditer(answer_pattern, processed_str, re.DOTALL))
    #
    # if not matches:
    #     logger.log("[Warning] No valid answer tags found. Returning the processed string without answer extraction.")
    #     return None, processed_str
    #
    # # 提取最后一个 <answer> 标签中的内容
    # final_answer = matches[-1].group(1).strip()

    processed_str = solution_str
    if len(solution_str.split("</think>")) <= 1:
        return None, processed_str
    final_answer = solution_str.split("</think>")[1]

    return final_answer, processed_str


def compute_score(solution_str, ground_truth, extra_info):
    try:
        return compute_score_inner(solution_str, ground_truth, extra_info)
    except Exception as e:
        print(f"[ASR] completion: \n", solution_str)
        print(f"[ASR] ground_truth: \n", ground_truth)
        print(f"[ASR] extra_info: \n", extra_info)
        print(f"[ASR] Error: {e}")


def compute_score_inner(solution_str, ground_truth, extra_info):
    logger = LogCollector(prefix="ASR")
    logger.clear()

    logger.log("\n" + "=" * 80)
    logger.log(" Processing New Sample ".center(80, '='))

    if int(extra_info["token_upper"]) == 0:
        # solution_str = "<think>\n</think>\n\n<answer>\n" + solution_str
        solution_str = "<think>\n\n</think>\n\n" + solution_str
    else:
        solution_str = "<think>\n" + solution_str
    # solution_str = "<think>\n" + solution_str

    # Extract model answer
    answer_text, processed_str = extract_solution(solution_str, logger)
    logger.log(f"\n[Model Response]\n{processed_str}")
    logger.log(f"\n[Model Answer]\n{answer_text}")

    # Validate response structure
    format_correct = validate_response_structure(processed_str, logger)
    format_score = 0.0 if format_correct else -0.2
    logger.log(f"\n  Format validation: {'PASS' if format_correct else 'FAIL'}")

    answer_score = 0.0
    length_score = 0.0
    if format_correct and answer_text:
        if answer_text.replace('<br>', '').replace(' ', '') == extra_info['ground_truth']:
            answer_score = 1.0
            logger.log("  Content validation: FULL MATCH")
        else:
            answer_score = 0.0
            logger.log("  Content validation: MISMATCH")

        # 处理length相关的reward
        length_score, think_length_success, answer_length_success, think_token_count, answer_token_count = long2short_compute_score(extra_info, logger, think_buffer=1000, answer_buffer=1000)
        length_score = 0.0
    else:
        length_score = 0.0
        answer_score = 0.0
        think_length_success = False
        answer_length_success = False
        think_token_count = 0
        answer_token_count = 0
        logger.log("\n[Content Validation] Skipped due to format errors or missing answer")

    total_score = answer_score + format_score + length_score
    logger.log("\n" + "-" * 80)
    logger.log(f" Final Score ".center(80, '-'))
    logger.log(f"  Format: {format_score}")
    logger.log(f"  Answer: {answer_score}")
    logger.log(f"  Length: {length_score}")
    logger.log(f"  think_length_success: {think_length_success}")
    logger.log(f"  answer_length_success: {answer_length_success}")
    logger.log("=" * 80 + "\n")

    return {
        "score": total_score,
        "extra_info": {
            "format_score": format_score,
            "answer_score": answer_score,
            "length_score": length_score,
            "rm_response": "",
            "think_length_success": think_length_success,
            "answer_length_success": answer_length_success,
            "think_token_count": think_token_count,
            "answer_token_count": answer_token_count
        }
    }, logger.get_logs()
