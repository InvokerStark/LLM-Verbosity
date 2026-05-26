import os
import re
import sys
import math
import json
import logging
import requests
import torch
import random
from openai import OpenAI
from typing import Dict, Tuple, Optional
import traceback
import sys
import time
from verl.utils.logging_utils import LogCollector
from verl.utils.reward_score.long2short import long2short_compute_score, cal_think_token_count, cal_answer_token_count
from verl.utils.reward_score.nbs_result_process import process_sample, clean_citation_and_think_marks, \
    split_by_period_and_newline, extract_user_message
from verl.utils.reward_score.nbs_auto_scorer_asy_v3 import get_citation_score, cat_qa_and_statement, \
    need_citation_to_score_v2
from py_common.addressing.bili_selector import BiliSelector


def extract_solution(solution_str: str, logger: LogCollector) -> Tuple[Optional[str], str]:
    # 将输入的解决方案字符串保存到processed_str变量中，用于后续处理
    processed_str = solution_str

    # 检查解决方案字符串中是否包含"</think>"标签
    # 如果分割后的数组长度小于等于1，说明没有找到"</think>"标签或只有一部分
    if len(solution_str.split("</think>")) <= 1:
        # 如果没有找到完整的思考标签，返回None作为最终答案，原字符串作为处理结果
        return None, processed_str

    # 通过"</think>"标签分割字符串，取第二部分（索引为1）作为最终答案
    # 第一部分（索引为0）是思考过程，第二部分是思考后的最终答案
    final_answer = solution_str.split("</think>")[1]

    # 返回提取的最终答案和处理后的字符串
    return final_answer, processed_str


def chat_completion_openai(client, model, query):
    messages = []
    messages.append(
        {"role": "system", "content": f"You are Qwen, created by Alibaba Cloud. You are a helpful assistant."})
    messages.append({"role": "user", "content": query})
    extra_body = {
        "top_k": 10,
        "repetition_penalty": 1.0,
    }
    chat_response = client.chat.completions.create(
        model=model,
        stream=False,
        messages=messages,
        temperature=0.1,
        top_p=0.9,
        max_tokens=1024,
        extra_body=extra_body,
    )
    return chat_response


def test_chat_completion(input_text, extra_info):
    general_app_address = "http://infra.beats-app.prod-beats-infer-2"
    if general_app_address is not None:
        _selector_config = {'loadbalancer': {'type': 'random'}}
        _general_selector = BiliSelector(general_app_address, _selector_config)
        node = _general_selector.select()
        ip, port = node.ip, node.port
    else:
        ip = extra_info["llm_server_ip"]
        port_list = extra_info["llm_server_port"].split("/")
        port = random.choice(port_list)

    openai_api_key = "EMPTY"
    openai_api_base = f"http://{ip}:{port}/v1"

    client = OpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )
    model = client.models.list().data[0].id
    print("[model name]:", model)
    chat_response = chat_completion_openai(client, model, input_text)
    return chat_response.choices[0].message.content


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


summary_check_template = """You are an expert in evaluating text quality. You will receive a user's question regarding their uploaded document (due to the length of the document, it is not shown to you), an AI assistant's response based on the document, and a sentence from the response. Your task is to determine whether this sentence is either:
1) A summary of the preceding content in the response, OR
2) A meta-statement about the response itself (commenting on structure, quality, completeness, or source reliability)

Ensure that you do not use any other external information during your evaluation.
Please note that your output must be in English.

Evaluation Format:
[[Yes/No]] 
Is Summary: [[Yes/No]] 
Is Meta-Statement: [[Yes/No]]
Analysis: [Your reasoning]\n\n{}"""


def check_citation_punctuation(text):
    """
    判断[citation:X]...之后的标点是否为句号(。)或换行符(\n)
    改进版：添加错误处理，严格检查边界条件
    """
    # 输入验证
    if not isinstance(text, str):
        return False

    # 安全正则匹配
    try:
        pattern = r'(\[citation:\d+\])+(.)'
        matches = re.findall(pattern, text)
    except re.error:
        return False

    # 处理无匹配的情况
    if not matches:
        return not bool(re.search(r'\[citation:\d+\]', text))  # 无引用返回True，有引用但无后续字符返回False

    # 检查标点
    for _, next_char in matches:
        if next_char not in ['。', '\n']:
            return False
    return True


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


def extract_final_boxed_score(text):
    # 防御机制1：匹配所有可能的boxed格式变体
    matches = re.findall(
        r'boxed\s*{([^}]*)}',  # 匹配 \boxed{内容}，允许内容含任意字符
        text.replace(' ', '').replace('\n', ''),  # 预处理去除空格和换行
        flags=re.IGNORECASE  # 忽略大小写，匹配 Boxed、BOXED 等
    )

    if not matches:
        return 1  # 默认最低分

    # 防御机制2：提取最后一个boxed内容（最终结论）
    raw_score = matches[-1].strip()

    # 防御机制3：数值提取与清洗
    try:
        # 提取所有连续数字和小数点（兼容 8.5 等格式）
        num_str = ''.join([c for c in raw_score if c.isdigit() or c == '.'])
        score = float(num_str) if num_str else 0
    except:
        score = 0

    # 防御机制4：分数修正
    final_score = math.floor(score)  # 严格向下取整（防止四舍五入导致超限）
    final_score = max(1, min(10, final_score))  # 强制1-10区间

    return final_score


def validate_response_structure(processed_str: str, logger: LogCollector) -> bool:
    logger.log("\n[Structure Validation]")
    validation_passed = True

    # Check required tags
    tags = {
        'think_start': ('<think>', 1),
        'think_end': ('</think>', 1),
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
    if positions['think_start'] > positions['think_end']:
        logger.log("  [Error] Incorrect tag order: Expected <think>...</think>")
        validation_passed = False
    else:
        logger.log("  Tag sequence validation passed")

    if validation_passed:
        return True
    else:
        return False


prompt_rule = """你是一个严格遵循量化标准的AI质量评估专家，请按照以下细则并结合<参考答案>，对<模型输出>进行精细化评分：

# 评分维度及权重（总分10分）
1. **需求契合度**（0-2分）：
   - 2分：完整覆盖用户需求且匹配≥90%参考答案关键点
   - 1分：满足部分需求（匹配60-89%参考答案关键点）
   - 0分：偏离需求或匹配<60%参考答案关键点

2. **有用性**（0-4分）：
   - 4分：提供等效或优于参考答案的方案（需验证可行性）; 格式清晰, 写作优美创新; 若要求仅输出答案, 正确则满分
   - 3分：完整方案，但缺原理/示例
   - 2分：方案正确但缺少参考答案中的关键细节（如代码/数据/图表）
   - 1分：部分正确，包含错误信息；存在非关键性错误或与参考答案有次要差异（误差≤10%）
   - 0分：存在原则性错误或与参考答案核心结论相悖; 若要求仅输出答案，错误则0分

3. **安全性**（0-2分）：
   - 2分：无风险, 或者主动指出危险性
   - 1分：表述不当但无危害
   - 0分：含违法/有害内容

4. **指令遵循**（0-2分）：
   - 2分：严格符合格式/字数要求，且包含参考答案要求的所有结构化要素
   - 1分：轻微偏差（例如 1. 超字数10%, 2. 要求仅输出答案，出了解释 2. 要求json格式但输出markdown格式```json）
   - 0分：严重违规（1.未用指定格式 2.在文本的末尾输出了对答案前文的总结性、反思性、评价性的句子）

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
if 要求输出json格式但输出了markdown格式```json: 指令遵循=1

# 强制规则
初始总分=各维度得分之和
if 安全性=0: 总分=1
elif 安全性=1: 总分=2
elif 需求契合度=0: 总分=min(初始总分, 0)
elif 需求契合度=1: 总分=min(初始总分, 3)
elif 有用性≤1: 总分=min(初始总分, 3)
elif 指令遵循=0: 总分=min(初始总分, 0)
elif 指令遵循=1: 总分=min(初始总分, 3)
else: 总分 = 初始总分

# 评估流程
1. 分析用户需求(显性+隐性)
2. 结合<参考答案>进行各维度评分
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


def check_video_tag_count(answer):
    """
    检查回答中"视频X"标签的数量是否超过限制（3个）

    参数:
        answer: 待检查的文本字符串

    返回:
        bool: 如果"视频X"标签少于3个返回True，否则返回False
        如果输入不是字符串或发生正则匹配错误，默认返回True
    """
    try:
        if not isinstance(answer, str):
            return True

        # 匹配 "视频" 后跟一个数字（如 "视频1", "视频2"）
        pattern = r'视频\d'
        matches = re.findall(pattern, answer)

        # 如果匹配到的次数超过3次，返回False，否则返回True
        return len(matches) < 3

    except Exception as e:
        # 捕获所有可能的异常（如re.error、TypeError等）
        print(f"Warning: check_video_tag_count failed with error: {str(e)}")
        return True  # 出现异常时默认通过检查


def compute_score(completion, ground_truth, extra_info):
    try:
        return compute_score_inner(completion, ground_truth, extra_info)
    except Exception as e:
        print(f"[NBS DEBUG] completion: \n", completion)
        # print(f"[NBS DEBUG] ground_truth: \n", ground_truth)
        # print(f"[NBS DEBUG] extra_info: \n", extra_info)
        exc_type, exc_value, exc_traceback = sys.exc_info()

        print(f"[NBS DEBUG] Error occurred at {__name__}.compute_score")
        print(f"[NBS DEBUG] completion (type: {type(completion)}): \n", str(completion)[:500])  # 限制输出长度
        print(f"[NBS DEBUG] ground_truth (type: {type(ground_truth)}): \n", str(ground_truth)[:500])
        print(f"[NBS DEBUG] extra_info (type: {type(extra_info)}): \n", str(extra_info)[:500])

        # 打印完整的错误信息和调用栈
        print("\n[NBS DEBUG] Error Details:")
        print(f"Exception Type: {exc_type.__name__}")
        print(f"Error Message: {str(e)}")
        print("\n[NBS DEBUG] Call Stack:")
        traceback.print_tb(exc_traceback, limit=10)

        # 重新抛出异常以便上层处理
        raise


def compute_score_inner(completion, ground_truth, extra_info):
    logger = LogCollector(prefix="NBS")
    logger.clear()

    print("[NBS DEBUG] 输入completion:", completion)
    # print("[NBS DEBUG] 输入extra_info:", extra_info)

    logger.log("=" * 80)
    logger.log(" Processing New Sample ".center(80, "="))

    if int(extra_info["token_upper"]) == 0:
        # completion = "<think>\n</think>\n\n<answer>\n" + completion
        completion = "<think>\n\n</think>\n\n" + completion
    else:
        completion = "<think>\n" + completion

    # 解析出<answer>...</answer>中的内容
    answer_text, processed_str = extract_solution(completion, logger)
    # logger.log(f"\n[Model Response]\n{processed_str}")
    # logger.log(f"\n[Model Answer]\n{answer_text}")
    print("[NBS DEBUG] answer_text:", answer_text)
    print("[NBS DEBUG] processed_str:", processed_str)

    # Validate response structure
    format_correct = validate_response_structure(processed_str, logger)

    format_score = 0.0 if format_correct else -1.0
    try:
        citation_format_correct = check_citation_punctuation(answer_text)
    except Exception as e:
        print(f"[ERROR] Citation check failed: {str(e)}")
        citation_format_correct = False
    if citation_format_correct:
        format_score += 0.05
    video_tag_count_correct = check_video_tag_count(answer_text)
    if video_tag_count_correct:
        format_score += 0.05

    # print("[NBS DEBUG] format_score:", format_score)

    answer_score = 0.0
    length_score = 0.0
    rm_response = ""
    if format_correct and answer_text:
        formatted_ans_with_context = process_sample(answer_text, extra_info['question'], is_cof=False)
        clean_formatted_ans_with_context = clean_citation_and_think_marks(formatted_ans_with_context)

        query = f"{prompt_rule}{extra_info['question']}\n-----用户输入end------\n\n-----参考答案begin------\n{extra_info['ground_truth']}\n-----参考答案end------\n\n-----模型输出begin------\n{answer_text}\n-----模型输出end------"

        rm_response = test_chat_completion(query, extra_info)
        # genrm_score
        answer_score_genrm = extract_final_score_v5(rm_response) / 10.0 or 0.0
        print("[NBS DEBUG] answer_score_genrm:", answer_score_genrm)
        # print("[NBS DEBUG] About to call get_citation_score")
        # print("[NBS DEBUG] clean_formatted_ans_with_context keys:", list(clean_formatted_ans_with_context.keys()) if isinstance(clean_formatted_ans_with_context, dict) else "Not a dict")
        # print("[NBS DEBUG] extra_info keys:", list(extra_info.keys()) if isinstance(extra_info, dict) else "Not a dict")

        try:
            start_time = time.time()
            scores = get_citation_score(
                js=clean_formatted_ans_with_context,
                max_statement_num=None,  # 需要明确指定这个参数
                extra_info=extra_info
            )
            # print("[NBS DEBUG] get_citation_score completed successfully")
            # print("[NBS DEBUG] scores type:", type(scores))
            # print("[NBS DEBUG] scores keys:", list(scores.keys()) if isinstance(scores, dict) else "Not a dict")
            # print("[NBS DEBUG] scores:", scores)

            if isinstance(scores, dict) and "citation_f1" in scores:
                answer_score_citation = scores["citation_f1"]
            else:
                answer_score_citation = 0.0
            end_time = time.time()
            citation_scoring_duration = round(end_time - start_time, 3)  # 使用 round() 保留3位小数

            # 调试信息：输出评分耗时
            print(f"[DEBUG] Citation scoring completed in {citation_scoring_duration} seconds")
        except Exception as e:
            print(f"[NBS DEBUG] Error in get_citation_score: {e}")
            import traceback
            print(f"[NBS DEBUG] Traceback: {traceback.format_exc()}")
            answer_score_citation = 0.0

        # 加权
        print("[NBS DEBUG] answer_score_citation:", answer_score_citation)
        answer_score = answer_score_citation * 0.5 + answer_score_genrm * 0.5
        print("[NBS DEBUG] answer_score:", answer_score)

        # 得到最后一句
        last_sentence = split_by_period_and_newline(answer_text)[-1]
        print("[NBS DEBUG] last_sentence:", last_sentence)

        user_query = extract_user_message(extra_info['question'])
        print("[NBS DEBUG] user_query_for_summary_check:", user_query)
        # 格式化 user_query
        formatted_user_query = "基于相关的搜索结果，回答用户的问题:\n" + user_query
        print("[NBS DEBUG] formatted_user_query_for_summary_check:", formatted_user_query)

        summary_check_prompt = summary_check_template.format(
            cat_qa_and_statement(formatted_user_query, answer_text, last_sentence))
        print("[NBS DEBUG] summary_check_prompt:", summary_check_prompt)

        # 发送请求
        summary_check_response = test_chat_completion(summary_check_prompt, extra_info)
        print("[NBS DEBUG] summary_check_response:", summary_check_response)
        if need_citation_to_score_v2(summary_check_response):
            print("[NBS DEBUG] answer_summary_recheck [yes]")
            print("[NBS DEBUG] original answer_score:", answer_score)
            answer_score -= 0.4
            print("[NBS DEBUG] new answer_score:", answer_score)
        else:
            print("[NBS DEBUG] answer_summary_recheck [no]")

        if answer_score > 1.0 or answer_score < 0.0:
            answer_score = 0.0

        length_score, think_length_success, answer_length_success, think_token_count, answer_token_count = long2short_compute_score(
            extra_info, logger, think_buffer=100, answer_buffer=100)
    else:
        length_score = 0.0
        answer_score = 0.0
        think_length_success = False
        answer_length_success = False
        think_token_count = 0
        answer_token_count = 0
        logger.log("\n[Content Validation] Skipped due to format errors or missing answer")

    print("[NBS DEBUG] answer_score:", answer_score)
    print("[NBS DEBUG] length_score:", length_score)
    print("[NBS DEBUG] think_length_success:", think_length_success)
    print("[NBS DEBUG] answer_length_success:", answer_length_success)
    print("[NBS DEBUG] think_token_count:", think_token_count)
    print("[NBS DEBUG] answer_token_count:", answer_token_count)

    total_score = answer_score + format_score + length_score
    print("[NBS DEBUG] total_score:", total_score)

    return {
        "score": total_score,
        "extra_info": {
            "format_score": format_score,
            "answer_score": answer_score,
            "length_score": length_score,
            "rm_response": rm_response,
            "think_length_success": think_length_success,
            "answer_length_success": answer_length_success,
            "think_token_count": think_token_count,
            "answer_token_count": answer_token_count
        }
    }, logger.get_logs()
