import os
import re
import sys
import math
import json
import logging
import requests
import torch
import random
# import sacrebleu
from openai import OpenAI
from typing import Dict, Tuple, Optional

from verl.utils.logging_utils import LogCollector
from verl.utils.reward_score.long2short import long2short_compute_score
from py_common.addressing.bili_selector import BiliSelector


def extract_solution(solution_str: str, logger: LogCollector) -> Tuple[Optional[str], str]:
    processed_str = solution_str
    if len(solution_str.split("</think>")) <= 1:
        return None, processed_str
    final_answer = solution_str.split("</think>")[1]

    return final_answer, processed_str


def chat_completion_openai(client, model, query):
    messages = []
    messages.append({"role": "system", "content": f"You are Qwen, created by Alibaba Cloud. You are a helpful assistant."})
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
    genRM_app_address = "http://infra.beats-app.prod-beats-infer-2"
    if genRM_app_address is not None:
        _selector_config = {'loadbalancer': {'type': 'random'}}
        _general_selector = BiliSelector(genRM_app_address, _selector_config)
        node = _general_selector.select()
        ip, port = node.ip, node.port
        # _reward_logger.error(f"Setting IF endpoint to http://{ip}:{port}")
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
    #         positions['think_end'] > positions['answer_start'] or
    #         positions['answer_start'] > positions['answer_end']):
    if positions['think_start'] > positions['think_end']:
        logger.log("  [Error] Incorrect tag order: Expected <think>...</think>")
        validation_passed = False
    else:
        logger.log("  Tag sequence validation passed")

    if validation_passed:
        return True
    else:
        return False


def validate_translation_format(data_str, number):
    # 检查是否为合法JSON
    try:
        data = json.loads(data_str)
    except json.JSONDecodeError:
        return False

    # 检查是否为字典
    if not isinstance(data, dict):
        return False

    int_keys = []
    # 转换键为整数
    for key in data.keys():
        try:
            int_keys.append(int(key))
        except ValueError:
            return False

    sorted_keys = sorted(int_keys)
    key_count = len(sorted_keys)

    # 数量不匹配直接返回
    if key_count != number:
        return False

    # 空对象特殊处理
    if key_count == 0:
        if number == 0:
            return True
        else:
            return False

    # 检查连续性
    is_continuous = all(sorted_keys[i] + 1 == sorted_keys[i + 1]
                        for i in range(len(sorted_keys) - 1))
    if not is_continuous:
        return False

    # 检查起始点合法性
    start = sorted_keys[0]
    if start not in (0, 1):
        return False

    # 验证最大键值有效性
    expected_max = start + key_count - 1
    if sorted_keys[-1] != expected_max:
        return False

    return True


def compute_bleu(lg_pair, ref, pred):
    pred = pred if isinstance(pred, str) else ""

    # src_lang = lg_pair.split("-")[0]
    tgt_lang = lg_pair.split("-")[1]

    tokenize = "zh" if tgt_lang == "zh" else "ja-mecab" if tgt_lang == "ja" else "13a"

    refs = [[ref]]
    sys = [pred]

    bleu_str = str(sacrebleu.corpus_bleu(sys, refs, tokenize=tokenize))
    bleu_score = re.search(r'BLEU = (\d+\.\d+)', bleu_str).group(1)

    print(f"[BLEU Score] {bleu_score}")
    return float(bleu_score)


def validate_business_data(data_str, ground_truth):
    try:
        data = json.loads(data_str)
    except json.JSONDecodeError:
        return False

    if not isinstance(data, dict):
        return False

    if not (data.get("品牌相关性") and data.get("行业相关性") and data.get("情感")):
        return False

    gt = json.loads(ground_truth)
    if data["品牌相关性"] != gt["品牌相关性"] or data["行业相关性"] != gt["行业相关性"] or data["情感"] != gt["情感"]:
        return False

    return True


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

def compute_score(completion, ground_truth, extra_info):
    try:
        return compute_score_inner(completion, ground_truth, extra_info)
    except Exception as e:
        print(f"[LONG2SHORT] completion: \n", completion)
        print(f"[LONG2SHORT] ground_truth: \n", ground_truth)
        print(f"[LONG2SHORT] extra_info: \n", extra_info)
        print(f"[LONG2SHORT] Error: {e}")
        
def compute_score_inner(completion, ground_truth, extra_info):
    logger = LogCollector(prefix="LONG2SHORT")
    logger.clear()

    logger.log("=" * 80)
    logger.log(" Processing New Sample ".center(80, "="))

    if int(extra_info["token_upper"]) == 0:
        # completion = "<think>\n</think>\n\n<answer>\n" + completion
        completion = "<think>\n\n</think>\n\n" + completion
    else:
        completion = "<think>\n" + completion

    # 解析出<answer>...</answer>中的内容
    answer_text, processed_str = extract_solution(completion, logger)
    logger.log(f"\n[Model Response]\n{processed_str}")
    logger.log(f"\n[Model Answer]\n{answer_text}")

    # Validate response structure
    format_correct = validate_response_structure(processed_str, logger)

    # 翻译数据的json格式验证
    # json_format_correct = True
    # if answer_text and extra_info["yewu_type"] == "translation":
    #     json_format_correct = validate_translation_data(answer_text, extra_info["json_number"])
    # if not json_format_correct:
    #     logger.log(f"\n  JSON Format validation FAIL")
    #     format_correct = False
        
    format_score = 0.0 if format_correct else -1.0
    logger.log(f"\n  Format validation: {'PASS' if format_correct else 'FAIL'}")

    answer_score = 0.0
    length_score = 0.0
    rm_response = ""
    if format_correct and answer_text:
        if extra_info["data_source"] == "business":
            if validate_business_data(answer_text.strip(), extra_info['ground_truth']):
                answer_score = 1.0
                logger.log("  Content validation: FULL MATCH")
            else:
                answer_score = 0.0
                logger.log("  Content validation: MISMATCH")
        # elif extra_info["data_source"] == "translation":
        #     if validate_translation_format(answer_text, extra_info['json_number']):
        #         bleu_score = 0.0
        #         gt = json.loads(extra_info['ground_truth'])
        #         ans = json.loads(answer_text)
        #         for i in range(extra_info['json_number']):
        #             if extra_info['yewu_type'] == "en-zh":
        #                 bleu_score += compute_bleu(extra_info['yewu_type'], gt[str(i + 1)], ans[str(i + 1)])
        #             else:
        #                 bleu_score += compute_bleu(extra_info['yewu_type'], gt[str(i)], ans[str(i)])
        #         answer_score = bleu_score / (100 * extra_info['json_number'])
        #     else:
        #         answer_score = 0.0
        #         logger.log("  Content validation: wrong json number")
        else:
            # query = f"{prompt_rule}{extra_info['question']}\n-----用户输入end------\n\n-----模型输出begin------\n{answer_text}\n-----模型输出end------"
            query = f"{prompt_rule}{extra_info['question']}\n-----用户输入end------\n\n-----参考答案begin------\n{extra_info['ground_truth']}\n-----参考答案end------\n\n-----模型输出begin------\n{answer_text}\n-----模型输出end------"
            rm_response = test_chat_completion(query, extra_info)
            answer_score = extract_final_score_v5(rm_response) / 10.0 or 0.0  # 自动处理None值
            if answer_score > 1.0 or answer_score < 0.0:
                answer_score = 0.0
            # answer_score = extract_final_boxed_score(rm_response) / 10.0 or 0.0  # 自动处理None值
            if extra_info["data_source"] == "up_friend":
                if extra_info['ground_truth'] == "none" and answer_text.strip() == "none":
                    answer_score = 1.0
                if extra_info['ground_truth'] == "none" and answer_text.strip() != "none":
                    answer_score = 0.0
            # if extra_info["data_source"] == "up_sixin" and extra_info['ground_truth'].startswith("色情低俗"):
            #     if extra_info['ground_truth'] == "色情低俗：0分":
            #         if extra_info['ground_truth'] == answer_text.strip():
            #             answer_score = 1.0
            #         else:
            #             answer_score = 0.0
            #     else:
            #         if not answer_text.strip().startswith("色情低俗"):
            #             answer_score = 0.0

        # 处理length相关的reward
        length_score, think_length_success, answer_length_success, think_token_count, answer_token_count = long2short_compute_score(extra_info, logger, think_buffer=100, answer_buffer=100)
        # length_score, think_length_success, answer_length_success = 0.0, True, True

    else:
        length_score = 0.0
        answer_score = 0.0
        think_length_success = False
        answer_length_success = False
        think_token_count = 0
        answer_token_count = 0
        logger.log("\n[Content Validation] Skipped due to format errors or missing answer")

    total_score = answer_score + format_score + length_score
    logger.log("\n" + "-"*80)
    logger.log(f" Final Score ".center(80, '-'))
    logger.log(f"  Format: {format_score}")
    logger.log(f"  Answer: {answer_score}")
    logger.log(f"  Length: {length_score}")
    logger.log(f"  think_length_success: {think_length_success}")
    logger.log(f"  answer_length_success: {answer_length_success}")
    logger.log("="*80 + "\n")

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

# from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
# tokenizer = AutoTokenizer.from_pretrained("/workspace/eval/3076245_global_step_100", trust_remote_code=True)

# text = tokenizer.decode([1092,   9313,     25,  47434,    518,  29224,    594,     11,  23355, 20793,   6384,     11,  32819,  29915,     11,   6210,  13273,     11, 10751,   3313,   2363,     11,  32559,    722,   2303,  39601,   7632, 25,    328,  46000,     11,   3555,  77086,  86591,    587,     11, 26462,   7305,     11,  64451,     11,  26613,    198, 151668, 151645])
# print(text)
# extra_info = {'answer_token_origin': 179, 'index': 2879, 'json_number': 0, 'question': "Classify the following movies as either Comedy or Horror: Weekend at Bernie's, Scream, What Lies Beneath, Happy Gilmore, Cujo, Billy Madison, Kingpin, Carrie, Halloween, Encino Man, Misery", 'split': 'train', 'task': None, 'think_token_origin': 390, 'token_upper': 0, 'yewu_type': 'formal', 'response_id': torch.tensor([1092,   9313,     25,  47434,    518,  29224,    594,     11,  23355, 20793,   6384,     11,  32819,  29915,     11,   6210,  13273,     11, 10751,   3313,   2363,     11,  32559,    722,   2303,  39601,   7632, 25,    328,  46000,     11,   3555,  77086,  86591,    587,     11, 26462,   7305,     11,  64451,     11,  26613,    198, 151668, 151645])}
# completion = "Comedy: Weekend at Bernie's, Happy Gilmore, Billy Madison, Kingpin, Encino Man \nHorror: Scream, What Lies Beneath, Cujo, Carrie, Halloween, Misery\n</answer>"
# print(torch.tensor(tokenizer.encode(completion, add_special_tokens=False)))
# compute_score_inner(completion = completion, ground_truth = None, extra_info = extra_info)

