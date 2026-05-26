import json
import os
import re
from collections import defaultdict
# from retrieve import text_split_by_punctuation
import sys


# from nltk.tokenize.punkt import PunktSentenceTokenizer


def split_by_period_and_newline(text):
    # 用正则表达式匹配中文句号和换行符，保留分隔符到前一句
    pattern = r'(。|\n)'
    parts = re.split(pattern, text)
    sentences = []
    buf = ''
    for part in parts:
        if part == '' or part is None:
            continue
        if part == '。':
            buf += part
            if buf.strip():
                sentences.append(buf)
            buf = ''
        elif part == '\n':
            buf += '\n'  # 还原换行符
            if buf.strip():
                sentences.append(buf)
            buf = ''
        else:
            buf += part
    res = []
    for i, sentence in enumerate(sentences):
        if i < len(sentences) - 1:
            if sentence[-1] == "。" and sentences[i + 1][0] == '”':
                merge_sentence = sentence + sentences[i + 1]
                sentences[i] = merge_sentence
                sentences.pop(i + 1)
    return sentences



def extract_user_message(text):
    """
    鲁棒提取用户原始消息（适配当前实际格式）
    适配格式：
        用户原始消息为：
        姐姐真漂亮中韩对比
    """
    pattern = r'用户原始消息为：\s*\n\s*([^\n]+)'
    match = re.search(pattern, text)
    return match.group(1).strip() if match else None


def split_by_newline(text):
    # 只按换行符分句，保留换行符到前一句
    pattern = r'(\n)'
    parts = re.split(pattern, text)
    sentences = []
    buf = ''
    for part in parts:
        if part == '' or part is None:
            continue
        if part == '\n':
            buf += '\n'
            if buf.strip():
                sentences.append(buf)
            buf = ''
        else:
            buf += part
    if buf.strip():
        sentences.append(buf)
    return sentences


def check_video_index_continuity_and_start(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for item in data:
        input_text = item.get("input_text", "")
        sample_id = item.get("id", "unknown")
        # 提取所有 [video X begin] 的 X
        video_ids = [int(x) for x in re.findall(r"\[video (\d+) begin\]", input_text)]
        if not video_ids:
            continue
        # 检查是否从1开始且连续
        expected = list(range(1, len(video_ids) + 1))
        if video_ids != expected:
            print(f"样本ID {sample_id} 的视频编号不连续或未从1开始: 实际={video_ids}，期望={expected}")


# def text_split_by_punctuation(original_text, return_dict=False):
#     # text = re.sub(r'([a-z])\.([A-Z])', r'\1. \2', original_text)  # separate period without space
#     text = original_text
#     custom_sent_tokenizer = PunktSentenceTokenizer()
#     punctuations = r"([。；！？])"  # For Chinese support

#     separated = custom_sent_tokenizer.tokenize(text)
#     separated = sum([re.split(punctuations, s) for s in separated], [])
#     # Put the punctuations back to the sentence
#     for i in range(1, len(separated)):
#         if re.match(punctuations, separated[i]):
#             separated[i-1] += separated[i]
#             separated[i] = ''

#     separated = [s for s in separated if s != ""]
#     if len(separated) == 1:
#         separated = original_text.split('\n\n')
#     separated = [s.strip() for s in separated if s.strip() != ""]
#     if not return_dict:
#         return separated
#     else:
#         pos = 0
#         res = []
#         for i, sent in enumerate(separated):
#             st = original_text.find(sent, pos)
#             assert st != -1, sent
#             ed = st + len(sent)
#             res.append(
#                 {
#                     'c_idx': i,
#                     'content': sent,
#                     'start_idx': st,
#                     'end_idx': ed,
#                 }
#             )
#             pos = ed
#         return res


def process_video_inputs(text):
    """从文本中提取视频内容"""
    # 返回的是一个列表
    pattern = r'\[video (\d+) begin\](.*?)\[video \1 end\]'
    return [
        f"[video {i + 1} begin]\n{match.group(2).strip()}\n[video {i + 1} end]"
        for i, match in enumerate(re.finditer(pattern, text, re.DOTALL))
    ]


def extract_citations(chunk, video_inputs, sample_id=None):
    """提取引用信息"""
    citations_idx = re.findall(r'\[citation:(\d+)\]', chunk)
    # if int(sample_id) == 251:
    #     print(f"样本ID {sample_id} 的引用编号: {citations_idx}")
    #     print(len(video_inputs))
    if not citations_idx:
        return []

    citations = []

    for idx in citations_idx:
        try:

            video_idx = int(idx) - 1
            if 0 <= video_idx < len(video_inputs):
                citations.append({
                    "video_id": idx,
                    "video_content": video_inputs[video_idx]
                })
            else:
                print(f"警告: 样本ID {sample_id} 引用编号 {idx} 超出视频列表范围")
        except (ValueError, IndexError) as e:
            print(f"警告: 样本ID {sample_id} 处理引用 {idx} 时出错: {str(e)}")
            continue
    return citations


def process_chunk(chunk, video_inputs, sample_id=None):
    """处理单个文本块"""
    return {
        "statement": chunk,
        "citation": extract_citations(chunk, video_inputs, sample_id)
    }


def process_sample(answer_text, query_with_context, is_cof=False):
    """处理单个样本"""
    # 获取模型输出内容

    ### 处理模型输出！！！！！！
    model_content = answer_text
    # if isinstance(model_content, list):
    #     model_content = '\n'.join(model_content)

    # 分割并过滤文本块
    if is_cof:
        chunks = [x for x in split_by_newline(model_content) if len(x) > 5]
    else:
        chunks = [x for x in split_by_period_and_newline(model_content) if len(x) > 5]

    # 处理视频输入
    video_inputs = process_video_inputs(query_with_context)
    # 构建样本
    # 返回的是一个json文本。

    # 提取 user_query
    user_query = extract_user_message(query_with_context)
    print("[NBS DEBUG] user_query:", user_query)
    # 格式化 user_query
    if user_query is None:
        user_query = ""  # 或者 raise ValueError("user_query cannot be None")
    formatted_user_query = "基于相关的搜索结果，回答用户的问题:\n" + user_query
    print("[NBS DEBUG] formatted_user_query:", formatted_user_query)
    return {

        "query": formatted_user_query,
        "answer": None,
        "few_shot_scores": None,
        "prediction": model_content,
        "statements": [
            process_chunk(chunk, video_inputs)
            for chunk in chunks
        ]
    }


def remove_think_tags(text: str) -> str:
    """
    从文本中移除</think>标签

    参数:
        text (str): 输入文本

    返回:
        str: 移除</think>标签后的文本
    """
    # 使用正则表达式移除</think>标签
    return re.sub(r'</think>', '', text)


def main(input_file, output_file, is_cof=False):
    # 处理所有样本
    with open(input_file, "r") as f:
        datasets = json.load(f)

    processed_samples = [
        process_sample(data, idx, is_cof)
        for idx, data in enumerate(datasets)
    ]

    # 保存处理后的样本为完整的JSON文件
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(processed_samples, f, ensure_ascii=False, indent=2)


def clean_citation_and_think_marks(sample):
    # 使用列表推导式过滤掉包含think标签的statements
    sample["statements"] = [
        st for st in sample["statements"]
        if "<think>" not in st["statement"] and "</think>" not in st["statement"]
    ]
    # 清理剩余的statements中的引用标记
    for st in sample["statements"]:
        # 清理引用标记
        st["statement"] = re.sub(r"\[citation:\d+\]", "", st["statement"])
        # 对citations按video_id去重
        # 初始化unique_citations为空列表，确保在所有情况下都有定义
        unique_citations = []
        if len(st["citation"]) > 0:
            # 创建一个集合来存储已经出现过的video_id
            seen_video_ids = set()
            # 遍历所有citations
            for citation in st["citation"]:
                video_id = citation["video_id"]
                # 如果这个video_id还没有出现过，就保留这个citation
                if video_id not in seen_video_ids:
                    seen_video_ids.add(video_id)
                    unique_citations.append(citation)
        # 用去重后的citations替换原来的列表
        st["citation"] = unique_citations

    return sample


if __name__ == "__main__":
    # 处理基准数据集
    root_path = "../benchmark"
    input_file = os.path.join(root_path, "nbs_none_gt_step_170.json")
    middle_file = os.path.join(root_path, "nbs_none_gt_step_170_benchmark_middle_result.json")
    output_file = os.path.join(root_path, "nbs_none_gt_step_170_benchmark.json")
    main(input_file, middle_file, is_cof=False)
    # 清除citation标记
    clean_citation_and_think_marks(middle_file, output_file)
    # 删除中间文件
    if os.path.exists(middle_file):
        os.remove(middle_file)
    # check_video_index_continuity_and_start("../benchmark/nbs_r1_0.1k_eval_clean_video.json")
