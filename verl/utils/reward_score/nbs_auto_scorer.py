import os, sys
import json
import re
import numpy as np

sys.path.append('../')
from openai import OpenAI
import random
from py_common.addressing.bili_selector import BiliSelector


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


def chat_completion_openai(client, model, query, max_new_tokens):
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
        max_tokens=max_new_tokens,
        extra_body=extra_body,
    )
    return chat_response


def test_chat_completion(input_text, extra_info, max_new_tokens):
    general_app_address = "http://infra.beats-app.prod-beats-infer-2"
    if general_app_address is not None:
        _selector_config = {'loadbalancer': {'type': 'random'}}
        _general_selector = BiliSelector(general_app_address, _selector_config)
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

    chat_response = chat_completion_openai(client, model, input_text, max_new_tokens)
    return chat_response.choices[0].message.content


need_citation_prompt_template = """You are an expert in evaluating text quality. You will receive a user's question regarding their uploaded document (due to the length of the document, it is not shown to you), an AI assistant's response based on the document, and a sentence from the response. Your task is to determine whether this sentence is a factual statement made based on the information in the document that requires citation, rather than an introductory sentence, transition sentence, or a summary, reasoning, or inference based on the previous response.
Ensure that you do not use any other external information during your evaluation. 
Please note that your output must be in English.
Please first provide your judgment (answer with [[Yes]] or [[No]]), then provide your analysis in the format "Need Citation: [[Yes/No]] Analysis: ...".\n\n{}
"""


def cat_qa_and_statement(question, answer, statement):
    """
    将问题、回答和语句组合成提示文本
    参数:
        question: 用户问题
        answer: AI回答
        statement: 待评估的语句
    返回:
        格式化后的提示文本
    """
    prompt = f"<question>\n{question.strip()}\n</question>\n\n<response>\n{answer.strip()}\n</response>\n\n<sentence>\n{statement.strip()}\n</sentence>"
    return prompt


def need_citation_to_score(s):
    """
    将引用判断结果转换为分数
    参数:
        s: 包含判断结果的字符串
    返回:
        1: 需要引用
        0: 不需要引用
        None: 无法判断
    """
    l = re.findall(r'\[\[([ /a-zA-Z]+)\]\]', s)
    if l:
        l = l[0]
        if "yes".lower() in l.lower():
            return 1
        else:
            return 0
    else:
        return None


def need_citation(question, answer, sentence, extra_info):
    """
    判断语句是否需要引用
    参数:
        question: 用户问题
        answer: AI回答
        sentence: 待评估的语句
    返回:
        score: 评分结果
        output: 模型输出
    """
    prompt = need_citation_prompt_template.format(cat_qa_and_statement(question, answer, sentence))
    for t in range(5):  # 最多尝试5次
        # msg = [{'role': 'user', 'content': prompt}]
        # output = query_llm(msg, model=GPT_MODEL, temperature=0, max_new_tokens=10, stop="Analysis:", return_usage=True)
        output = test_chat_completion(prompt, extra_info, max_new_tokens=10)
        print("[NBS DEBUG] need_citation output type: ", type(output))
        # if isinstance(output, tuple):
        #     output, usage = output
        score = need_citation_to_score(output)
        # else:
        #     score, usage = None, None
        if score is None:
            print("Unexcept need_citation output: ", output)
            if 'Trigger' in output:
                break
            continue
        else:
            break
    return score, output


support_prompt_template = """You are an expert in evaluating text quality. You will receive a user's question about an uploaded document, a factual statement from an AI assistant's response based on that document, and a snippet from the document (since the document is too long to display in full). Your task is to carefully assess whether this statement is supported by the snippet. Please use the following scale to generate your rating:
- [[Fully supported]] - Most information in the statement is supported by or extracted from the snippet. This applies only to cases where the statement and parts of the snippet are almost identical. 
- [[Partially supported]] - More than half of the content in the statement is supported by the snippet, but a small portion is either not mentioned or contradicts the snippet. For example, if the statement has two key points and the snippet supports only one of them, it should be considered [Partially supported].
- [[No support]] - The statement is largely unrelated to the snippet, or most key points in the statement do not align with the content of the snippet.
Ensure that you do not use any information or knowledge outside of the snippet when evaluating. 
Please note that your output must be in English.
Please provide the rating first, followed by the analysis, in the format "Rating: [[...]] Analysis: ...". \n\n{}"""


def cat_question_statement_context(question, statement, context):
    """
    将问题、语句和上下文组合成提示文本
    参数:
        question: 用户问题
        statement: 待评估的语句
        context: 引用上下文
    返回:
        格式化后的提示文本
    """
    prompt = f"<question>\n{question.strip()}\n</question>\n\n<statement>\n{statement.strip()}\n</statement>\n\n<snippet>\n{context.strip()}\n</snippet>\n\n"
    return prompt


def support_level_to_score(s):
    """
    将支持程度转换为分数
    参数:
        s: 包含支持程度的字符串
    返回:
        1.0: 完全支持
        0.5: 部分支持
        0.0: 不支持
        None: 无法判断
    """
    l = re.findall(r'\[\[([ /a-zA-Z]+)\]\]', s)
    if l:
        l = l[0]
        if "fully".lower() in l.lower():
            return 1
        elif "partially".lower() in l.lower():
            return 0.5
        else:
            return 0
    else:
        return None


def is_support(question, statement, context, extra_info):
    """
    判断语句是否被上下文支持
    参数:
        question: 用户问题
        statement: 待评估的语句
        context: 引用上下文
    返回:
        score: 评分结果
        output: 模型输出
    """
    if context == "":
        return 0, "No matched citation", None
    prompt = support_prompt_template.format(cat_question_statement_context(question, statement, context))
    for t in range(5):  # 最多尝试5次
        # msg = [{'role': 'user', 'content': prompt}]
        # output = query_llm(msg, model=GPT_MODEL, temperature=0, max_new_tokens=10, stop="Analysis:", return_usage=True)
        output = test_chat_completion(prompt, extra_info, max_new_tokens=10)
        print("[NBS DEBUG] support output type: ", type(output))
        # if isinstance(output, tuple):
        #     output, usage = output
        score = support_level_to_score(output)
        # else:
        #     score, usage = None, None
        if score is None:
            print("Unexcept support output: ", output)
            if 'Trigger' in output:
                break
            continue
        else:
            break
    return score, output


def score_recall(question, answer, statements_with_citations, extra_info):
    """
    计算引用的召回率
    参数:
        question: 用户问题
        answer: AI回答
        statements_with_citations: 带引用的语句列表
    返回:
        mean_score: 平均分数
        statements_with_citations: 更新后的语句列表
    """
    scores = []
    for js in statements_with_citations:
        statement, citations = js['statement'], js['citation']
        matched_citations = [c['video_content'] for c in citations]
        if len(matched_citations) > 0:
            context = '\n\n'.join(matched_citations).strip()
            score, output = is_support(question, statement, context, extra_info)
            js.update({
                "support_output": output,
                "support_score": score,
            })
            if score is None:
                print("ERROR\tUnexcept support output: ", statement + '\t>>\t' + output)
                raise NotImplementedError
            else:
                scores.append(score)
        else:
            score, output = need_citation(question, answer, statement, extra_info)
            js.update({
                "support_output": output,
                "support_score": 1 - score if score is not None else None,
            })
            if score is None:
                print("ERROR\tUnexcept need_citation output: ", output)
                raise NotImplementedError
            else:
                scores.append(1 - score)
    if len(scores) == 0:
        return 0, statements_with_citations
    else:
        return np.mean(scores), statements_with_citations


relevant_prompt_template = """You are an expert in evaluating text quality. You will receive a user's question about an uploaded document, a factual statement from an AI assistant's response based on that document, and a snippet from the document (since the document is too long to display in full). Your task is to carefully assess whether the snippet contains some key information of the statement. 

IMPORTANT: Pay special attention to temporal consistency. If the statement contains specific dates, times, or temporal references, these must be explicitly mentioned or clearly derivable from the snippet. Statements that introduce specific dates, times, or temporal details not present in the snippet should be marked as [[Unrelevant]], even if other content matches.

- [[Relevant]] - Some key points of the statement are supported by the snippet or extracted from it.
- [[Unrelevant]] - The statement is almostly unrelated to the snippet, or all key points of the statement are inconsistent with the snippet content.

Ensure that you do not use any information or knowledge outside of the snippet when evaluating. 
Please note that your output must be in English.
Please provide the rating first, followed by the analysis, in the format "Rating: [[...]] Analysis: ...". \n\n{}"""


def relevant_level_to_score(s):
    """
    将相关性转换为分数
    参数:
        s: 包含相关性的字符串
    返回:
        1: 相关
        0: 不相关
        None: 无法判断
    """
    l = re.findall(r'\[\[([ /a-zA-Z]+)\]\]', s)
    if l:
        l = l[0]
        if "unrelevant".lower() in l.lower():
            return 0
        else:
            return 1
    else:
        return None


def is_relevant(question, statement, citation, extra_info):
    """
    判断语句与引用是否相关
    参数:
        question: 用户问题
        statement: 待评估的语句
        citation: 引用内容
    返回:
        score: 评分结果
        output: 模型输出
    """
    prompt = relevant_prompt_template.format(cat_question_statement_context(question, statement, citation))
    for t in range(5):  # 最多尝试5次
        # msg = [{'role': 'user', 'content': prompt}]
        # output = query_llm(msg, model=GPT_MODEL, temperature=0 if t == 0 else 1, max_new_tokens=10, stop="Analysis:", return_usage=True)
        output = test_chat_completion(prompt, extra_info, max_new_tokens=10)
        print("[NBS DEBUG] relevant output type: ", type(output))
        # if isinstance(output, tuple):
        #     output, usage = output
        score = relevant_level_to_score(output)
        # else:
        #     score, usage = None, None
        if score is None:
            print("Unexcept relevant output: ", output)
            if 'Trigger' in output:
                break
            continue
        else:
            break
    return score, output


def score_precision(question, answer, statements_with_citations, extra_info):
    """
    计算引用的精确率
    参数:
        question: 用户问题
        answer: AI回答
        statements_with_citations: 带引用的语句列表
    返回:
        mean_score: 平均分数
        statements_with_citations: 更新后的语句列表
    """
    scores = []
    for js in statements_with_citations:
        statement, citations = js['statement'], js['citation']
        for c in citations:
            score, output = is_relevant(question, statement, c['video_content'], extra_info)
            c.update({
                "relevant_output": output,
                "relevant_score": score,
            })
            if score is None:
                print("ERROR\tUnexcept relevant output: ", output)
                raise NotImplementedError
            else:
                scores.append(score)

    if len(scores) == 0:
        return 0, statements_with_citations
    else:
        # for score in scores:
        #     if score == 0:
        #         return 0, statements_with_citations
        return np.mean(scores), statements_with_citations


def get_citation_score(js, max_statement_num=None, extra_info=None):
    """
    获取引用评分
    参数:
        js: 包含评估数据的字典
        max_statement_num: 最大语句数量限制
    返回:
        更新后的评估数据字典，包含：
        - citation_recall: 引用召回率
        - citation_precision: 引用精确率
        - citation_f1: 引用F1分数
    """

    try:
        question, answer, statements_with_citations = js['query'], js['prediction'], js['statements']

        # 清理回答文本
        answer = re.sub(r"\[citation:\d+\]", "", answer)
        answer = answer.replace('<statement>', '').replace('</statement>', '')

        # 限制语句数量
        if max_statement_num and len(statements_with_citations) > max_statement_num:
            statements_with_citations = statements_with_citations[:max_statement_num]

        # 计算召回率

        recall, statements_with_citations = score_recall(question, answer, statements_with_citations, extra_info)

        # 计算精确率

        precision, statements_with_citations = score_precision(question, answer, statements_with_citations, extra_info)

        # 更新评估结果
        js['citation_recall'] = recall
        js['citation_precision'] = precision
        js['citation_f1'] = 0.0 if recall + precision == 0 else (2 * recall * precision) / (recall + precision)

        return js

    except Exception as e:
        print(f"[DEBUG] Error in get_citation_score: {e}")
        import traceback
        print(f"[DEBUG] Traceback: {traceback.format_exc()}")
        # 返回一个包含默认值的字典，避免程序崩溃
        return {
            'citation_recall': 0.0,
            'citation_precision': 0.0,
            'citation_f1': 0.0
        }
