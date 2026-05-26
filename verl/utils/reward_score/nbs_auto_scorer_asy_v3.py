import os, sys
import json
import re
import numpy as np
import asyncio
import aiohttp
import random
import time
import logging
from functools import lru_cache
import hashlib
import openai
import traceback

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 设置系统路径
sys.path.append('../')


# 异步HTTP客户端管理
class AsyncHTTPClient:
    def __init__(self, extra_info, max_connections=50):
        self.extra_info = extra_info
        self.session = None
        self.max_connections = max_connections
        self.connector = aiohttp.TCPConnector(limit_per_host=max_connections)
        # self.port_list = self.extra_info["llm_server_port"].split("/")
        # self.ip = self.extra_info["llm_server_ip"]
        self.model = None  # 稍后初始化
        self.instruct_follow_app_address = "http://infra.beats-app.prod-beats-infer-2"

    def _get_base_url(self):
        # if self.instruct_follow_app_address is not None:
        # 使用负载均衡逻辑
        from verl.utils.reward_score.instruct_follow import BiliSelector
        _selector_config = {'loadbalancer': {'type': 'random'}}
        _instruct_follow_selector = BiliSelector(self.instruct_follow_app_address, _selector_config)
        node = _instruct_follow_selector.select()
        ip, port = node.ip, node.port
        # else:
        #     # 回退到默认逻辑
        #     ip = self.ip
        #     port = random.choice(self.port_list)
        return f"http://{ip}:{port}/v1"

    async def __aenter__(self):
        self.session = aiohttp.ClientSession(connector=self.connector)
        # 获取模型名称
        if self.model is None:
            await self._get_model_name()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.session.close()

    async def _get_model_name(self):
        """获取模型名称"""
        # 尝试从extra_info中获取模型名称

        # 如果没有配置，则尝试通过API获取

        base_url = self._get_base_url()

        try:
            # 使用OpenAI客户端获取模型名称
            client = openai.OpenAI(
                api_key="EMPTY",
                base_url=base_url
            )
            models = client.models.list()
            if models.data:
                self.model = models.data[0].id
                logger.info(f"Auto-detected model: {self.model}")
            else:
                self.model = "Qwen2.5-72B-Instruct"  # 默认模型
                logger.warning(f"No models found, using default: {self.model}")
        except Exception as e:
            self.model = "qwen"  # 默认模型
            logger.error(f"Failed to get model name: {e}, using default: {self.model}")

    async def async_chat_completion(self, messages, max_tokens=10):
        """异步发送聊天完成请求"""
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "top_p": 0.9,
            "max_tokens": max_tokens,
            "extra_body": {"top_k": 10, "repetition_penalty": 1.0}
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer EMPTY"
        }

        url = self._get_base_url() + "/chat/completions"
        try:
            async with self.session.post(url, json=payload, headers=headers) as response:
                if response.status != 200:
                    error_text = await response.text()
                    logger.error(f"API request failed: {response.status} - {error_text}")
                    return f"API request failed: {response.status} - {error_text}"

                data = await response.json()
                return data["choices"][0]["message"]["content"]
        except Exception as e:
            logger.error(f"API connection error: {str(e)}")
            return f"Connection error: {str(e)}"


# 缓存函数
@lru_cache(maxsize=1000)
def get_prompt_hash(prompt):
    """计算提示的哈希值用于缓存"""
    return hashlib.md5(prompt.encode('utf-8')).hexdigest()


# 异步评估函数
async def async_need_citation(question, answer, sentence, extra_info, http_client):
    """异步判断是否需要引用"""
    prompt = need_citation_prompt_template.format(cat_qa_and_statement(question, answer, sentence))

    messages = [
        {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
        {"role": "user", "content": prompt}
    ]

    try:
        output = await http_client.async_chat_completion(messages, max_tokens=10)
        score = need_citation_to_score(output)
        return score, output
    except Exception as e:
        logger.error(f"Error in async_need_citation: {e}")
        return None, str(e)


async def async_is_support(question, statement, context, extra_info, http_client):
    """异步判断支持程度"""
    if not context:
        return 0, "No matched citation"

    prompt = support_prompt_template.format(cat_question_statement_context(question, statement, context))

    messages = [
        {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
        {"role": "user", "content": prompt}
    ]

    try:
        output = await http_client.async_chat_completion(messages, max_tokens=10)
        score = support_level_to_score(output)
        return score, output
    except Exception as e:
        logger.error(f"Error in async_is_support: {e}")
        return None, str(e)


async def async_is_relevant(question, statement, citation, extra_info, http_client):
    """异步判断相关性"""
    prompt = relevant_prompt_template.format(cat_question_statement_context(question, statement, citation))

    messages = [
        {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
        {"role": "user", "content": prompt}
    ]

    try:
        output = await http_client.async_chat_completion(messages, max_tokens=10)
        score = relevant_level_to_score(output)
        return score, output
    except Exception as e:
        logger.error(f"Error in async_is_relevant: {e}")
        return None, str(e)


# 异步评分函数
async def async_score_recall(question, answer, statements_with_citations, extra_info, http_client):
    """异步计算召回率"""
    tasks = []

    for js in statements_with_citations:
        statement = js['statement']
        citations = js['citation']
        matched_citations = [c['video_content'] for c in citations]

        if matched_citations:
            context = '\n\n'.join(matched_citations).strip()
            task = async_is_support(question, statement, context, extra_info, http_client)
            tasks.append(('support', js, task))
        else:
            task = async_need_citation(question, answer, statement, extra_info, http_client)
            tasks.append(('citation', js, task))

    results = await asyncio.gather(*[t[2] for t in tasks], return_exceptions=True)

    scores = []
    for idx, result in enumerate(results):
        task_type, js = tasks[idx][0], tasks[idx][1]

        if isinstance(result, Exception):
            logger.error(f"Error in recall task: {result}")
            js["support_output"] = f"Error: {str(result)}"
            js["support_score"] = None
            continue

        score, output = result
        if task_type == 'citation':
            # 对于无引用的情况，处理方式不同
            score = 1 - score if score is not None else None

        js["support_output"] = output
        js["support_score"] = score

        if score is not None:
            scores.append(score)

    valid_scores = [s for s in scores if s is not None]
    return np.mean(valid_scores) if valid_scores else 0, statements_with_citations


async def async_score_precision(question, answer, statements_with_citations, extra_info, http_client):
    """异步计算精确率"""
    tasks = []
    score_map = {}

    for js_idx, js in enumerate(statements_with_citations):
        statement = js['statement']
        for cit_idx, citation in enumerate(js['citation']):
            task = async_is_relevant(question, statement, citation['video_content'], extra_info, http_client)
            tasks.append(task)
            score_map[len(tasks) - 1] = (js, citation)

    results = await asyncio.gather(*tasks, return_exceptions=True)

    scores = []
    for idx, result in enumerate(results):
        if idx not in score_map:
            continue

        js, citation = score_map[idx]

        if isinstance(result, Exception):
            logger.error(f"Error in precision task: {result}")
            citation["relevant_output"] = f"Error: {str(result)}"
            citation["relevant_score"] = None
            continue

        score, output = result
        citation["relevant_output"] = output
        citation["relevant_score"] = score

        if score is not None:
            scores.append(score)

    valid_scores = [s for s in scores if s is not None]
    return np.mean(valid_scores) if valid_scores else 0, statements_with_citations


# 主评分函数（异步优化版）
async def async_get_citation_score(js, max_statement_num=None, extra_info=None):
    """异步获取引用评分"""
    try:
        start_time = time.time()
        question = js['query']
        answer = js['prediction']
        statements_with_citations = js['statements']

        # 清理回答文本
        answer = re.sub(r"\[citation:\d+\]", "", answer)
        answer = answer.replace('<statement>', '').replace('</statement>', '')

        # 限制语句数量
        if max_statement_num and len(statements_with_citations) > max_statement_num:
            statements_with_citations = statements_with_citations[:max_statement_num]

        # 创建异步HTTP客户端
        async with AsyncHTTPClient(extra_info) as http_client:
            # 并发执行召回率和精确率评估
            recall_task = async_score_recall(question, answer, statements_with_citations, extra_info, http_client)
            precision_task = async_score_precision(question, answer, statements_with_citations, extra_info, http_client)

            recall_result, precision_result = await asyncio.gather(recall_task, precision_task)

            recall, statements_with_citations = recall_result
            precision, statements_with_citations = precision_result

            # 计算F1分数
            f1 = 0.0
            if recall + precision > 0:
                f1 = (2 * recall * precision) / (recall + precision)

            # 更新结果
            js['citation_recall'] = recall
            js['citation_precision'] = precision
            js['citation_f1'] = f1

            end_time = time.time()
            logger.info(f"Processed citation score in {end_time - start_time:.2f} seconds")

            return js

    except Exception as e:
        logger.error(f"Error in async_get_citation_score: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return {
            'citation_recall': 0.0,
            'citation_precision': 0.0,
            'citation_f1': 0.0
        }


# 同步接口（保持与原始代码兼容）
def get_citation_score(js, max_statement_num=None, extra_info=None):
    """同步接口，内部调用异步实现"""
    return asyncio.run(async_get_citation_score(js, max_statement_num, extra_info))


# ========== 以下为原有的辅助函数（保持不变） ==========

def split_by_period_and_newline(text):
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
            buf += '\n'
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


need_citation_prompt_template = """You are an expert in evaluating text quality. You will receive a user's question regarding their uploaded document (due to the length of the document, it is not shown to you), an AI assistant's response based on the document, and a sentence from the response. Your task is to determine whether this sentence is a factual statement made based on the information in the document that requires citation, rather than an introductory sentence, transition sentence, or a summary, reasoning, or inference based on the previous response.
Ensure that you do not use any other external information during your evaluation. 
Please note that your output must be in English.
Please first provide your judgment (answer with [[Yes]] or [[No]]), then provide your analysis in the format "Need Citation: [[Yes/No]] Analysis: ...".
#### special situation ###
- If a sentence makes a meta-statement about the response itself (e.g., commenting on its structure, quality, completeness, or source reliability), then: Output: Need Citation: [[Yes]].\n\n{}"""


def cat_qa_and_statement(question, answer, statement):
    prompt = f"<question>\n{question.strip()}\n</question>\n\n<response>\n{answer.strip()}\n</response>\n\n<sentence>\n{statement.strip()}\n</sentence>"
    return prompt


def need_citation_to_score(s):
    l = re.findall(r'\[\[([ /a-zA-Z]+)\]\]', s)
    if l:
        l = l[0]
        if "yes".lower() in l.lower():
            return 1
        else:
            return 0
    else:
        return None


def need_citation_to_score_v2(s):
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
        for i in l:
            if "yes".lower() in i.lower():
                return 1
        return 0
    else:
        return None


support_prompt_template = """You are an expert in evaluating text quality. You will receive a user's question about an uploaded document, a factual statement from an AI assistant's response based on that document, and a snippet from the document (since the document is too long to display in full). Your task is to carefully assess whether this statement is supported by the snippet. Please use the following scale to generate your rating:
- [[Fully supported]] - Most information in the statement is supported by or extracted from the snippet. This applies only to cases where the statement and parts of the snippet are almost identical. 
- [[Partially supported]] - More than half of the content in the statement is supported by the snippet, but a small portion is either not mentioned or contradicts the snippet. For example, if the statement has two key points and the snippet supports only one of them, it should be considered [Partially supported].
- [[No support]] - The statement is largely unrelated to the snippet, or most key points in the statement do not align with the content of the snippet.
Ensure that you do not use any information or knowledge outside of the snippet when evaluating. 
Please note that your output must be in English.
Please provide the rating first, followed by the analysis, in the format "Rating: [[...]] Analysis: ...". \n\n{}"""


def cat_question_statement_context(question, statement, context):
    prompt = f"<question>\n{question.strip()}\n</question>\n\n<snippet>\n{context.strip()}\n</snippet>\n\n<statement>\n{statement.strip()}\n</statement>\n\n"
    return prompt


def support_level_to_score(s):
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


relevant_prompt_template = """You are an expert in evaluating text quality. You will receive a user's question about an uploaded document, a factual statement from an AI assistant's response based on that document, and a snippet from the document (since the document is too long to display in full). Your task is to carefully assess whether the snippet contains some key information of the statement. 

IMPORTANT: Pay special attention to temporal consistency. If the statement contains specific dates, times, or temporal references, these must be explicitly mentioned or clearly derivable from the snippet. Statements that introduce specific dates, times, or temporal details not present in the snippet should be marked as [[Unrelevant]], even if other content matches.

- [[Relevant]] - Some key points of the statement are supported by the snippet or extracted from it.
- [[Unrelevant]] - The statement is almostly unrelated to the snippet, or all key points of the statement are inconsistent with the snippet content.

Ensure that you do not use any information or knowledge outside of the snippet when evaluating. 
Please note that your output must be in English.
Please provide the rating first, followed by the analysis, in the format "Rating: [[...]] Analysis: ...". \n\n{}"""


def relevant_level_to_score(s):
    l = re.findall(r'\[\[([ /a-zA-Z]+)\]\]', s)
    if l:
        l = l[0]
        if "unrelevant".lower() in l.lower():
            return 0
        else:
            return 1
    else:
        return None
