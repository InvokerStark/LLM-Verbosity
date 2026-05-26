import argparse
import requests
import subprocess
import random
import re
import os
import json
import time
from openai import OpenAI
from json_repair import repair_json
from py_common.addressing.bili_selector import BiliSelector

math_verify_prompt = """你是数学答案的检查员。对于给定的问题，你需要对比标准答案和模型答案是否一致。

你只需要关注模型答案的正确性，对于以下这些差别可以忽略:
- 格式 (比如 \\boxed{{}} 和普通文本)
- 多选题形式 (比如 “A” 和完整答案)
- 坐标对或答案的顺序
- 等价的数学表达或符号差异

输出格式为:
{{
	\"判断原因\": \"xxx\"
	\"一致性\":\"一致/不一致\",
}}

-----题目begin -------

{problem}

-----题目end -------

-----标准答案begin -------

{ground_truth}

-----标准答案end -------

-----模型答案begin -------

{generation}

-----模型答案end -------"""


def chat_completion_openai(client, model, query):
    messages = []
    messages.append(
        {"role": "system", "content": f"You are Qwen, created by Alibaba Cloud. You are a helpful assistant."})
    messages.append({"role": "user", "content": query})
    extra_body = {
        "top_k": 50,
        "repetition_penalty": 1.0,
    }
    chat_response = client.chat.completions.create(
        model=model,
        stream=False,
        messages=messages,
        temperature=0.6,
        top_p=0.7,
        max_tokens=8192,
        extra_body=extra_body,
    )
    response = chat_response.choices[0].message.content
    if response:
        return response
    else:
        return None


def test_chat_completion(query, ip, port):
    openai_api_key = "EMPTY"
    openai_api_base = f"http://{ip}:{port}/v1"

    client = OpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )
    model = client.models.list().data[0].id

    response = chat_completion_openai(client, model, query)
    return response


def is_llm_equal(answer, ground_truth, extra_info):
    question = extra_info["question"]
    query = math_verify_prompt.format(problem=question, ground_truth=ground_truth, generation=answer)
    genRM_app_address = "http://infra.beats-app.prod-beats-infer-2"
    if genRM_app_address is not None:
        _GENRM_APP_ADDRESS = genRM_app_address
        _SELECTOR_CONFIG = {'loadbalancer': {'type': 'random'}}
        _orz_selector = BiliSelector(_GENRM_APP_ADDRESS, _SELECTOR_CONFIG)
        node = _orz_selector.select()
        ip, port = node.ip, node.port
    else:
        ip = extra_info["llm_server_ip"]
        port_list = extra_info["llm_server_port"].split("/")
        port = random.choice(port_list)
    response = test_chat_completion(query=query, ip=ip, port=port)
    if not response:
        return False, ""
    try:
        generation_ = repair_json(response)
        response_ = json.loads(generation_)
        flag = response_["一致性"]
        if flag == "一致":
            return True, response
        else:
            return False, response
    except:
        return False, ""

# answer = "1+1等于2"
# ground_truth = "\\boxed{{2}}"
# question = "1+1等于几"
# print(is_llm_equal(answer, ground_truth, question))
