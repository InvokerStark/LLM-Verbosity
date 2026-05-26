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
# from . import gsm8k, math, prime_math, prime_code

# from verl.utils.reward_score import general, orz, kk, sandbox, reward_model, instruct_follow, asr, nbs, code_complexity
from verl.utils.reward_score import general, kk, sandbox, reward_model, instruct_follow, asr, nbs, code_complexity


def _default_compute_score(data_source, solution_str, ground_truth, extra_info=None):
    if 'code_complexity' in data_source:
        extra_info["data_source"] = "code_complexity"
        return code_complexity.compute_score(solution_str, ground_truth, extra_info)
    elif 'sandbox' in data_source:
        extra_info["data_source"] = "sandbox"
        return sandbox.compute_score(solution_str, ground_truth, extra_info)
    elif 'orz' in data_source:
        extra_info["data_source"] = "orz"
        return orz.compute_score(solution_str, ground_truth, extra_info)
    elif 'kk' in data_source:
        res = kk.compute_score(solution_str, ground_truth)
        return float(res), None
    elif 'general' in data_source:
        extra_info["data_source"] = "general"
        return reward_model.compute_score(solution_str, ground_truth, extra_info)
    elif 'instruct_follow' in data_source:
        extra_info["data_source"] = "instruct_follow"
        return instruct_follow.compute_score(solution_str, ground_truth, extra_info)
    elif 'asr' in data_source:
        extra_info["data_source"] = "asr"
        return asr.compute_score(solution_str, ground_truth, extra_info)
    # elif 'nbs' in data_source:
    #     extra_info["data_source"] = "nbs"
    #     return nbs.compute_score(solution_str, ground_truth, extra_info)
    elif 'long2short' in data_source or "business" in data_source or "translation" in data_source or "yewu_count" in data_source or "up_sixin" in data_source or "up_friend" in data_source or "nbs" in data_source:
        extra_info["data_source"] = data_source
        return general.compute_score(solution_str, ground_truth, extra_info)

    if data_source == 'openai/gsm8k':
        from . import gsm8k
        res = gsm8k.compute_score(solution_str, ground_truth)
    elif data_source in ['lighteval/MATH', 'DigitalLearningGmbH/MATH-lighteval']:
        # from . import math
        # res = math.compute_score(solution_str, ground_truth)

        # Use Math-Verify (https://github.com/huggingface/Math-Verify) for better evaluation accuracy
        from . import math_verify
        res = math_verify.compute_score(solution_str, ground_truth)
    elif data_source in [
            'numina_aops_forum', 'numina_synthetic_math', 'numina_amc_aime', 'numina_synthetic_amc', 'numina_cn_k12',
            'numina_olympiads'
    ]:
        from . import prime_math
        res = prime_math.compute_score(solution_str, ground_truth)
    elif data_source in ['codecontests', 'apps', 'codeforces', 'taco']:
        from . import prime_code
        res = prime_code.compute_score(solution_str, ground_truth, continuous=True)
    elif data_source in ['hiyouga/geometry3k']:
        from . import geo3k
        res = geo3k.compute_score(solution_str, ground_truth)
    else:
        raise NotImplementedError

    if isinstance(res, dict):
        return res
    elif isinstance(res, (int, float, bool)):
        return float(res)
    else:
        return float(res[0])
