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

from omegaconf import ListConfig
import os
from typing import List, Union, Optional
import copy
import pandas as pd
from collections import defaultdict

import torch
import numpy as np
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin

from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F

_COMPLEXITY_METRICS = ["cyclomatic_complexity", "source_lines_of_code", "cognitive_complexity"]


def _inject_complexity_requirement(row_dict, compress_rates, reward_mode='binary'):
    """Compute complexity thresholds from correct rollouts and inject requirement into prompt.

    Args:
        compress_rates: dict mapping metric name -> rate, e.g.
            {"cyclomatic_complexity": 0.8, "source_lines_of_code": 0.6, "cognitive_complexity": 0.4}
        reward_mode: 'binary' or 'sigmoid'
    """
    required = _COMPLEXITY_METRICS + ["answer_score"]
    if not all(col in row_dict for col in required):
        return

    scores = np.array(row_dict["answer_score"])
    correct_mask = scores == 1.0

    thresholds = {}
    p = np.random.uniform(0.0, 1.0)
    for metric in _COMPLEXITY_METRICS:
        base_rate = compress_rates[metric]
        rate = base_rate + p * (1.0 - base_rate)
        vals = np.array(row_dict[metric])
        correct_vals = vals[correct_mask]
        mean_val = float(np.mean(correct_vals)) if len(correct_vals) > 0 else float(np.mean(vals))
        thresholds[metric] = round(mean_val * rate, 1)
        thresholds[metric + "_upper"] = round(mean_val, 1)

    requirement = (
        f"\n\nThe solution should have cyclomatic complexity ≤ {thresholds['cyclomatic_complexity']}, "
        f"source lines of code ≤ {thresholds['source_lines_of_code']}, "
        f"and cognitive complexity ≤ {thresholds['cognitive_complexity']}."
    )

    prompt = row_dict.get(next((k for k in row_dict if k == "prompt"), None))
    if not prompt or len(prompt) == 0:
        return

    content = prompt[0]["content"]
    marker = "<|im_end|>\n<|im_start|>assistant"
    if marker in content:
        pos = content.index(marker)
        content = content[:pos] + requirement + content[pos:]
        prompt[0]["content"] = content

    thresholds["reward_mode"] = reward_mode

    extra_info = row_dict.get("extra_info", {})
    if isinstance(extra_info, dict):
        extra_info["complexity_thresholds"] = thresholds
        row_dict["extra_info"] = extra_info


def collate_fn(data_list: list[dict]) -> dict:
    tensors = defaultdict(list)
    non_tensors = defaultdict(list)

    for data in data_list:
        for key, val in data.items():
            if isinstance(val, torch.Tensor):
                tensors[key].append(val)
            else:
                non_tensors[key].append(val)

    for key, val in tensors.items():
        tensors[key] = torch.stack(val, dim=0)

    for key, val in non_tensors.items():
        non_tensors[key] = np.array(val, dtype=object)

    return {**tensors, **non_tensors}


def process_image(image: dict, max_pixels: int = 2048 * 2048, min_pixels: int = 512 * 512):
    import math
    from io import BytesIO
    from PIL import Image

    if isinstance(image, dict):
        image = Image.open(BytesIO(image['bytes']))

    if (image.width * image.height) > max_pixels:
        resize_factor = math.sqrt(max_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height))

    if (image.width * image.height) < min_pixels:
        resize_factor = math.sqrt(min_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height))

    if image.mode != 'RGB':
        image = image.convert('RGB')

    return image


class RLHFDataset(Dataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(self,
                 parquet_files: Union[str, List[str]],
                 tokenizer: PreTrainedTokenizer,
                 processor: Optional[ProcessorMixin] = None,
                 prompt_key='prompt',
                 image_key='images',
                 max_prompt_length=1024,
                 filter_prompts=True,
                 cache_dir='~/.cache/verl/rlhf',
                 chat_template_func=None,
                 return_raw_chat=False,
                 truncation='error',
                 filter_overlong_prompts=True,
                 complexity_compress_rates=None,
                 complexity_reward_mode='binary'):
        if not isinstance(parquet_files, (List, ListConfig)):
            parquet_files = [parquet_files]

        self.parquet_files = copy.deepcopy(parquet_files)
        self.original_parquet_files = copy.deepcopy(parquet_files)  # use for resume
        self.cache_dir = os.path.expanduser(cache_dir)
        self.tokenizer = tokenizer
        self.processor = processor

        self.prompt_key = prompt_key
        self.image_key = image_key
        self.max_prompt_length = max_prompt_length
        self.filter_prompts = filter_prompts

        self.return_raw_chat = return_raw_chat
        self.chat_template_func = chat_template_func
        self.truncation = truncation
        self.filter_overlong_prompts = filter_overlong_prompts
        self.complexity_compress_rates = complexity_compress_rates
        self.complexity_reward_mode = complexity_reward_mode

        # whether to store the dataset in state_dict()
        # default not store
        self.serialize_dataset = False
        self._download()
        self._read_files_and_tokenize()

    def _download(self, use_origin_parquet=False):
        from verl.utils.fs import copy_to_local
        parquet_files = self.parquet_files if not use_origin_parquet else self.original_parquet_files
        for i, parquet_file in enumerate(parquet_files):
            self.parquet_files[i] = copy_to_local(src=parquet_file, cache_dir=self.cache_dir)

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.parquet_files:
            # read parquet files and cache
            dataframe = pd.read_parquet(parquet_file)
            dataframes.append(dataframe)
        self.dataframe = pd.concat(dataframes)

        print(f'dataset len: {len(self.dataframe)}')

        if self.complexity_compress_rates:
            self._inject_all_complexity_requirements()

        # filter out too long prompts (after complexity injection so length check is accurate)
        if self.filter_overlong_prompts:
            tokenizer = self.tokenizer
            prompt_key = self.prompt_key
            # self.dataframe = self.dataframe[self.dataframe.apply(lambda doc: len(
            #     tokenizer.apply_chat_template(doc[prompt_key], add_generation_prompt=True)) <= self.max_prompt_length,
            #                                                      axis=1)]
            self.dataframe = self.dataframe[self.dataframe.apply(lambda doc: len(
                tokenizer.encode(doc[prompt_key][0]['content'], add_special_tokens=False)) <= self.max_prompt_length,
                                                             axis=1)]

            print(f'filter dataset len: {len(self.dataframe)}')

    def _inject_all_complexity_requirements(self):
        """Inject complexity thresholds into all prompts in the dataframe."""
        required = _COMPLEXITY_METRICS + ["answer_score"]
        if not all(col in self.dataframe.columns for col in required):
            print('[complexity injection] skipped: missing columns')
            return

        count = 0
        for idx in self.dataframe.index:
            row_dict = self.dataframe.loc[idx].to_dict()
            _inject_complexity_requirement(row_dict, self.complexity_compress_rates, self.complexity_reward_mode)
            count += 1
        print(f'[complexity injection] injected {count} prompts, rates={self.complexity_compress_rates}, reward_mode={self.complexity_reward_mode}')

    def resume_dataset_state(self):
        self.serialize_dataset = False if hasattr(self, 'original_parquet_files') else True
        # resume dataframe if not it's serialized in data.pt
        if not self.serialize_dataset:
            self._download(use_origin_parquet=True)  # download and resume from original parquet files
            self._read_files_and_tokenize()
        else:
            print(r'old dataloader ckpt file is used, please train from scratch for better ckpt performance')

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        row_dict: dict = self.dataframe.iloc[item].to_dict()

        chat = row_dict.pop(self.prompt_key)

#         prompt_with_chat_template = self.tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
        prompt_with_chat_template = chat[0]['content']

        is_multi_modal = self.image_key in row_dict
        if is_multi_modal:  # expand image token
            raw_prompt = prompt_with_chat_template.replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>')
            row_dict['multi_modal_data'] = {'image': [process_image(image) for image in row_dict.pop(self.image_key)]}
            image_inputs = self.processor.image_processor(row_dict['multi_modal_data']['image'], return_tensors='pt')
            image_grid_thw = image_inputs['image_grid_thw']
            row_dict['multi_modal_inputs'] = {key: val for key, val in image_inputs.items()}

            if image_grid_thw is not None:
                merge_length = self.processor.image_processor.merge_size**2
                index = 0
                while '<image>' in prompt_with_chat_template:
                    prompt_with_chat_template = prompt_with_chat_template.replace(
                        '<image>',
                        '<|vision_start|>' + '<|placeholder|>' * (image_grid_thw[index].prod() // merge_length) +
                        '<|vision_end|>',
                        1,
                    )
                    index += 1

                prompt_with_chat_template = prompt_with_chat_template.replace('<|placeholder|>',
                                                                              self.processor.image_token)
        else:
            raw_prompt = prompt_with_chat_template

        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(prompt=prompt_with_chat_template,
                                                                         tokenizer=self.tokenizer,
                                                                         max_length=self.max_prompt_length,
                                                                         pad_token_id=self.tokenizer.pad_token_id,
                                                                         left_pad=True,
                                                                         truncation=self.truncation)

        if is_multi_modal:
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids[0],
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask[0],
            )  # (3, seq_len)
        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict['input_ids'] = input_ids[0]
        row_dict['attention_mask'] = attention_mask[0]
        row_dict['position_ids'] = position_ids[0]
        row_dict['raw_prompt_ids'] = self.tokenizer.encode(raw_prompt, add_special_tokens=False)

        # encode prompts without chat template
        if self.return_raw_chat:
            row_dict['raw_prompt'] = chat.tolist()

        # add index for each prompt
        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index

        return row_dict

    def __getstate__(self):
        if not self.serialize_dataset:
            state = self.__dict__.copy()

            if 'dataframe' in state:
                del state['dataframe']
            return state
        return self.__dict__.copy()
