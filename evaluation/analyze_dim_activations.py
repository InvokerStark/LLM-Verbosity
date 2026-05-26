"""
逐 Token 激活分析：dim 1838/2276 在代码生成过程中的激活模式

将 prompt + 正确代码拼接后喂给模型（causal mask 保证等价于逐 token 生成），
记录每个 token 位置上目标维度的激活值，按 token 类型分组统计。

用法:
  # 使用评测结果中的正确代码
  python analyze_dim_activations.py --model_path /path/to/Qwen3-8B \
      --code_source /path/to/humanevalplus_Qwen3-8B_crl.json

  # 仅分析 prompt（旧模式）
  python analyze_dim_activations.py --model_path /path/to/Qwen3-8B
"""

import argparse
import os
import json
import re
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


TOKEN_CATEGORIES = {
    "control_flow": {"if", "else", "elif", "for", "while", "break", "continue", "pass", "match", "case"},
    "exception":    {"try", "except", "finally", "raise", "assert"},
    "definition":   {"def", "class", "return", "yield", "lambda"},
    "logic_op":     {"and", "or", "not", "in", "is"},
    "import":       {"import", "from", "as"},
    "context":      {"with"},
    "bracket":      {"(", ")", "[", "]", "{", "}"},
    "punctuation":  {":", ";", ",", ".", "->", "=", "==", "!=", ">=", "<=", ">", "<", "+", "-", "*", "/", "%", "**"},
    "string_delim": {"'", '"', '"""', "'''", "f'", 'f"'},
}

CATEGORY_LOOKUP = {}
for cat, tokens in TOKEN_CATEGORIES.items():
    for t in tokens:
        CATEGORY_LOOKUP[t] = cat


def classify_token(token_str):
    stripped = token_str.strip()
    if stripped in CATEGORY_LOOKUP:
        return CATEGORY_LOOKUP[stripped]
    if stripped.startswith("Ġ") or stripped.startswith("▁"):
        inner = stripped[1:]
        if inner in CATEGORY_LOOKUP:
            return CATEGORY_LOOKUP[inner]
    if not stripped or stripped.isspace():
        return "whitespace"
    if re.match(r"^\s*\n", token_str):
        return "newline"
    if stripped.replace("_", "").isalnum() and not stripped[0].isdigit():
        return "identifier"
    if stripped.isdigit() or re.match(r"^[0-9.]+$", stripped):
        return "number"
    if stripped.startswith("#"):
        return "comment"
    return "other"


SELECTED_TASKS = [
    "HumanEval/0",    # has_close_elements - 简单循环+条件
    "HumanEval/2",    # truncate_number - 简单数学
    "HumanEval/10",   # make_palindrome - 字符串+循环
    "HumanEval/22",   # filter_integers - 类型判断+列表推导
    "HumanEval/31",   # is_prime - 嵌套循环+条件
    "HumanEval/36",   # fizz_buzz - 多条件
    "HumanEval/50",   # encode_shift - 字符串处理
    "HumanEval/64",   # vowels_count - 循环+条件+异常处理
    "HumanEval/100",  # make_a_pile - 数学+列表
    "HumanEval/115",  # max_fill - 嵌套循环+数学
]


def load_problems(data_path, task_ids):
    df = pd.read_parquet(data_path)

    def _load(v):
        return json.loads(v) if isinstance(v, str) else v

    problems = []
    for _, row in df.iterrows():
        extra = _load(row["extra_info"])
        tid = extra["task_id"]
        if tid in task_ids:
            prompt_list = _load(row["prompt"])
            content = prompt_list[0]["content"]
            problems.append({"task_id": tid, "chat_prompt": content})

    found = {p["task_id"] for p in problems}
    missing = set(task_ids) - found
    if missing:
        print(f"WARNING: 未找到 {missing}，将使用前 {len(task_ids)} 道题")
        for _, row in df.iterrows():
            extra = _load(row["extra_info"])
            tid = extra["task_id"]
            if tid not in found:
                prompt_list = _load(row["prompt"])
                content = prompt_list[0]["content"]
                problems.append({"task_id": tid, "chat_prompt": content})
                found.add(tid)
                if len(problems) >= len(task_ids):
                    break

    problems.sort(key=lambda p: task_ids.index(p["task_id"]) if p["task_id"] in task_ids else 999)
    return problems


def load_code_source(code_source_path, task_ids):
    """从评测结果 JSON 中加载通过的代码"""
    with open(code_source_path) as f:
        results = json.load(f)
    code_map = {}
    for r in results:
        tid = r["task_id"]
        if tid in task_ids and tid not in code_map:
            if r.get("pass_ratio", 0) == 1.0 and r.get("extracted_code"):
                code_map[tid] = r["extracted_code"]
    return code_map


def build_full_input(chat_prompt, code):
    """拼接 prompt + 代码，模拟生成过程
    prompt 以 <think>\n 结尾，拼接 </think>\n\n```python\n{code}\n```
    """
    return chat_prompt + f"</think>\n\n```python\n{code}\n```"


def collect_activations(model, tokenizer, text, layers, dims):
    """前向推理，收集指定层+维度的逐 token 激活值"""
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"][0]

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    tokens = []
    for tid in input_ids:
        tokens.append(tokenizer.decode([tid.item()]))

    result = {}
    for l in layers:
        hs = outputs.hidden_states[l + 1][0].float().cpu().numpy()  # [seq_len, hidden_dim]
        result[l] = {}
        for d in dims:
            result[l][d] = hs[:, d].tolist()

    return tokens, result


def find_code_boundary(tokenizer, chat_prompt, full_text):
    """找到代码区域在 token 序列中的起止位置"""
    prompt_ids = tokenizer(chat_prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    # 代码区域从 prompt 结束后开始（跳过 </think>\n\n```python\n）
    # 简单方法：prompt token 数量就是 code 区域的起点附近
    return len(prompt_ids)


def analyze_per_problem(tokens, activations, dims, layers, task_id, code_start_idx=0):
    """分析单个 problem 的逐 token 激活"""
    print(f"\n{'='*80}")
    print(f"  {task_id}")
    print(f"  Token 数量: {len(tokens)} (prompt: {code_start_idx}, code: {len(tokens)-code_start_idx})")
    print(f"{'='*80}")

    for l in layers:
        for d in dims:
            vals = np.array(activations[l][d])

            if code_start_idx > 0:
                code_vals = vals[code_start_idx:]
                print(f"\n  Layer {l}, Dim {d}:")
                print(f"    全序列: mean={vals.mean():+.2f}  std={vals.std():.2f}")
                print(f"    代码区: mean={code_vals.mean():+.2f}  std={code_vals.std():.2f}")
            else:
                print(f"\n  Layer {l}, Dim {d}:  mean={vals.mean():+.2f}  std={vals.std():.2f}")

            sorted_idx = np.argsort(vals)

            print(f"    Top-5 激活:")
            for rank, i in enumerate(sorted_idx[-5:][::-1]):
                cat = classify_token(tokens[i])
                region = "code" if i >= code_start_idx and code_start_idx > 0 else "prompt"
                ctx_start = max(0, i - 2)
                ctx_end = min(len(tokens), i + 3)
                ctx = "".join(tokens[ctx_start:ctx_end]).replace("\n", "\\n")[:60]
                print(f"      #{rank+1}  pos={i:>4d}  val={vals[i]:>+8.2f}  "
                      f"[{cat}]  ({region})  ctx: ...{ctx}...")

            print(f"    Bottom-5 激活:")
            for rank, i in enumerate(sorted_idx[:5]):
                cat = classify_token(tokens[i])
                region = "code" if i >= code_start_idx and code_start_idx > 0 else "prompt"
                ctx_start = max(0, i - 2)
                ctx_end = min(len(tokens), i + 3)
                ctx = "".join(tokens[ctx_start:ctx_end]).replace("\n", "\\n")[:60]
                print(f"      #{rank+1}  pos={i:>4d}  val={vals[i]:>+8.2f}  "
                      f"[{cat}]  ({region})  ctx: ...{ctx}...")


def aggregate_statistics(all_results, dims, layers):
    """跨所有 problem 汇总统计"""
    print(f"\n\n{'#'*80}")
    print(f"  跨 {len(all_results)} 个 Problem 汇总统计")
    print(f"{'#'*80}")

    for l in layers:
        for d in dims:
            cat_values = {}
            for tokens, activations, code_start in all_results:
                vals = activations[l][d]
                for i, (tok, val) in enumerate(zip(tokens, vals)):
                    cat = classify_token(tok)
                    if cat not in cat_values:
                        cat_values[cat] = []
                    cat_values[cat].append(val)

            print(f"\n  Layer {l}, Dim {d} — 按 Token 类型分组:")
            print(f"  {'category':>16s}  {'count':>6s}  {'mean':>8s}  {'std':>8s}  {'median':>8s}  {'p5':>8s}  {'p95':>8s}")
            print(f"  {'-'*72}")

            all_vals = []
            for cat in cat_values:
                all_vals.extend(cat_values[cat])
            global_mean = np.mean(all_vals)

            rows = []
            for cat, vals in cat_values.items():
                arr = np.array(vals)
                rows.append((cat, len(vals), arr.mean(), arr.std(), np.median(arr),
                             np.percentile(arr, 5), np.percentile(arr, 95)))
            rows.sort(key=lambda r: r[2], reverse=True)

            for cat, cnt, mean, std, med, p5, p95 in rows:
                marker = " **" if abs(mean - global_mean) > 0.5 * np.std(all_vals) else ""
                print(f"  {cat:>16s}  {cnt:>6d}  {mean:>+8.2f}  {std:>8.2f}  {med:>+8.2f}  {p5:>+8.2f}  {p95:>+8.2f}{marker}")

            print(f"  {'GLOBAL':>16s}  {len(all_vals):>6d}  {global_mean:>+8.2f}  {np.std(all_vals):>8.2f}")


def aggregate_code_only(all_results, dims, layers):
    """只统计代码区域的 token"""
    print(f"\n\n{'#'*80}")
    print(f"  代码区域 Token 统计 (排除 prompt)")
    print(f"{'#'*80}")

    for l in layers:
        for d in dims:
            cat_values = {}
            for tokens, activations, code_start in all_results:
                if code_start == 0:
                    continue
                vals = activations[l][d]
                for i in range(code_start, len(tokens)):
                    cat = classify_token(tokens[i])
                    if cat not in cat_values:
                        cat_values[cat] = []
                    cat_values[cat].append(vals[i])

            if not cat_values:
                continue

            print(f"\n  Layer {l}, Dim {d} — 代码区 Token 类型分组:")
            print(f"  {'category':>16s}  {'count':>6s}  {'mean':>8s}  {'std':>8s}")
            print(f"  {'-'*48}")

            all_vals = []
            for v in cat_values.values():
                all_vals.extend(v)
            global_mean = np.mean(all_vals)
            global_std = np.std(all_vals)

            rows = []
            for cat, vals in cat_values.items():
                arr = np.array(vals)
                rows.append((cat, len(vals), arr.mean(), arr.std()))
            rows.sort(key=lambda r: r[2], reverse=True)

            for cat, cnt, mean, std in rows:
                marker = " **" if abs(mean - global_mean) > 0.5 * global_std else ""
                print(f"  {cat:>16s}  {cnt:>6d}  {mean:>+8.2f}  {std:>8.2f}{marker}")

            print(f"  {'GLOBAL':>16s}  {len(all_vals):>6d}  {global_mean:>+8.2f}  {global_std:>8.2f}")


def ttest_analysis(all_results, dims, layers):
    """t-test: 严格复杂度 token vs 其他"""
    import math

    def welch_t(a, b):
        n1, n2 = len(a), len(b)
        m1, m2 = np.mean(a), np.mean(b)
        v1, v2 = np.var(a, ddof=1), np.var(b, ddof=1)
        denom = v1/n1 + v2/n2
        if denom <= 0:
            return 0.0
        t = (m1 - m2) / math.sqrt(denom)
        return t

    # 严格复杂度 token：只有直接贡献 CC/Cog 的关键字
    strict_complexity = {"if", "elif", "else", "for", "while", "try", "except"}
    simple_cats = {"identifier", "number", "whitespace"}

    print(f"\n\n{'#'*80}")
    print(f"  严格复杂度 token (if/elif/else/for/while/try/except) vs 简单 token")
    print(f"{'#'*80}")

    for d_name in dims:
        print(f"\n  === Dim {d_name} ===")
        print(f"  {'Layer':>5s}  {'复杂度':>10s}  {'n_cx':>5s}  {'简单':>10s}  {'n_si':>6s}  {'差异':>10s}  {'%':>7s}  {'t':>8s}")
        print(f"  {'-'*70}")

        for l in layers:
            cx_vals = []
            si_vals = []
            for tokens, activations, code_start in all_results:
                vals = activations[l][d_name]
                for i, (tok, val) in enumerate(zip(tokens, vals)):
                    stripped = tok.strip()
                    if stripped in strict_complexity:
                        cx_vals.append(val)
                    elif classify_token(tok) in simple_cats:
                        si_vals.append(val)

            if len(cx_vals) < 3 or len(si_vals) < 5:
                continue

            cx = np.array(cx_vals)
            si = np.array(si_vals)
            t = welch_t(cx, si)
            diff = cx.mean() - si.mean()
            pct = diff / abs(si.mean()) * 100 if si.mean() != 0 else 0
            marker = " ***" if abs(t) > 3.3 else " **" if abs(t) > 2.6 else " *" if abs(t) > 2.0 else ""
            print(f"  {l:>5d}  {cx.mean():>+10.2f}  {len(cx_vals):>5d}  {si.mean():>+10.2f}  {len(si_vals):>6d}  {diff:>+10.2f}  {pct:>+6.1f}%  {t:>+8.2f}{marker}")


def per_keyword_analysis(all_results, dims, layers):
    """逐关键字激活值统计，看具体哪个关键字激活最高"""
    keywords = [
        "if", "elif", "else", "for", "while",
        "try", "except", "finally", "raise", "assert",
        "def", "class", "return", "yield", "lambda",
        "with", "import", "from",
        "and", "or", "not", "in", "is",
        "break", "continue", "pass",
    ]

    print(f"\n\n{'#'*80}")
    print(f"  逐关键字激活值统计")
    print(f"{'#'*80}")

    for d_name in dims:
        # 选关键层展示
        display_layers = [l for l in layers if l in (0, 5, 10, 15, 20, 25, 30, 34)]
        if not display_layers:
            display_layers = layers[::max(1, len(layers)//8)]

        # 先收集全局均值作为 baseline
        global_means = {}
        for l in display_layers:
            all_vals = []
            for tokens, activations, code_start in all_results:
                all_vals.extend(activations[l][d_name])
            global_means[l] = np.mean(all_vals)

        print(f"\n  === Dim {d_name} ===")
        header = f"  {'keyword':>12s}  {'n':>5s}"
        for l in display_layers:
            header += f"  {'L'+str(l):>8s}"
        print(header)
        print(f"  {'-'*(18 + 10*len(display_layers))}")

        # global baseline row
        row = f"  {'[GLOBAL]':>12s}  {'':>5s}"
        for l in display_layers:
            row += f"  {global_means[l]:>+8.1f}"
        print(row)
        print(f"  {'-'*(18 + 10*len(display_layers))}")

        kw_data = {}
        for kw in keywords:
            kw_data[kw] = {l: [] for l in display_layers}

        for tokens, activations, code_start in all_results:
            for i, tok in enumerate(tokens):
                stripped = tok.strip()
                if stripped in kw_data:
                    for l in display_layers:
                        kw_data[stripped][l].append(activations[l][d_name][i])

        rows = []
        for kw in keywords:
            counts = [len(kw_data[kw][l]) for l in display_layers]
            n = max(counts) if counts else 0
            if n == 0:
                continue
            means = {}
            for l in display_layers:
                if kw_data[kw][l]:
                    means[l] = np.mean(kw_data[kw][l])
                else:
                    means[l] = None
            # sort by last layer mean (descending)
            last_l = display_layers[-1]
            sort_val = means.get(last_l, 0) or 0
            rows.append((kw, n, means, sort_val))

        rows.sort(key=lambda r: r[3], reverse=True)

        for kw, n, means, _ in rows:
            row = f"  {kw:>12s}  {n:>5d}"
            for l in display_layers:
                if means[l] is not None:
                    diff_pct = (means[l] - global_means[l]) / abs(global_means[l]) * 100 if global_means[l] != 0 else 0
                    marker = "**" if abs(diff_pct) > 20 else "*" if abs(diff_pct) > 10 else "  "
                    row += f"  {means[l]:>+7.1f}{marker[0]}"
                else:
                    row += f"  {'N/A':>8s}"
            print(row)

        # 代码区域单独统计
        has_code = any(cs > 0 for _, _, cs in all_results)
        if has_code:
            print(f"\n  --- 仅代码区域 ---")
            header = f"  {'keyword':>12s}  {'n':>5s}"
            for l in display_layers:
                header += f"  {'L'+str(l):>8s}"
            print(header)
            print(f"  {'-'*(18 + 10*len(display_layers))}")

            code_global = {}
            for l in display_layers:
                vals = []
                for tokens, activations, code_start in all_results:
                    if code_start > 0:
                        vals.extend(activations[l][d_name][code_start:])
                code_global[l] = np.mean(vals) if vals else 0

            row = f"  {'[CODE_AVG]':>12s}  {'':>5s}"
            for l in display_layers:
                row += f"  {code_global[l]:>+8.1f}"
            print(row)
            print(f"  {'-'*(18 + 10*len(display_layers))}")

            code_kw_data = {}
            for kw in keywords:
                code_kw_data[kw] = {l: [] for l in display_layers}

            for tokens, activations, code_start in all_results:
                if code_start == 0:
                    continue
                for i in range(code_start, len(tokens)):
                    stripped = tokens[i].strip()
                    if stripped in code_kw_data:
                        for l in display_layers:
                            code_kw_data[stripped][l].append(activations[l][d_name][i])

            rows = []
            for kw in keywords:
                counts = [len(code_kw_data[kw][l]) for l in display_layers]
                n = max(counts)
                if n == 0:
                    continue
                means = {}
                for l in display_layers:
                    if code_kw_data[kw][l]:
                        means[l] = np.mean(code_kw_data[kw][l])
                    else:
                        means[l] = None
                last_l = display_layers[-1]
                sort_val = means.get(last_l, 0) or 0
                rows.append((kw, n, means, sort_val))

            rows.sort(key=lambda r: r[3], reverse=True)

            for kw, n, means, _ in rows:
                row = f"  {kw:>12s}  {n:>5d}"
                for l in display_layers:
                    if means[l] is not None:
                        diff_pct = (means[l] - code_global[l]) / abs(code_global[l]) * 100 if code_global[l] != 0 else 0
                        marker = "**" if abs(diff_pct) > 20 else "*" if abs(diff_pct) > 10 else "  "
                        row += f"  {means[l]:>+7.1f}{marker[0]}"
                    else:
                        row += f"  {'N/A':>8s}"
                print(row)


def prompt_vs_code_analysis(all_results, dims, layers):
    """对比 prompt 区域 vs 代码区域的激活值"""
    print(f"\n\n{'#'*80}")
    print(f"  Prompt 区域 vs 代码区域 激活值对比")
    print(f"{'#'*80}")

    for d_name in dims:
        print(f"\n  === Dim {d_name} ===")
        print(f"  {'Layer':>5s}  {'prompt mean':>12s}  {'code mean':>10s}  {'差异':>10s}")
        print(f"  {'-'*45}")

        for l in layers:
            prompt_vals = []
            code_vals = []
            for tokens, activations, code_start in all_results:
                if code_start == 0:
                    continue
                vals = activations[l][d_name]
                prompt_vals.extend(vals[:code_start])
                code_vals.extend(vals[code_start:])

            if not code_vals:
                continue

            pm = np.mean(prompt_vals)
            cm = np.mean(code_vals)
            print(f"  {l:>5d}  {pm:>+12.2f}  {cm:>+10.2f}  {cm-pm:>+10.2f}")


def main():
    parser = argparse.ArgumentParser(description="逐 Token 维度激活分析")
    parser.add_argument("--model_path", required=True, help="模型路径")
    parser.add_argument("--data_path", default=None, help="HumanEval parquet 路径")
    parser.add_argument("--code_source", default=None,
                        help="评测结果 JSON 路径，提供正确代码用于拼接 (e.g. humanevalplus_Qwen3-8B_crl.json)")
    parser.add_argument("--dims", default="1838,2276", help="分析的维度")
    parser.add_argument("--layers", default="0-35", help="分析的层 (支持范围: 0-35)")
    parser.add_argument("--output", default=None, help="保存详细结果的 JSON 路径")
    args = parser.parse_args()

    dims = [int(d) for d in args.dims.split(",")]
    layers = []
    for part in args.layers.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            layers.extend(range(int(start), int(end) + 1))
        else:
            layers.append(int(part))
    layers = sorted(set(layers))

    data_path = args.data_path or os.environ.get("DATA_PATH")
    if not data_path:
        candidates = [
            "/data/dataset/humanevalplus/humanevalplus-python.parquet",
            "/data/dataset/humanevalplus/humanevalplus-python.parquet",
        ]
        for c in candidates:
            if os.path.exists(c):
                data_path = c
                break
    if not data_path:
        print("ERROR: 未找到数据文件，请通过 --data_path 或 DATA_PATH 环境变量指定")
        return

    print(f"模型:       {args.model_path}")
    print(f"数据:       {data_path}")
    print(f"代码来源:   {args.code_source or '无 (仅分析 prompt)'}")
    print(f"维度:       {dims}")
    print(f"层:         {layers}")

    problems = load_problems(data_path, SELECTED_TASKS)
    print(f"加载 {len(problems)} 个 problem: {[p['task_id'] for p in problems]}")

    code_map = {}
    if args.code_source:
        code_source_path = args.code_source
        if not os.path.exists(code_source_path):
            candidates = [
                f"/data/evaluation-baseline/{code_source_path}",
                f"/data/evaluation-baseline/{code_source_path}",
            ]
            for c in candidates:
                if os.path.exists(c):
                    code_source_path = c
                    break
        task_ids_set = set(SELECTED_TASKS)
        code_map = load_code_source(code_source_path, task_ids_set)
        print(f"从评测结果加载 {len(code_map)}/{len(SELECTED_TASKS)} 道题的正确代码")
        missing = task_ids_set - set(code_map.keys())
        if missing:
            print(f"  缺少正确代码: {missing}")

    print(f"\n加载模型...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="cpu",
    )
    params = list(model.parameters())
    for p in tqdm(params, desc="CPU → GPU"):
        p.data = p.data.to("cuda")
    model.eval()

    all_results = []  # [(tokens, activations, code_start_idx)]

    for prob in tqdm(problems, desc="逐题分析"):
        tid = prob["task_id"]
        code = code_map.get(tid)

        if code:
            full_text = build_full_input(prob["chat_prompt"], code)
            code_start = find_code_boundary(tokenizer, prob["chat_prompt"], full_text)
            print(f"\n  {tid}: prompt + code ({code_start} + {len(tokenizer(full_text, add_special_tokens=False)['input_ids']) - code_start} tokens)")
        else:
            full_text = prob["chat_prompt"]
            code_start = 0
            print(f"\n  {tid}: prompt only")

        tokens, activations = collect_activations(model, tokenizer, full_text, layers, dims)
        all_results.append((tokens, activations, code_start))
        analyze_per_problem(tokens, activations, dims, layers, tid, code_start)

    aggregate_statistics(all_results, dims, layers)

    if any(cs > 0 for _, _, cs in all_results):
        aggregate_code_only(all_results, dims, layers)
        prompt_vs_code_analysis(all_results, dims, layers)

    ttest_analysis(all_results, dims, layers)
    per_keyword_analysis(all_results, dims, layers)

    if args.output:
        save_data = []
        for (tokens, activations, code_start), prob in zip(all_results, problems):
            entry = {
                "task_id": prob["task_id"],
                "tokens": tokens,
                "token_categories": [classify_token(t) for t in tokens],
                "code_start_idx": code_start,
                "activations": {},
            }
            for l in layers:
                entry["activations"][str(l)] = {}
                for d in dims:
                    entry["activations"][str(l)][str(d)] = activations[l][d]
            save_data.append(entry)

        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(save_data, f, ensure_ascii=False)
        print(f"\n详细结果已保存 → {args.output}")


if __name__ == "__main__":
    main()
