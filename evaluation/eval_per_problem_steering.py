import os
import sys
import re
import json
import math
import ast
import base64
import textwrap
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH        = os.environ["MODEL_PATH"]
FT_MODEL_PATH     = os.environ.get("FT_MODEL_PATH", "")
DATA_PATH         = os.environ["DATA_PATH"]
OUTPUT_DIR        = os.environ["OUTPUT_DIR"]
VERL_ROOT         = os.environ.get("VERL_ROOT", "/workspace/verl/verl")
STEERING_CONFIGS  = os.environ["STEERING_CONFIGS"]
FT_DEVICE         = os.environ.get("FT_DEVICE", "cpu")
N_SAMPLES         = int(os.environ.get("N_SAMPLES", "1"))
TEMPERATURE       = float(os.environ.get("TEMPERATURE", "0.85"))
TOP_P             = float(os.environ.get("TOP_P", "1.0"))
MAX_TOKENS        = int(os.environ.get("MAX_TOKENS", "20480"))
MODEL_NAME        = os.environ.get("MODEL_NAME", os.path.basename(MODEL_PATH))
TASK_NAME         = os.environ.get("TASK_NAME", "humanevalplus")
RANK              = int(os.environ.get("RANK", "0"))
WORLD_SIZE        = int(os.environ.get("WORLD_SIZE", "1"))

if VERL_ROOT not in sys.path:
    sys.path.insert(0, VERL_ROOT)

from sandbox_fusion import set_endpoint, run_code, RunCodeRequest, RunStatus
from radon.complexity import cc_visit
from radon.raw import analyze as raw_analyze
from cognitive_complexity.api import get_cognitive_complexity
from verl.utils.reward_score.code_complexity import _sandbox_selector

# ── code extraction & complexity ──

def extract_code(raw_output, entry_point=None):
    text = "<think>\n" + raw_output
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    blocks = re.findall(r"```(\w+)?\n(.*?)\n```", text, re.DOTALL)
    if blocks:
        candidates = [(lang, code.strip()) for lang, code in blocks
                      if re.search(r"^\s*def\s+", code, re.MULTILINE)]
        if entry_point and candidates:
            for _, code in candidates:
                if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, re.MULTILINE):
                    return _clean_code(code)
        if candidates:
            return _clean_code(candidates[-1][1])
        if entry_point:
            fallback = _fallback_extract(text, entry_point)
            if fallback:
                return _clean_code(fallback)
        return _clean_code(blocks[-1][1].strip())
    if entry_point:
        fallback = _fallback_extract(text, entry_point)
        if fallback:
            return _clean_code(fallback)
    return _clean_code(text.strip())


def _fallback_extract(text, entry_point):
    matches = list(re.finditer(r"```(\w+)?\n", text))
    for m in reversed(matches):
        start = m.end()
        rest = text[start:]
        close = re.search(r"\n```(?:\s*\n|\s*$)", rest)
        close_pos = close.start() if close else len(rest)
        code = rest[:close_pos].strip()
        if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, re.MULTILINE):
            return code
    return None


def _clean_code(code):
    code = re.sub(r"```\w*\s*$", "", code).strip()
    code = re.sub(r"\n\s*```.*", "", code).strip()
    lines = code.split("\n")
    clean_lines = []
    for line in lines:
        if re.match(r"^\d+\.\s+\*\*", line):
            break
        clean_lines.append(line)
    return "\n".join(clean_lines).strip()


def compute_complexity(code):
    try:
        cc_results = cc_visit(code)
        if cc_results:
            avg_cc = round(sum(b.complexity for b in cc_results) / len(cc_results), 2)
            max_cc = max(b.complexity for b in cc_results)
        else:
            avg_cc, max_cc = 1.0, 1.0
        sloc = raw_analyze(code).sloc
        tree = ast.parse(code)
        funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if funcs:
            cog = sum(get_cognitive_complexity(f) for f in funcs)
        else:
            indented = textwrap.indent(code, "    ")
            wrapped = ast.parse(f"def _main():\n{indented}")
            cog = get_cognitive_complexity(wrapped.body[0])
        return {"avg_cyclomatic": avg_cc, "max_cyclomatic": max_cc, "sloc": sloc, "cognitive_complexity": cog}
    except Exception:
        return {"avg_cyclomatic": None, "max_cyclomatic": None, "sloc": None, "cognitive_complexity": None}


def run_pytest(solution_code, ground_truth):
    node = _sandbox_selector.select()
    set_endpoint(f"http://{node.ip}:{node.port}")
    b64_solution = base64.b64encode(solution_code.encode("utf-8")).decode("utf-8")
    b64_tests = base64.b64encode(ground_truth.encode("utf-8")).decode("utf-8")
    result = run_code(RunCodeRequest(
        code="pytest test_code.py --tb=no -q", language="bash",
        files={"solution.py": b64_solution, "test_code.py": b64_tests},
    ), max_attempts=3)
    answer_score = 1.0 if result.status == RunStatus.Success else 0.0
    n_passed, n_failed, n_error = 0, 0, 0
    stdout = ""
    if result.run_result and result.run_result.stdout:
        stdout = result.run_result.stdout
        m = re.search(r"(\d+)\s+passed", stdout)
        n_passed = int(m.group(1)) if m else 0
        m = re.search(r"(\d+)\s+failed", stdout)
        n_failed = int(m.group(1)) if m else 0
        m = re.search(r"(\d+)\s+error", stdout)
        n_error = int(m.group(1)) if m else 0
    n_total = n_passed + n_failed
    pass_ratio = n_passed / n_total if n_total > 0 else answer_score
    return answer_score, pass_ratio, f"{n_passed}/{n_total}", n_error


# ── mask & config parsing (same as eval_with_steering.py) ──

def build_mask(steering_vec_full, dims_str, hidden_dim):
    abs_vec = np.abs(steering_vec_full)
    sorted_idx = np.argsort(abs_vec)[::-1]
    if dims_str.lower() == "all":
        mask = np.ones(hidden_dim, dtype=np.float32)
        desc = "all"
    elif dims_str.lower().startswith("top"):
        k = int(dims_str[3:])
        mask = np.zeros(hidden_dim, dtype=np.float32)
        mask[sorted_idx[:k]] = 1.0
        desc = f"top{k}"
    else:
        mask = np.zeros(hidden_dim, dtype=np.float32)
        for d in dims_str.split(","):
            mask[int(d.strip())] = 1.0
        desc = dims_str
    return mask, desc


def parse_layer_spec(layer_str):
    """解析层号规格，支持:
    - 单个整数: "35" → [35]
    - 逗号分隔: "0,4,6" → [0, 4, 6]
    - 范围: "2-4" → [2, 3, 4]
    - 混合: "0,2-4,6" → [0, 2, 3, 4, 6]
    - "auto" → "auto"
    """
    if layer_str.lower() == "auto":
        return "auto"
    layers = []
    for part in layer_str.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            layers.extend(range(int(start), int(end) + 1))
        else:
            layers.append(int(part))
    return sorted(set(layers))


def parse_configs(configs_str):
    """解析 STEERING_CONFIGS。支持两种模式:
    1. 差值模式: "35:top1:1.0:+" (layer:dims:alpha:sign) — 逐题差值
       加 :mean 后缀: "35:top1:1.0:+:mean" — 全部题均值差值
    2. 固定值模式: "set:34-1838-100,34-2276-100"
    多配置用 | 分隔。
    """
    configs = []
    for item in configs_str.split("|"):
        item = item.strip()
        if not item:
            continue
        if item.lower().startswith("set:"):
            assignments_str = item[4:]
            assignments = []
            for part in assignments_str.split(","):
                part = part.strip()
                fields = part.split("-")
                if len(fields) != 3:
                    print(f"跳过无效 set 配置: {part} (需要 layer-dim-value)")
                    continue
                layer = int(fields[0])
                dim = int(fields[1])
                value = float(fields[2])
                assignments.append((layer, dim, value))
            if assignments:
                configs.append({"mode": "set", "assignments": assignments})
        else:
            parts = item.split(":")
            if len(parts) < 3:
                print(f"跳过无效配置: {item}")
                continue
            layer_str = parts[0]
            dims = parts[1]
            alpha = float(parts[2])
            sign = parts[3] if len(parts) > 3 else "+"
            use_mean = len(parts) > 4 and parts[4].lower() == "mean"
            layer_spec = parse_layer_spec(layer_str)
            configs.append({"mode": "diff", "layer": layer_spec, "dims": dims,
                            "alpha": alpha, "sign": sign, "use_mean": use_mean})
    return configs


def make_hook(sv):
    def hook_fn(module, input, output):
        if isinstance(output, tuple):
            hs = output[0]
            hs = hs + sv.to(hs.device)
            return (hs,) + output[1:]
        else:
            return output + sv.to(output.device)
    return hook_fn


def make_set_hook(dim_values):
    """Hook that sets specific dims to fixed values.
    dim_values: list of (dim_idx, value)"""
    def hook_fn(module, input, output):
        if isinstance(output, tuple):
            hs = output[0].clone()
            for dim_idx, val in dim_values:
                hs[:, :, dim_idx] = val
            return (hs,) + output[1:]
        else:
            hs = output.clone()
            for dim_idx, val in dim_values:
                hs[:, :, dim_idx] = val
            return hs
    return hook_fn


def parse_set_configs(configs_str):
    """解析 set 模式配置。
    格式: "set:34-1838-100,34-2276-100"
    支持多组 pipe 分隔: "set:34-1838-100,34-2276-100|set:34-1838-200"
    返回 list of {"mode": "set", "assignments": [(layer, dim, value), ...]}
    """
    configs = []
    for item in configs_str.split("|"):
        item = item.strip()
        if not item:
            continue
        if item.lower().startswith("set:"):
            assignments_str = item[4:]
            assignments = []
            for part in assignments_str.split(","):
                part = part.strip()
                fields = part.split("-")
                if len(fields) != 3:
                    print(f"跳过无效 set 配置: {part} (需要 layer-dim-value)")
                    continue
                layer = int(fields[0])
                dim = int(fields[1])
                value = float(fields[2])
                assignments.append((layer, dim, value))
            if assignments:
                configs.append({"mode": "set", "assignments": assignments})
    return configs


# ── parse configs ──

configs = parse_configs(STEERING_CONFIGS)
print(f"共 {len(configs)} 个 steering 配置:")
for i, c in enumerate(configs):
    if c["mode"] == "set":
        print(f"  [{i}] mode=set assignments={c['assignments']}")
    else:
        mean_s = " USE_MEAN" if c.get('use_mean') else ""
        print(f"  [{i}] mode=diff layer={c['layer']} dims={c['dims']} alpha={c['alpha']} sign={c['sign']}{mean_s}")

# collect unique layers needed for diff-mode configs (num_layers resolved after model load)
diff_configs = [c for c in configs if c["mode"] == "diff"]
has_auto = any(c["layer"] == "auto" for c in diff_configs)
fixed_layers = set()
for c in diff_configs:
    if c["layer"] != "auto":
        fixed_layers.update(c["layer"])
fixed_layers = sorted(fixed_layers)


# ── load data ──

df = pd.read_parquet(DATA_PATH)
print(f"共 {len(df)} 题")

def _load(v):
    return json.loads(v) if isinstance(v, str) else v

problems = []
for _, row in df.iterrows():
    extra = _load(row["extra_info"])
    reward = _load(row["reward_model"])
    prompt_list = _load(row["prompt"])
    content = prompt_list[0]["content"]
    problems.append({
        "task_id":      extra["task_id"],
        "entry_point":  extra["entry_point"],
        "ground_truth": reward["ground_truth"],
        "chat_prompt":  content,
    })

all_problems = problems  # keep full list for mean mode pre-computation

if WORLD_SIZE > 1:
    total = len(problems)
    problems = problems[RANK::WORLD_SIZE]
    print(f"[Rank {RANK}/{WORLD_SIZE}] 分片: {len(problems)}/{total} 题")


# ── load base model (cuda) ──

print(f"\n加载 base 模型 {MODEL_PATH} ...")
base_tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="cpu",
)
print("搬运 base 模型到 GPU ...")
params = list(base_model.parameters())
for p in tqdm(params, desc="base CPU → GPU"):
    p.data = p.data.to("cuda")
print(f"base 模型已加载到 GPU (显存 {torch.cuda.memory_allocated()/1024**3:.1f} GB)")
base_model.eval()
if base_tokenizer.pad_token is None:
    base_tokenizer.pad_token = base_tokenizer.eos_token

num_layers = len(base_model.model.layers)
if has_auto:
    all_layers_needed = list(range(num_layers))
    print(f"存在 auto 配置，需要提取所有 {num_layers} 层")
else:
    all_layers_needed = fixed_layers
    print(f"需要提取的层: {all_layers_needed}")


# ── load ft model (only if diff-mode configs exist) ──

need_ft_model = len(diff_configs) > 0
ft_model = None
ft_tokenizer = None

if need_ft_model:
    if not FT_MODEL_PATH:
        print("ERROR: diff 模式配置存在但 FT_MODEL_PATH 未设置")
        sys.exit(1)
    print(f"\n加载 ft 模型 {FT_MODEL_PATH} (device={FT_DEVICE}) ...")
    ft_tokenizer = AutoTokenizer.from_pretrained(FT_MODEL_PATH, trust_remote_code=True)
    ft_model = AutoModelForCausalLM.from_pretrained(
        FT_MODEL_PATH, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="cpu",
    )
    if FT_DEVICE != "cpu":
        print(f"搬运 ft 模型到 {FT_DEVICE} ...")
        ft_params = list(ft_model.parameters())
        for p in tqdm(ft_params, desc=f"ft CPU → {FT_DEVICE}"):
            p.data = p.data.to(FT_DEVICE)
        print(f"ft 模型已加载到 {FT_DEVICE}")
    else:
        print("ft 模型保留在 CPU")
    ft_model.eval()
else:
    print("\n无 diff 模式配置，跳过加载 ft 模型")

print(f"显存占用: {torch.cuda.memory_allocated()/1024**3:.1f} GB")


# ── helper: get hidden state for one prompt ──

def get_hidden_states(model, tokenizer, prompt, layers, device):
    """Forward pass 取指定层(们)的 last-token hidden state。
    返回 dict: {layer_idx: numpy float32 [hidden_dim]}"""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    # hidden_states[0] = embedding, hidden_states[l+1] = layer l output
    result = {}
    for l in layers:
        result[l] = outputs.hidden_states[l + 1][0, -1, :].float().cpu().numpy()
    return result


# ── run each config ──

for cfg_idx, cfg in enumerate(configs):
    cfg_mode = cfg.get("mode", "diff")

    if cfg_mode == "set":
        # ═══════════════════════════════════════════════════════
        # Fixed-value mode: set specific dims to constant values
        # ═══════════════════════════════════════════════════════
        assignments = cfg["assignments"]  # [(layer, dim, value), ...]
        tag = "set_" + "_".join(f"L{l}D{d}V{v}" for l, d, v in assignments)
        rank_suffix = f"_rank{RANK}" if WORLD_SIZE > 1 else ""
        output_json = os.path.join(OUTPUT_DIR, f"{TASK_NAME}_{MODEL_NAME}_pps_{tag}_crl{rank_suffix}.json")

        if os.path.exists(output_json) and os.environ.get("OVERWRITE", "false") != "true":
            print(f"\n[{cfg_idx+1}/{len(configs)}] 跳过 {tag}: 输出已存在")
            continue

        print(f"\n{'='*60}")
        print(f"[{cfg_idx+1}/{len(configs)}] Fixed-Value Steering: {tag}")
        for l, d, v in assignments:
            print(f"  layer={l} dim={d} → {v}")
        print(f"{'='*60}")

        os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
        results = []
        if os.path.exists(output_json):
            with open(output_json) as f:
                results = json.load(f)
        done_tasks = {r["task_id"] for r in results}

        # group assignments by layer
        layer_assignments = defaultdict(list)
        for (l, d, v) in assignments:
            layer_assignments[l].append((d, v))

        # register hooks (persistent for all problems since values are fixed)
        hook_handles = []
        for l, dim_vals in layer_assignments.items():
            h = base_model.model.layers[l].register_forward_hook(make_set_hook(dim_vals))
            hook_handles.append(h)

        base_device = "cuda"
        for i, problem in enumerate(tqdm(problems, desc=f"生成 [{tag}]")):
            if problem["task_id"] in done_tasks:
                continue

            inputs = base_tokenizer(problem["chat_prompt"], return_tensors="pt").to(base_device)
            with torch.no_grad():
                gen_ids = base_model.generate(
                    **inputs,
                    max_new_tokens=MAX_TOKENS,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    do_sample=True,
                    num_return_sequences=N_SAMPLES,
                    pad_token_id=base_tokenizer.pad_token_id,
                )

            input_len = inputs["input_ids"].shape[1]
            for j in range(gen_ids.shape[0]):
                raw_text = base_tokenizer.decode(gen_ids[j, input_len:], skip_special_tokens=True)
                code = extract_code(raw_text, entry_point=problem["entry_point"])
                cx = compute_complexity(code)
                answer_score, pass_ratio, detail, n_error = run_pytest(code, problem["ground_truth"])
                results.append({
                    "task_id":              problem["task_id"],
                    "entry_point":          problem["entry_point"],
                    "sample_id":            j,
                    "prompt":               problem["chat_prompt"],
                    "extracted_code":       code,
                    "raw_output":           raw_text,
                    "answer_score":         answer_score,
                    "pass_ratio":           pass_ratio,
                    "avg_cyclomatic":       cx["avg_cyclomatic"],
                    "max_cyclomatic":       cx["max_cyclomatic"],
                    "sloc":                 cx["sloc"],
                    "cognitive_complexity": cx["cognitive_complexity"],
                    "detail":               detail,
                    "steering": {
                        "mode":        "set",
                        "assignments": [{"layer": l, "dim": d, "value": v} for l, d, v in assignments],
                    },
                })
                status = "PASS" if answer_score == 1.0 else f"FAIL({pass_ratio:.2f})"
                cc_s = f"{cx['avg_cyclomatic']:.1f}" if cx['avg_cyclomatic'] is not None else "N/A"
                cog_s = str(cx['cognitive_complexity']) if cx['cognitive_complexity'] is not None else "N/A"
                err_s = f" err={n_error}" if n_error else ""
                tqdm.write(f"  [{i+1:>4}/{len(problems)}] {problem['entry_point']:<28} {status:<12} "
                           f"tests={detail:<8} cc={cc_s:<6} cog={cog_s}{err_s}")

            with open(output_json, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

            if (i + 1) % 20 == 0:
                tqdm.write(f"  --- [{i+1}/{len(problems)}] running avg: "
                           f"answer={np.mean([r['answer_score'] for r in results]):.3f}  "
                           f"cc={np.nanmean([r['avg_cyclomatic'] for r in results if r['avg_cyclomatic']]):.2f}  "
                           f"cog={np.nanmean([r['cognitive_complexity'] for r in results if r['cognitive_complexity']]):.1f} ---")

        for h in hook_handles:
            h.remove()

        print(f"结果已保存 → {output_json} ({len(results)} 条)")
        scores = [r["answer_score"] for r in results]
        correct = [r for r in results if r["answer_score"] == 1.0]
        cc_correct = [r["avg_cyclomatic"] for r in correct if r["avg_cyclomatic"] is not None]
        cog_correct = [r["cognitive_complexity"] for r in correct if r["cognitive_complexity"] is not None]
        pass_at_1 = np.mean(scores) if N_SAMPLES == 1 else 0
        print(f"  pass@1={pass_at_1:.4f}  "
              f"cc={np.mean(cc_correct):.2f}  cog={np.mean(cog_correct):.2f}" if cc_correct else
              f"  pass@1={pass_at_1:.4f}")
        continue

    # ═══════════════════════════════════════════════════════
    # Diff mode: per-problem steering with ft-base difference
    # ═══════════════════════════════════════════════════════
    layer_cfg = cfg["layer"]  # list of ints or "auto"
    dims = cfg["dims"]
    alpha = cfg["alpha"]
    sign = cfg["sign"]
    use_mean = cfg.get("use_mean", False)
    sign_mul = 1.0 if sign == "+" else -1.0

    # is this a cross-layer search? (auto or multi-layer list)
    is_cross_layer = (layer_cfg == "auto") or (isinstance(layer_cfg, list) and len(layer_cfg) > 1)

    # build tag for filename
    if layer_cfg == "auto":
        layer_tag = "auto"
    elif len(layer_cfg) == 1:
        layer_tag = str(layer_cfg[0])
    else:
        layer_tag = ",".join(str(l) for l in layer_cfg)
    mean_tag = "_mean" if use_mean else ""
    tag = f"layer-{layer_tag}_dims-{dims}_alpha-{alpha}_sign-{sign}{mean_tag}"
    rank_suffix = f"_rank{RANK}" if WORLD_SIZE > 1 else ""
    output_json = os.path.join(OUTPUT_DIR, f"{TASK_NAME}_{MODEL_NAME}_pps_{tag}_crl{rank_suffix}.json")

    if os.path.exists(output_json) and os.environ.get("OVERWRITE", "false") != "true":
        print(f"\n[{cfg_idx+1}/{len(configs)}] 跳过 {tag}: 输出已存在")
        continue

    print(f"\n{'='*60}")
    print(f"[{cfg_idx+1}/{len(configs)}] Per-Problem Steering: {tag}")
    print(f"{'='*60}")

    # load existing results for resume
    os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
    results = []
    if os.path.exists(output_json):
        with open(output_json) as f:
            results = json.load(f)
    done_tasks = {r["task_id"] for r in results}

    base_device = "cuda"
    ft_device_actual = FT_DEVICE if FT_DEVICE != "cpu" else "cpu"

    # determine which layers to extract for this config
    if layer_cfg == "auto":
        layers_to_extract = all_layers_needed
    else:
        layers_to_extract = layer_cfg  # already a list

    # ── mean mode: pre-compute mean diff across all problems ──
    mean_diff_dict = None
    mean_hook_plans = None
    mean_selected_dims_info = None
    mean_vec_norm = None
    mean_masked_norm = None
    mean_actual_layer = None
    mean_dims_desc = None

    if use_mean:
        print(f"  计算所有题目的均值差值 (共 {len(all_problems)} 题) ...")
        accum = {l: np.zeros(base_model.config.hidden_size, dtype=np.float64) for l in layers_to_extract}
        n_accum = 0
        for problem in tqdm(all_problems, desc="计算均值差值"):
            bhs = get_hidden_states(base_model, base_tokenizer, problem["chat_prompt"],
                                    layers_to_extract, base_device)
            fhs = get_hidden_states(ft_model, ft_tokenizer, problem["chat_prompt"],
                                    layers_to_extract, ft_device_actual)
            for l in layers_to_extract:
                accum[l] += (fhs[l] - bhs[l]).astype(np.float64)
            n_accum += 1
        mean_diff_dict = {l: (accum[l] / n_accum).astype(np.float32) for l in layers_to_extract}
        print(f"  均值差值计算完成 (基于 {n_accum} 题)")

        # build fixed hooks from mean diff (same logic as per-problem, but done once)
        mean_selected_dims_info = []
        if is_cross_layer and dims.lower().startswith("top"):
            k = int(dims[3:])
            all_diffs = []
            for l in layers_to_extract:
                for d_idx in range(len(mean_diff_dict[l])):
                    all_diffs.append((l, d_idx, mean_diff_dict[l][d_idx]))
            all_diffs.sort(key=lambda x: abs(x[2]), reverse=True)
            top_k = all_diffs[:k]
            layer_dims = defaultdict(list)
            for (l, d_idx, val) in top_k:
                layer_dims[l].append((d_idx, val))
            hidden_dim = base_model.config.hidden_size
            mean_hook_plans = []
            for l, dim_vals in layer_dims.items():
                diff_vec = mean_diff_dict[l]
                mask = np.zeros(hidden_dim, dtype=np.float32)
                for (d_idx, _) in dim_vals:
                    mask[d_idx] = 1.0
                sv = torch.tensor(diff_vec * mask * alpha * sign_mul, dtype=torch.bfloat16)
                mean_hook_plans.append((l, sv))
            for (l, d_idx, val) in top_k:
                mean_selected_dims_info.append({
                    "layer": int(l), "dim": int(d_idx),
                    "raw_diff": float(val), "injected": float(val * alpha * sign_mul),
                })
            layers_used = sorted(layer_dims.keys())
            mean_dims_desc = f"{layer_tag}_top{k}_L{'+'.join(str(l) for l in layers_used)}"
            mean_vec_norm = float(np.linalg.norm(np.concatenate([mean_diff_dict[l] for l in layers_to_extract])))
            per_vec = np.concatenate([mean_diff_dict[l] for l in layers_used])
            total_mask = np.zeros(hidden_dim * len(layers_used), dtype=np.float32)
            offset = 0
            for l in layers_used:
                for (d_idx, _) in layer_dims[l]:
                    total_mask[offset + d_idx] = 1.0
                offset += hidden_dim
            mean_masked_norm = float(np.linalg.norm(per_vec * total_mask[:len(per_vec)]))
            mean_actual_layer = layers_used[0] if len(layers_used) == 1 else layers_used
        elif is_cross_layer:
            hidden_dim = base_model.config.hidden_size
            mean_hook_plans = []
            for l in layers_to_extract:
                diff_vec = mean_diff_dict[l]
                mask, _ = build_mask(diff_vec, dims, hidden_dim)
                sv = torch.tensor(diff_vec * mask * alpha * sign_mul, dtype=torch.bfloat16)
                mean_hook_plans.append((l, sv))
                nonzero_idx = np.where(mask > 0)[0]
                for d_idx in nonzero_idx:
                    mean_selected_dims_info.append({
                        "layer": int(l), "dim": int(d_idx),
                        "raw_diff": float(diff_vec[d_idx]),
                        "injected": float(diff_vec[d_idx] * alpha * sign_mul),
                    })
            mean_dims_desc = dims
            mean_vec_norm = float(np.linalg.norm(np.concatenate([mean_diff_dict[l] for l in layers_to_extract])))
            mean_masked_norm = float(sum(
                np.linalg.norm(mean_diff_dict[l] * build_mask(mean_diff_dict[l], dims, hidden_dim)[0])**2
                for l in layers_to_extract
            )**0.5)
            mean_actual_layer = layers_to_extract
        else:
            actual_layer = layer_cfg[0]
            diff_vec = mean_diff_dict[actual_layer]
            hidden_dim = len(diff_vec)
            mask, mean_dims_desc = build_mask(diff_vec, dims, hidden_dim)
            sv = torch.tensor(diff_vec * mask * alpha * sign_mul, dtype=torch.bfloat16)
            mean_hook_plans = [(actual_layer, sv)]
            mean_vec_norm = float(np.linalg.norm(diff_vec))
            mean_masked_norm = float(np.linalg.norm(diff_vec * mask))
            mean_actual_layer = actual_layer
            nonzero_idx = np.where(mask > 0)[0]
            for d_idx in nonzero_idx:
                mean_selected_dims_info.append({
                    "layer": int(actual_layer), "dim": int(d_idx),
                    "raw_diff": float(diff_vec[d_idx]),
                    "injected": float(diff_vec[d_idx] * alpha * sign_mul),
                })

        # register hooks once for all problems
        mean_hook_handles = []
        for (l_idx, sv) in mean_hook_plans:
            h = base_model.model.layers[l_idx].register_forward_hook(make_hook(sv))
            mean_hook_handles.append(h)
        print(f"  均值 hook 已注册: {len(mean_hook_handles)} 层")

    for i, problem in enumerate(tqdm(problems, desc=f"生成 [{tag}]")):
        if problem["task_id"] in done_tasks:
            continue

        if use_mean:
            # mean mode: hooks already registered, skip per-problem diff
            hook_plans = mean_hook_plans
            selected_dims_info = mean_selected_dims_info
            vec_norm = mean_vec_norm
            masked_norm = mean_masked_norm
            actual_layer = mean_actual_layer
            dims_desc = mean_dims_desc
        else:
            # Step 1: get per-problem hidden states (possibly multi-layer)
            base_hs_dict = get_hidden_states(base_model, base_tokenizer, problem["chat_prompt"],
                                             layers_to_extract, base_device)
            ft_hs_dict = get_hidden_states(ft_model, ft_tokenizer, problem["chat_prompt"],
                                           layers_to_extract, ft_device_actual)

        # Step 2: compute per-problem steering vector(s)
        if not use_mean:
            selected_dims_info = []  # [(layer, dim, raw_diff, injected_value)]

        if use_mean:
            pass  # hooks already set, skip to generate
        elif is_cross_layer and dims.lower().startswith("top"):
            # cross-layer search: find global top-K across specified layers
            k = int(dims[3:])
            all_diffs = []
            for l in layers_to_extract:
                diff = ft_hs_dict[l] - base_hs_dict[l]
                for d_idx in range(len(diff)):
                    all_diffs.append((l, d_idx, diff[d_idx]))
            all_diffs.sort(key=lambda x: abs(x[2]), reverse=True)
            top_k = all_diffs[:k]
            # group by layer → build per-layer steering vectors
            layer_dims = defaultdict(list)
            for (l, d_idx, val) in top_k:
                layer_dims[l].append((d_idx, val))
            # build one hook per layer that has selected dims
            hidden_dim = len(ft_hs_dict[layers_to_extract[0]])
            hook_plans = []  # [(layer_idx, steering_vec_tensor)]
            for l, dim_vals in layer_dims.items():
                diff_vec = ft_hs_dict[l] - base_hs_dict[l]
                mask = np.zeros(hidden_dim, dtype=np.float32)
                for (d_idx, _) in dim_vals:
                    mask[d_idx] = 1.0
                sv = torch.tensor(diff_vec * mask * alpha * sign_mul, dtype=torch.bfloat16)
                hook_plans.append((l, sv))
            # record selected dims
            for (l, d_idx, val) in top_k:
                selected_dims_info.append({
                    "layer": int(l), "dim": int(d_idx),
                    "raw_diff": float(val),
                    "injected": float(val * alpha * sign_mul),
                })
            # for logging
            layers_used = sorted(layer_dims.keys())
            dims_desc = f"{layer_tag}_top{k}_L{'+'.join(str(l) for l in layers_used)}"
            # combined norm for reporting
            per_problem_vec = np.concatenate([ft_hs_dict[l] - base_hs_dict[l] for l in layers_used])
            total_mask = np.zeros(hidden_dim * len(layers_used), dtype=np.float32)
            offset = 0
            for l in layers_used:
                for (d_idx, _) in layer_dims[l]:
                    total_mask[offset + d_idx] = 1.0
                offset += hidden_dim
            vec_norm = float(np.linalg.norm(np.concatenate([ft_hs_dict[l] - base_hs_dict[l] for l in layers_to_extract])))
            masked_norm = float(np.linalg.norm(per_problem_vec * total_mask[:len(per_problem_vec)]))
            actual_layer = layers_used[0] if len(layers_used) == 1 else layers_used
        elif is_cross_layer:
            # multi-layer with fixed dims: apply same dims mask to every layer
            hidden_dim = len(ft_hs_dict[layers_to_extract[0]])
            hook_plans = []
            for l in layers_to_extract:
                diff_vec = ft_hs_dict[l] - base_hs_dict[l]
                mask, _ = build_mask(diff_vec, dims, hidden_dim)
                sv = torch.tensor(diff_vec * mask * alpha * sign_mul, dtype=torch.bfloat16)
                hook_plans.append((l, sv))
                nonzero_idx = np.where(mask > 0)[0]
                for d_idx in nonzero_idx:
                    selected_dims_info.append({
                        "layer": int(l), "dim": int(d_idx),
                        "raw_diff": float(diff_vec[d_idx]),
                        "injected": float(diff_vec[d_idx] * alpha * sign_mul),
                    })
            dims_desc = dims
            vec_norm = float(np.linalg.norm(np.concatenate([ft_hs_dict[l] - base_hs_dict[l] for l in layers_to_extract])))
            masked_norm = float(sum(
                np.linalg.norm((ft_hs_dict[l] - base_hs_dict[l]) * build_mask(ft_hs_dict[l] - base_hs_dict[l], dims, hidden_dim)[0])**2
                for l in layers_to_extract
            )**0.5)
            actual_layer = layers_to_extract
        else:
            # single layer: standard per-problem steering
            actual_layer = layer_cfg[0]
            per_problem_vec = ft_hs_dict[actual_layer] - base_hs_dict[actual_layer]
            hidden_dim = len(per_problem_vec)
            mask, dims_desc = build_mask(per_problem_vec, dims, hidden_dim)
            sv = torch.tensor(per_problem_vec * mask * alpha * sign_mul, dtype=torch.bfloat16)
            hook_plans = [(actual_layer, sv)]
            vec_norm = float(np.linalg.norm(per_problem_vec))
            masked_norm = float(np.linalg.norm(per_problem_vec * mask))
            # record selected dims
            nonzero_idx = np.where(mask > 0)[0]
            for d_idx in nonzero_idx:
                selected_dims_info.append({
                    "layer": int(actual_layer), "dim": int(d_idx),
                    "raw_diff": float(per_problem_vec[d_idx]),
                    "injected": float(per_problem_vec[d_idx] * alpha * sign_mul),
                })

        # Step 3: register hooks, generate, remove hooks
        if not use_mean:
            hook_handles = []
            for (l_idx, sv) in hook_plans:
                h = base_model.model.layers[l_idx].register_forward_hook(make_hook(sv))
                hook_handles.append(h)

        inputs = base_tokenizer(problem["chat_prompt"], return_tensors="pt").to(base_device)
        with torch.no_grad():
            gen_ids = base_model.generate(
                **inputs,
                max_new_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                do_sample=True,
                num_return_sequences=N_SAMPLES,
                pad_token_id=base_tokenizer.pad_token_id,
            )

        if not use_mean:
            for h in hook_handles:
                h.remove()

        # Step 4: evaluate
        input_len = inputs["input_ids"].shape[1]
        for j in range(gen_ids.shape[0]):
            raw_text = base_tokenizer.decode(gen_ids[j, input_len:], skip_special_tokens=True)
            code = extract_code(raw_text, entry_point=problem["entry_point"])
            cx = compute_complexity(code)
            answer_score, pass_ratio, detail, n_error = run_pytest(code, problem["ground_truth"])
            results.append({
                "task_id":              problem["task_id"],
                "entry_point":          problem["entry_point"],
                "sample_id":            j,
                "prompt":               problem["chat_prompt"],
                "extracted_code":       code,
                "raw_output":           raw_text,
                "answer_score":         answer_score,
                "pass_ratio":           pass_ratio,
                "avg_cyclomatic":       cx["avg_cyclomatic"],
                "max_cyclomatic":       cx["max_cyclomatic"],
                "sloc":                 cx["sloc"],
                "cognitive_complexity": cx["cognitive_complexity"],
                "detail":               detail,
                "steering": {
                    "mode":           "mean_diff" if use_mean else "per_problem",
                    "layer":          actual_layer,
                    "dims":           dims_desc,
                    "alpha":          alpha,
                    "sign":           sign,
                    "vec_l2":         vec_norm,
                    "masked_l2":      masked_norm,
                    "selected_dims":  selected_dims_info,
                },
            })
            status = "PASS" if answer_score == 1.0 else f"FAIL({pass_ratio:.2f})"
            cc_s   = f"{cx['avg_cyclomatic']:.1f}" if cx['avg_cyclomatic'] is not None else "N/A"
            cog_s  = str(cx['cognitive_complexity']) if cx['cognitive_complexity'] is not None else "N/A"
            err_s  = f" err={n_error}" if n_error else ""
            layer_info = f"L{actual_layer}" if is_cross_layer else ""
            tqdm.write(f"  [{i+1:>4}/{len(problems)}] {problem['entry_point']:<28} {status:<12} "
                       f"tests={detail:<8} cc={cc_s:<6} cog={cog_s:<4} "
                       f"vec_l2={vec_norm:.3f} masked_l2={masked_norm:.3f} {layer_info}{err_s}")

        # incremental save
        with open(output_json, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        if (i + 1) % 20 == 0:
            tqdm.write(f"  --- [{i+1}/{len(problems)}] running avg: "
                       f"answer={np.mean([r['answer_score'] for r in results]):.3f}  "
                       f"cc={np.nanmean([r['avg_cyclomatic'] for r in results if r['avg_cyclomatic']]):.2f}  "
                       f"cog={np.nanmean([r['cognitive_complexity'] for r in results if r['cognitive_complexity']]):.1f} ---")

    if use_mean:
        for h in mean_hook_handles:
            h.remove()

    print(f"结果已保存 → {output_json} ({len(results)} 条)")

    # summary
    scores = [r["answer_score"] for r in results]
    correct = [r for r in results if r["answer_score"] == 1.0]
    cc_correct = [r["avg_cyclomatic"] for r in correct if r["avg_cyclomatic"] is not None]
    cog_correct = [r["cognitive_complexity"] for r in correct if r["cognitive_complexity"] is not None]

    if N_SAMPLES == 1:
        pass_at_1 = np.mean(scores)
    else:
        from collections import defaultdict
        by_task = defaultdict(list)
        for r in results:
            by_task[r["task_id"]].append(r["answer_score"])
        pa1 = []
        for tid, sc in by_task.items():
            n, c = len(sc), sum(1 for s in sc if s == 1.0)
            pa1.append(1.0 - math.comb(n - c, 1) / math.comb(n, 1) if n >= 1 and c <= n else float(c > 0))
        pass_at_1 = np.mean(pa1)

    print(f"  pass@1={pass_at_1:.4f}  "
          f"cc={np.mean(cc_correct):.2f}  cog={np.mean(cog_correct):.2f}" if cc_correct else
          f"  pass@1={pass_at_1:.4f}")

print(f"\n全部 {len(configs)} 个配置完成")
