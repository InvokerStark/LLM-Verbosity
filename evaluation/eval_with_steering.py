import os
import sys
import re
import json
import math
import ast
import base64
import textwrap
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH        = os.environ["MODEL_PATH"]
DATA_PATH         = os.environ["DATA_PATH"]
OUTPUT_DIR        = os.environ["OUTPUT_DIR"]
VERL_ROOT         = os.environ.get("VERL_ROOT", "/workspace/verl/verl")
STEERING_VEC_PATH = os.environ["STEERING_VEC_PATH"]
STEERING_CONFIGS  = os.environ["STEERING_CONFIGS"]
N_SAMPLES         = int(os.environ.get("N_SAMPLES", "1"))
TEMPERATURE       = float(os.environ.get("TEMPERATURE", "0.85"))
TOP_P             = float(os.environ.get("TOP_P", "1.0"))
MAX_TOKENS        = int(os.environ.get("MAX_TOKENS", "20480"))
MODEL_NAME        = os.environ.get("MODEL_NAME", os.path.basename(MODEL_PATH))
TASK_NAME         = os.environ.get("TASK_NAME", "humanevalplus")

if VERL_ROOT not in sys.path:
    sys.path.insert(0, VERL_ROOT)

from sandbox_fusion import set_endpoint, run_code, RunCodeRequest, RunStatus
from radon.complexity import cc_visit
from radon.raw import analyze as raw_analyze
from cognitive_complexity.api import get_cognitive_complexity
from verl.utils.reward_score.code_complexity import _sandbox_selector

# ── code extraction & complexity (reused from eval_humaneval_mbpp.py) ──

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


# ── steering vector loading ──

print(f"加载 steering vector: {STEERING_VEC_PATH}")
with open(STEERING_VEC_PATH) as f:
    steering_data = json.load(f)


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


# ── parse STEERING_CONFIGS ──
# Format: "layer:dims:alpha:sign|layer:dims:alpha:sign|..."
# sign: "+" or "-"
# Example: "35:top5:1.0:+|35:top5:1.0:-|35:top1:1.0:+|35:all:0.5:+"

def parse_configs(configs_str):
    configs = []
    for item in configs_str.split("|"):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) < 3:
            print(f"跳过无效配置: {item}")
            continue
        layer = int(parts[0])
        dims = parts[1]
        alpha = float(parts[2])
        sign = parts[3] if len(parts) > 3 else "+"
        configs.append({"layer": layer, "dims": dims, "alpha": alpha, "sign": sign})
    return configs

configs = parse_configs(STEERING_CONFIGS)
print(f"共 {len(configs)} 个 steering 配置:")
for i, c in enumerate(configs):
    print(f"  [{i}] layer={c['layer']} dims={c['dims']} alpha={c['alpha']} sign={c['sign']}")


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


# ── load model ──

print(f"加载模型 {MODEL_PATH} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="cpu",
)
print("搬运模型到 GPU ...")
params = list(model.parameters())
for i, p in enumerate(tqdm(params, desc="CPU → GPU")):
    p.data = p.data.to("cuda")
print(f"模型已加载到 GPU (显存占用约 {torch.cuda.memory_allocated()/1024**3:.1f} GB)")
model.eval()

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# ── run each config ──

for cfg_idx, cfg in enumerate(configs):
    layer = cfg["layer"]
    dims = cfg["dims"]
    alpha = cfg["alpha"]
    sign = cfg["sign"]
    sign_mul = 1.0 if sign == "+" else -1.0

    tag = f"layer-{layer}_dims-{dims}_alpha-{alpha}_sign-{sign}"
    output_json = os.path.join(OUTPUT_DIR, f"{TASK_NAME}_{MODEL_NAME}_steer_{tag}_crl.json")

    if os.path.exists(output_json) and os.environ.get("OVERWRITE", "false") != "true":
        print(f"\n[{cfg_idx+1}/{len(configs)}] 跳过 {tag}: 输出已存在")
        continue

    print(f"\n{'='*60}")
    print(f"[{cfg_idx+1}/{len(configs)}] {tag}")
    print(f"{'='*60}")

    vec_key = str(layer)
    if vec_key not in steering_data["steering_vectors"]:
        print(f"  错误: layer {layer} 不在 steering vector 中，跳过")
        continue

    vec_full = np.array(steering_data["steering_vectors"][vec_key]["vector"], dtype=np.float32)
    hidden_dim = len(vec_full)
    mask, dims_desc = build_mask(vec_full, dims, hidden_dim)
    steering_vec = torch.tensor(vec_full * mask * alpha * sign_mul, dtype=torch.bfloat16)

    print(f"  steering L2 norm: {steering_vec.float().norm().item():.4f}")
    print(f"  非零维度: {int(mask.sum())}/{hidden_dim}")

    # register hook
    target_layer = model.model.layers[layer]
    hook_handle = None

    def make_hook(sv):
        def hook_fn(module, input, output):
            # output is a tuple: (hidden_states, ...) or just hidden_states
            if isinstance(output, tuple):
                hs = output[0]
                hs = hs + sv.to(hs.device)
                return (hs,) + output[1:]
            else:
                return output + sv.to(output.device)
        return hook_fn

    hook_handle = target_layer.register_forward_hook(make_hook(steering_vec))

    # generate — 边测边存，中断不丢数据
    os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
    results = []
    if os.path.exists(output_json):
        with open(output_json) as f:
            results = json.load(f)
    done_tasks = {r["task_id"] for r in results}

    for i, problem in enumerate(tqdm(problems, desc=f"生成 [{tag}]")):
        if problem["task_id"] in done_tasks:
            continue
        inputs = tokenizer(problem["chat_prompt"], return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                do_sample=True,
                num_return_sequences=N_SAMPLES,
                pad_token_id=tokenizer.pad_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        for j in range(gen_ids.shape[0]):
            raw_text = tokenizer.decode(gen_ids[j, input_len:], skip_special_tokens=True)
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
                "steering":             {"layer": layer, "dims": dims_desc, "alpha": alpha, "sign": sign},
            })
            status = "PASS" if answer_score == 1.0 else f"FAIL({pass_ratio:.2f})"
            cc_s   = f"{cx['avg_cyclomatic']:.1f}" if cx['avg_cyclomatic'] is not None else "N/A"
            cog_s  = str(cx['cognitive_complexity']) if cx['cognitive_complexity'] is not None else "N/A"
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

    # remove hook
    hook_handle.remove()
    print(f"结果已保存 → {output_json} ({len(results)} 条)")

    # summary
    scores = [r["answer_score"] for r in results]
    cc_vals = [r["avg_cyclomatic"] for r in results if r["avg_cyclomatic"] is not None]
    cog_vals = [r["cognitive_complexity"] for r in results if r["cognitive_complexity"] is not None]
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
