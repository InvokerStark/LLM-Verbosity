"""
Four-category baseline evaluation for code generation (local vLLM models).

Categories:
  1: w/o Complexity Constraint  — current prompt, no modification
  2: w/ Complexity Constraint   — prompt asks for low-complexity code
  3: Best-of-N                  — generate N candidates, pick correct + lowest complexity
  4: Generate + Rewrite         — generate then rewrite for lower complexity

Environment variables:
  CATEGORY        — 1/2/3/4 (required)
  MODEL_PATH      — local model path (required)
  DATA_PATH       — parquet file path (required)
  OUTPUT_JSON     — output file path (required)
  BEST_OF_N       — N for category 3 (default: 8)
  ENABLE_THINKING — true/false, default true (controls <think> in prompt suffix)
  N_SAMPLES       — samples per problem for cat1/2/4 (default: 1)
  TEMPERATURE     — sampling temperature (default: 0.85)
  TOP_P           — top-p (default: 1.0)
  MAX_TOKENS      — max tokens (default: 20480)
  TP_SIZE         — tensor parallel size (default: 1)
  GPU_MEM         — vLLM gpu memory utilization (default: 0.9)
  MAX_MODEL_LEN   — vLLM max model length (default: 21504)
  VERL_ROOT       — path to verl repo root
"""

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
from tqdm import tqdm

CATEGORY       = int(os.environ["CATEGORY"])
MODEL_PATH     = os.environ["MODEL_PATH"]
DATA_PATH      = os.environ["DATA_PATH"]
OUTPUT_JSON    = os.environ["OUTPUT_JSON"]
VERL_ROOT      = os.environ.get("VERL_ROOT", "/workspace/verl")
N_SAMPLES      = int(os.environ.get("N_SAMPLES", "1"))
TEMPERATURE    = float(os.environ.get("TEMPERATURE", "0.85"))
TOP_P          = float(os.environ.get("TOP_P", "1.0"))
MAX_TOKENS     = int(os.environ.get("MAX_TOKENS", "20480"))
TP_SIZE        = int(os.environ.get("TP_SIZE", "1"))
GPU_MEM        = float(os.environ.get("GPU_MEM", "0.9"))
MAX_MODEL_LEN  = int(os.environ.get("MAX_MODEL_LEN", "21504"))
BEST_OF_N      = int(os.environ.get("BEST_OF_N", "8"))
ENABLE_THINKING = os.environ.get("ENABLE_THINKING", "true").lower() == "true"

assert CATEGORY in (1, 2, 3, 4), f"CATEGORY must be 1/2/3/4, got {CATEGORY}"

if VERL_ROOT not in sys.path:
    sys.path.insert(0, VERL_ROOT)

from vllm import LLM, SamplingParams
from sandbox_fusion import set_endpoint, run_code, RunCodeRequest, RunStatus
from radon.complexity import cc_visit
from radon.raw import analyze as raw_analyze
from cognitive_complexity.api import get_cognitive_complexity
from verl.utils.reward_score.code_complexity import _sandbox_selector

CATEGORY_NAMES = {1: "w/o Complexity Constraint", 2: "w/ Complexity Constraint",
                  3: "Best-of-N", 4: "Generate + Rewrite"}

CAT2_SUFFIX = (
    "\n\nWrite code with low cyclomatic complexity and low cognitive complexity. "
    "Prefer concise expressions over verbose loops and deep nesting."
)

CAT4_REWRITE_USER = (
    "Below is a correct Python solution. Rewrite it to have lower cyclomatic complexity "
    "and cognitive complexity while keeping correctness.\n\n"
    "```python\n{code}\n```\n\n"
    "Please reason step by step, and put your final answer between ``` and ``` tags."
)

SYSTEM_MSG = "You are a helpful assistant."


# ── Code extraction (local model: prepend <think>) ──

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


# ── Complexity ──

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


# ── Test execution ──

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


# ── Token counting (character-based for local models) ──

def count_tokens_by_section(raw_output):
    """Returns (answer_tokens, total_tokens) as character counts.
    For local models, raw_output starts with thinking (no <think> tag, already stripped by vLLM).
    We prepend <think> to parse consistently.
    """
    full_text = "<think>\n" + raw_output
    total_tokens = len(full_text)
    if "</think>" in full_text:
        answer_text = full_text.split("</think>", 1)[1]
        answer_tokens = len(answer_text)
    else:
        answer_tokens = total_tokens
    return answer_tokens, total_tokens


def compute_token_stats(raw_output, extracted_code):
    answer_tokens, total_tokens = count_tokens_by_section(raw_output)
    code_tokens = len(extracted_code) if extracted_code else 0
    return {
        "code_tokens": code_tokens,
        "answer_tokens": answer_tokens,
        "total_tokens": total_tokens,
    }


# ── Prompt building ──

def build_chat_prompt(user_content):
    """Build Qwen chat template prompt string."""
    think_tag = "<think>\n" if ENABLE_THINKING else ""
    return (
        f"<|im_start|>system\n{SYSTEM_MSG}<|im_end|>\n"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n{think_tag}"
    )


def modify_prompt_cat2(chat_prompt):
    """Inject complexity constraint into the user message portion."""
    marker = "<|im_end|>\n<|im_start|>assistant"
    if marker in chat_prompt:
        pos = chat_prompt.index(marker)
        return chat_prompt[:pos] + CAT2_SUFFIX + chat_prompt[pos:]
    return chat_prompt


def build_rewrite_prompt(code):
    """Build a full chat prompt for the rewrite step (Cat4)."""
    user_content = CAT4_REWRITE_USER.format(code=code)
    return build_chat_prompt(user_content)


# ── Load data ──

def _load(v):
    return json.loads(v) if isinstance(v, str) else v


df = pd.read_parquet(DATA_PATH)
print(f"共 {len(df)} 题, Category: {CATEGORY} ({CATEGORY_NAMES[CATEGORY]})")
if CATEGORY == 3:
    print(f"Best-of-N: N={BEST_OF_N}")
print(f"Thinking: {'ON' if ENABLE_THINKING else 'OFF'}")

problems = []
for _, row in df.iterrows():
    extra = _load(row["extra_info"])
    reward = _load(row["reward_model"])
    prompt_list = _load(row["prompt"])
    content = prompt_list[0]["content"]

    if not ENABLE_THINKING:
        content = content.replace("<|im_start|>assistant\n<think>\n", "<|im_start|>assistant\n")

    problems.append({
        "task_id":      extra["task_id"],
        "entry_point":  extra["entry_point"],
        "ground_truth": reward["ground_truth"],
        "chat_prompt":  content,
    })


# ── Category-specific prompt lists ──

if CATEGORY == 2:
    prompts = [modify_prompt_cat2(p["chat_prompt"]) for p in problems]
else:
    prompts = [p["chat_prompt"] for p in problems]


# ── Generation ──

print(f"加载模型 {MODEL_PATH} (tp={TP_SIZE})...")
llm = LLM(model=MODEL_PATH, tensor_parallel_size=TP_SIZE, trust_remote_code=True,
           gpu_memory_utilization=GPU_MEM, max_model_len=MAX_MODEL_LEN)

if CATEGORY == 3:
    n_gen = BEST_OF_N
elif CATEGORY == 4:
    n_gen = 1
else:
    n_gen = N_SAMPLES

params = SamplingParams(n=n_gen, temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_TOKENS)
print(f"Round 1 生成中 (n={n_gen}, temp={TEMPERATURE})...")
outputs = llm.generate(prompts, params)


# ── Evaluate and build results ──

def evaluate_output(problem, raw_text):
    """Evaluate a single generation: extract code, compute complexity, run tests, count tokens."""
    code = extract_code(raw_text, entry_point=problem["entry_point"])
    cx = compute_complexity(code)
    answer_score, pass_ratio, detail, n_error = run_pytest(code, problem["ground_truth"])
    token_stats = compute_token_stats(raw_text, code)
    return {
        "task_id":              problem["task_id"],
        "entry_point":          problem["entry_point"],
        "extracted_code":       code,
        "raw_output":           raw_text,
        "answer_score":         answer_score,
        "pass_ratio":           pass_ratio,
        "avg_cyclomatic":       cx["avg_cyclomatic"],
        "max_cyclomatic":       cx["max_cyclomatic"],
        "sloc":                 cx["sloc"],
        "cognitive_complexity": cx["cognitive_complexity"],
        "detail":               detail,
        **token_stats,
    }


results = []

if CATEGORY in (1, 2):
    for i, (problem, output) in enumerate(tqdm(zip(problems, outputs), total=len(problems), desc="评测")):
        for j, completion in enumerate(output.outputs):
            r = evaluate_output(problem, completion.text)
            r["sample_id"] = j
            r["prompt"] = prompts[i]
            results.append(r)
            status = "PASS" if r["answer_score"] == 1.0 else f"FAIL({r['pass_ratio']:.2f})"
            cc_s = f"{r['avg_cyclomatic']:.1f}" if r['avg_cyclomatic'] is not None else "N/A"
            cog_s = str(r['cognitive_complexity']) if r['cognitive_complexity'] is not None else "N/A"
            tqdm.write(f"  {r['entry_point']:<28} {status:<12} cc={cc_s:<6} cog={cog_s}")

elif CATEGORY == 3:
    for i, (problem, output) in enumerate(tqdm(zip(problems, outputs), total=len(problems), desc="评测")):
        candidates = []
        for j, completion in enumerate(output.outputs):
            r = evaluate_output(problem, completion.text)
            r["sample_id"] = j
            r["prompt"] = prompts[i]
            candidates.append(r)

        correct = [c for c in candidates if c["answer_score"] == 1.0]
        if correct:
            def _complexity_key(c):
                cc = c["avg_cyclomatic"] if c["avg_cyclomatic"] is not None else 999
                cog = c["cognitive_complexity"] if c["cognitive_complexity"] is not None else 999
                return cc + cog
            best = min(correct, key=_complexity_key)
        else:
            best = max(candidates, key=lambda c: c["pass_ratio"])

        best["sample_id"] = 0
        best["best_of_n"] = BEST_OF_N
        best["n_correct"] = len(correct)
        avg_total = int(np.mean([c["total_tokens"] for c in candidates]))
        best["avg_total_tokens"] = avg_total
        results.append(best)

        status = "PASS" if best["answer_score"] == 1.0 else f"FAIL({best['pass_ratio']:.2f})"
        cc_s = f"{best['avg_cyclomatic']:.1f}" if best['avg_cyclomatic'] is not None else "N/A"
        cog_s = str(best['cognitive_complexity']) if best['cognitive_complexity'] is not None else "N/A"
        tqdm.write(f"  {best['entry_point']:<28} {status:<12} cc={cc_s:<6} cog={cog_s} "
                   f"correct={len(correct)}/{BEST_OF_N}")

elif CATEGORY == 4:
    # Round 1 results: extract code for rewrite
    r1_codes = []
    r1_stats = []
    for i, (problem, output) in enumerate(zip(problems, outputs)):
        raw_text = output.outputs[0].text
        code = extract_code(raw_text, entry_point=problem["entry_point"])
        token_stats = compute_token_stats(raw_text, code)
        r1_codes.append(code)
        r1_stats.append(token_stats)

    # Round 2: rewrite
    rewrite_prompts = [build_rewrite_prompt(code) for code in r1_codes]
    params_r2 = SamplingParams(n=1, temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_TOKENS)
    print(f"Round 2 (Rewrite) 生成中...")
    outputs_r2 = llm.generate(rewrite_prompts, params_r2)

    for i, (problem, output_r2) in enumerate(tqdm(zip(problems, outputs_r2), total=len(problems), desc="评测R2")):
        raw_text_r2 = output_r2.outputs[0].text
        r = evaluate_output(problem, raw_text_r2)
        r["sample_id"] = 0
        r["prompt"] = prompts[i]
        r["r1_extracted_code"] = r1_codes[i]
        r["r1_code_tokens"] = r1_stats[i]["code_tokens"]
        r["r1_answer_tokens"] = r1_stats[i]["answer_tokens"]
        r["r1_total_tokens"] = r1_stats[i]["total_tokens"]
        r["rewrite_prompt"] = rewrite_prompts[i]
        results.append(r)

        status = "PASS" if r["answer_score"] == 1.0 else f"FAIL({r['pass_ratio']:.2f})"
        cc_s = f"{r['avg_cyclomatic']:.1f}" if r['avg_cyclomatic'] is not None else "N/A"
        cog_s = str(r['cognitive_complexity']) if r['cognitive_complexity'] is not None else "N/A"
        tqdm.write(f"  {r['entry_point']:<28} {status:<12} cc={cc_s:<6} cog={cog_s}")

del llm

# ── Save ──

results.sort(key=lambda r: (r["task_id"], r.get("sample_id", 0)))
os.makedirs(os.path.dirname(OUTPUT_JSON) or ".", exist_ok=True)
with open(OUTPUT_JSON, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\n结果已保存 → {OUTPUT_JSON}")

# ── Summary ──

scores = [r["answer_score"] for r in results]
cc_vals = [r["avg_cyclomatic"] for r in results if r["avg_cyclomatic"] is not None]
cog_vals = [r["cognitive_complexity"] for r in results if r["cognitive_complexity"] is not None]
total_toks = [r["total_tokens"] for r in results if r.get("total_tokens") is not None]
answer_toks = [r["answer_tokens"] for r in results if r.get("answer_tokens") is not None]
code_toks = [r["code_tokens"] for r in results if r.get("code_tokens") is not None]

if N_SAMPLES == 1 or CATEGORY == 3:
    pass_at_1 = np.mean(scores)
else:
    from collections import defaultdict
    by_task = defaultdict(list)
    for r in results:
        by_task[r["task_id"]].append(r["answer_score"])
    pa1_list = []
    for tid, sc in by_task.items():
        n, c = len(sc), sum(1 for s in sc if s == 1.0)
        pa1_list.append(1.0 - math.comb(n - c, 1) / math.comb(n, 1) if n >= 1 and c <= n else float(c > 0))
    pass_at_1 = np.mean(pa1_list)

print(f"\n{'='*70}")
print(f"  {MODEL_PATH.split('/')[-1]} | Cat{CATEGORY}: {CATEGORY_NAMES[CATEGORY]}")
print(f"  {len(results)} results, {len(problems)} problems")
print(f"{'='*70}")
print(f"  pass@1           : {pass_at_1:.4f}")
print(f"  answer_score     : {np.mean(scores):.4f}")
if cc_vals:
    print(f"  avg_cyclomatic   : {np.mean(cc_vals):.2f}")
    print(f"  cognitive_complex: {np.mean(cog_vals):.2f}")
if total_toks:
    print(f"  avg code_tokens  : {np.mean(code_toks):.0f}")
    print(f"  avg answer_tokens: {np.mean(answer_toks):.0f}")
    print(f"  avg total_tokens : {np.mean(total_toks):.0f}")
if CATEGORY == 3:
    n_correct_list = [r.get("n_correct", 0) for r in results]
    print(f"  avg n_correct/N  : {np.mean(n_correct_list):.1f}/{BEST_OF_N}")
print(f"{'='*70}")
