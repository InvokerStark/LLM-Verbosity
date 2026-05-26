"""
Four-category baseline evaluation for code generation (API models).

Categories:
  1: w/o Complexity Constraint  — current prompt, no modification
  2: w/ Complexity Constraint   — prompt asks for low-complexity code
  3: Best-of-N                  — generate N candidates, pick correct + lowest complexity
  4: Generate + Rewrite         — generate then rewrite for lower complexity

Environment variables:
  CATEGORY        — 1/2/3/4 (required)
  API_MODEL       — model name (required)
  DATA_PATH       — parquet file path (required)
  OUTPUT_JSON     — output file path (required)
  BEST_OF_N       — N for category 3 (default: 8)
  ENABLE_THINKING — true/false, default true
  N_SAMPLES       — samples per problem for cat1/2/4 (default: 1)
  TEMPERATURE     — sampling temperature (default: 0.85)
  TOP_P           — top-p (default: 1.0)
  MAX_TOKENS      — max tokens (default: 20480)
  MAX_CONCURRENT  — concurrent API calls (default: 10)
  API_KEY         — comma-separated API keys
  API_BASE_URL    — API base URL
  VERL_ROOT       — path to verl repo root
"""

import os
import sys
import re
import json
import math
import ast
import time
import base64
import textwrap
import numpy as np
import pandas as pd
import openai
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

CATEGORY       = int(os.environ["CATEGORY"])
API_MODEL      = os.environ["API_MODEL"]
DATA_PATH      = os.environ["DATA_PATH"]
OUTPUT_JSON    = os.environ["OUTPUT_JSON"]
VERL_ROOT      = os.environ.get("VERL_ROOT", "/workspace/verl")
N_SAMPLES      = int(os.environ.get("N_SAMPLES", "1"))
TEMPERATURE    = float(os.environ.get("TEMPERATURE", "0.85"))
TOP_P          = float(os.environ.get("TOP_P", "1.0"))
MAX_TOKENS     = int(os.environ.get("MAX_TOKENS", "20480"))
MAX_CONCURRENT = int(os.environ.get("MAX_CONCURRENT", "10"))
BEST_OF_N      = int(os.environ.get("BEST_OF_N", "8"))
ENABLE_THINKING = os.environ.get("ENABLE_THINKING", "true").lower() == "true"
API_KEYS       = [k.strip() for k in os.environ.get("API_KEY", "").split(",") if k.strip()]
API_BASE_URL   = os.environ.get("API_BASE_URL", "http://localhost:8000/v1")
API_KEY        = API_KEYS[0] if API_KEYS else ""

assert CATEGORY in (1, 2, 3, 4), f"CATEGORY must be 1/2/3/4, got {CATEGORY}"

if VERL_ROOT not in sys.path:
    sys.path.insert(0, VERL_ROOT)

from sandbox_fusion import set_endpoint, run_code, RunCodeRequest, RunStatus
from radon.complexity import cc_visit
from radon.raw import analyze as raw_analyze
from cognitive_complexity.api import get_cognitive_complexity
from verl.utils.reward_score.code_complexity import _sandbox_selector

CATEGORY_NAMES = {1: "w/o Complexity Constraint", 2: "w/ Complexity Constraint",
                  3: "Best-of-N", 4: "Generate + Rewrite"}

CAT2_SUFFIX = (
    "\n\nWrite code with low cyclomatic complexity and low cognitive complexity. "
    "Prefer concise expressions, list comprehensions, and built-in functions over verbose loops and deep nesting."
)

CAT4_REWRITE_TEMPLATE = (
    "Below is a correct Python solution. Rewrite it to have lower cyclomatic complexity "
    "and cognitive complexity while keeping correctness.\n\n"
    "```python\n{code}\n```\n\n"
    "Please reason step by step, and put your final answer between ``` and ``` tags."
)

# ── Retry decorator ──

def retry(retry_count=3, sleep_seconds=3):
    def dec(func):
        def wrapper(*args, **kwargs):
            for attempt in range(retry_count + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    print(f"  [API error] {e} (retry {attempt}/{retry_count})")
                    if attempt < retry_count and sleep_seconds > 0:
                        time.sleep(sleep_seconds)
            return None, None
        return wrapper
    return dec


# ── API key probing ──

def _probe_api_keys(model):
    global API_KEY
    if len(API_KEYS) <= 1:
        return
    test_messages = [{"role": "user", "content": "Say hi"}]
    for key in API_KEYS:
        try:
            client = openai.OpenAI(base_url=API_BASE_URL, api_key=key)
            resp = client.chat.completions.create(
                model=model, messages=test_messages, max_tokens=8,
            )
            if resp and resp.choices:
                API_KEY = key
                print(f"[API] Key ...{key[-8:]} works for model={model}")
                return
        except Exception as e:
            print(f"[API] Key ...{key[-8:]} failed for model={model}: {e}")
    print(f"[API] WARNING: no working key found, using first key")
    API_KEY = API_KEYS[0]


# ── API call (returns text + usage dict) ──

@retry(retry_count=3, sleep_seconds=3)
def call_api(messages, model):
    """Returns (response_text, usage_dict). usage_dict has completion_tokens, total_tokens etc."""
    client = openai.OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    kwargs = dict(
        model=model,
        messages=messages,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=MAX_TOKENS,
    )

    if model == "qwen3-235b-a22b":
        kwargs["extra_body"] = {"enable_thinking": ENABLE_THINKING}
        kwargs["stream"] = True
        kwargs["stream_options"] = {"include_usage": True}
        resp = client.chat.completions.create(**kwargs)
        text = ""
        usage = {}
        for chunk in resp:
            if hasattr(chunk, 'choices') and len(chunk.choices) > 0:
                delta = chunk.choices[0].delta
                if hasattr(delta, 'content') and delta.content:
                    text += delta.content
            if hasattr(chunk, 'usage') and chunk.usage:
                usage = {
                    "completion_tokens": chunk.usage.completion_tokens,
                    "prompt_tokens": chunk.usage.prompt_tokens,
                    "total_tokens": chunk.usage.total_tokens,
                }
        return text, usage

    REASONING_EFFORT_MODELS = (
        "gemini-2.5-flash", "gemini-2.5-pro", "gemini-3.1-pro",
        "claude-4.1-opus", "claude-4.6-opus",
        "gpt-5", "gpt-5.5",
        "deepseek-v4-pro",
    )
    if model in REASONING_EFFORT_MODELS:
        if ENABLE_THINKING:
            kwargs["reasoning_effort"] = "high"

    resp = client.chat.completions.create(**kwargs)
    if resp and resp.choices and len(resp.choices) > 0:
        text = resp.choices[0].message.content or ""
        usage = {}
        if resp.usage:
            usage = {
                "completion_tokens": resp.usage.completion_tokens,
                "prompt_tokens": resp.usage.prompt_tokens,
                "total_tokens": resp.usage.total_tokens,
            }
        return text, usage
    return "", {}


# ── Prompt parsing ──

def parse_chat_template(content):
    messages = []
    parts = re.split(r"<\|im_start\|>(\w+)\n", content)
    for i in range(1, len(parts), 2):
        role = parts[i]
        text = parts[i + 1] if i + 1 < len(parts) else ""
        text = re.sub(r"<\|im_end\|>.*", "", text, flags=re.DOTALL).strip()
        if role == "assistant":
            text = re.sub(r"<think>.*", "", text, flags=re.DOTALL).strip()
            if not text:
                continue
        if text:
            messages.append({"role": role, "content": text})
    return messages


# ── Code extraction ──

def extract_code(raw_output, entry_point=None):
    text = raw_output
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


# ── Token counting ──

def count_tokens_by_section(raw_output):
    """Count tokens for think, code (answer), and total sections.
    Returns (code_tokens, answer_tokens, total_tokens).
    - code_tokens: character count of extracted code block
    - answer_tokens: character count of everything after </think>
    - total_tokens: character count of entire output (including thinking)
    """
    total_tokens = len(raw_output)

    if "</think>" in raw_output:
        parts = raw_output.split("</think>", 1)
        think_text = parts[0]
        if "<think>" in think_text:
            think_text = think_text.split("<think>", 1)[1]
        answer_text = parts[1]
        answer_tokens = len(answer_text)
    else:
        answer_tokens = total_tokens

    return answer_tokens, total_tokens


def compute_token_stats(raw_output, extracted_code, usage=None):
    """Build token stats dict."""
    answer_tokens, total_tokens = count_tokens_by_section(raw_output)
    code_tokens = len(extracted_code) if extracted_code else 0

    stats = {
        "code_tokens": code_tokens,
        "answer_tokens": answer_tokens,
        "total_tokens": total_tokens,
    }

    if usage and usage.get("completion_tokens"):
        stats["api_completion_tokens"] = usage["completion_tokens"]

    return stats


# ── Category-specific prompt modification ──

def modify_messages_cat2(messages):
    """Append complexity constraint to the last user message."""
    messages = [dict(m) for m in messages]
    for msg in reversed(messages):
        if msg["role"] == "user":
            msg["content"] += CAT2_SUFFIX
            break
    return messages


def build_rewrite_messages(original_code):
    """Build messages for category 4 rewrite step."""
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": CAT4_REWRITE_TEMPLATE.format(code=original_code)},
    ]


# ── Evaluation functions per category ──

def eval_cat1(problem):
    """Category 1: standard evaluation."""
    raw_output, usage = call_api(problem["messages"], API_MODEL)
    if raw_output is None:
        raw_output, usage = "", {}
    code = extract_code(raw_output, entry_point=problem["entry_point"])
    cx = compute_complexity(code)
    answer_score, pass_ratio, detail, n_error = run_pytest(code, problem["ground_truth"])
    token_stats = compute_token_stats(raw_output, code, usage)
    return {
        "task_id":              problem["task_id"],
        "entry_point":          problem["entry_point"],
        "sample_id":            0,
        "prompt":               problem["messages"],
        "extracted_code":       code,
        "raw_output":           raw_output,
        "answer_score":         answer_score,
        "pass_ratio":           pass_ratio,
        "avg_cyclomatic":       cx["avg_cyclomatic"],
        "max_cyclomatic":       cx["max_cyclomatic"],
        "sloc":                 cx["sloc"],
        "cognitive_complexity": cx["cognitive_complexity"],
        "detail":               detail,
        **token_stats,
    }


def eval_cat2(problem):
    """Category 2: add complexity constraint to prompt."""
    messages = modify_messages_cat2(problem["messages"])
    raw_output, usage = call_api(messages, API_MODEL)
    if raw_output is None:
        raw_output, usage = "", {}
    code = extract_code(raw_output, entry_point=problem["entry_point"])
    cx = compute_complexity(code)
    answer_score, pass_ratio, detail, n_error = run_pytest(code, problem["ground_truth"])
    token_stats = compute_token_stats(raw_output, code, usage)
    return {
        "task_id":              problem["task_id"],
        "entry_point":          problem["entry_point"],
        "sample_id":            0,
        "prompt":               messages,
        "extracted_code":       code,
        "raw_output":           raw_output,
        "answer_score":         answer_score,
        "pass_ratio":           pass_ratio,
        "avg_cyclomatic":       cx["avg_cyclomatic"],
        "max_cyclomatic":       cx["max_cyclomatic"],
        "sloc":                 cx["sloc"],
        "cognitive_complexity": cx["cognitive_complexity"],
        "detail":               detail,
        **token_stats,
    }


def eval_cat3(problem):
    """Category 3: Best-of-N — generate N, pick correct + lowest complexity."""
    candidates = []
    for i in range(BEST_OF_N):
        raw_output, usage = call_api(problem["messages"], API_MODEL)
        if raw_output is None:
            raw_output, usage = "", {}
        code = extract_code(raw_output, entry_point=problem["entry_point"])
        cx = compute_complexity(code)
        answer_score, pass_ratio, detail, n_error = run_pytest(code, problem["ground_truth"])
        token_stats = compute_token_stats(raw_output, code, usage)
        candidates.append({
            "task_id":              problem["task_id"],
            "entry_point":          problem["entry_point"],
            "sample_id":            i,
            "prompt":               problem["messages"],
            "extracted_code":       code,
            "raw_output":           raw_output,
            "answer_score":         answer_score,
            "pass_ratio":           pass_ratio,
            "avg_cyclomatic":       cx["avg_cyclomatic"],
            "max_cyclomatic":       cx["max_cyclomatic"],
            "sloc":                 cx["sloc"],
            "cognitive_complexity": cx["cognitive_complexity"],
            "detail":               detail,
            **token_stats,
        })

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
    return best


def eval_cat4(problem):
    """Category 4: Generate then rewrite with same model."""
    # Round 1: standard generation
    raw_output_r1, usage_r1 = call_api(problem["messages"], API_MODEL)
    if raw_output_r1 is None:
        raw_output_r1, usage_r1 = "", {}
    code_r1 = extract_code(raw_output_r1, entry_point=problem["entry_point"])
    token_stats_r1 = compute_token_stats(raw_output_r1, code_r1, usage_r1)

    # Round 2: rewrite
    rewrite_messages = build_rewrite_messages(code_r1)
    raw_output_r2, usage_r2 = call_api(rewrite_messages, API_MODEL)
    if raw_output_r2 is None:
        raw_output_r2, usage_r2 = "", {}
    code_r2 = extract_code(raw_output_r2, entry_point=problem["entry_point"])
    cx = compute_complexity(code_r2)
    answer_score, pass_ratio, detail, n_error = run_pytest(code_r2, problem["ground_truth"])
    token_stats_r2 = compute_token_stats(raw_output_r2, code_r2, usage_r2)

    return {
        "task_id":              problem["task_id"],
        "entry_point":          problem["entry_point"],
        "sample_id":            0,
        "prompt":               problem["messages"],
        "extracted_code":       code_r2,
        "raw_output":           raw_output_r2,
        "answer_score":         answer_score,
        "pass_ratio":           pass_ratio,
        "avg_cyclomatic":       cx["avg_cyclomatic"],
        "max_cyclomatic":       cx["max_cyclomatic"],
        "sloc":                 cx["sloc"],
        "cognitive_complexity": cx["cognitive_complexity"],
        "detail":               detail,
        # R2 (rewrite) token stats
        "code_tokens":          token_stats_r2["code_tokens"],
        "answer_tokens":        token_stats_r2["answer_tokens"],
        "total_tokens":         token_stats_r2["total_tokens"],
        # R1 (original generation) token stats for reference
        "r1_code_tokens":       token_stats_r1["code_tokens"],
        "r1_answer_tokens":     token_stats_r1["answer_tokens"],
        "r1_total_tokens":      token_stats_r1["total_tokens"],
        "r1_extracted_code":    code_r1,
        "rewrite_prompt":       rewrite_messages,
    }


EVAL_FN = {1: eval_cat1, 2: eval_cat2, 3: eval_cat3, 4: eval_cat4}

# ── Main ──

df = pd.read_parquet(DATA_PATH)
print(f"共 {len(df)} 题, 模型: {API_MODEL}, Category: {CATEGORY} ({CATEGORY_NAMES[CATEGORY]})")
if CATEGORY == 3:
    print(f"Best-of-N: N={BEST_OF_N}")
print(f"Thinking: {'ON' if ENABLE_THINKING else 'OFF'}")
_probe_api_keys(API_MODEL)


def _load(v):
    return json.loads(v) if isinstance(v, str) else v


problems = []
for _, row in df.iterrows():
    extra = _load(row["extra_info"])
    reward = _load(row["reward_model"])
    prompt_list = _load(row["prompt"])
    content = prompt_list[0]["content"]
    messages = parse_chat_template(content)
    problems.append({
        "task_id":      extra["task_id"],
        "entry_point":  extra["entry_point"],
        "ground_truth": reward["ground_truth"],
        "messages":     messages,
    })

eval_fn = EVAL_FN[CATEGORY]
n_repeat = N_SAMPLES if CATEGORY in (1, 2, 4) else 1

print(f"开始评测 (n_repeat={n_repeat}, temp={TEMPERATURE}, concurrent={MAX_CONCURRENT})...")

results = []
futures = []
with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
    for i, problem in enumerate(problems):
        for j in range(n_repeat):
            futures.append(executor.submit(eval_fn, problem))

    for future in tqdm(as_completed(futures), total=len(futures), desc="评测"):
        result = future.result()
        if result:
            results.append(result)
            status = "PASS" if result["answer_score"] == 1.0 else f"FAIL({result['pass_ratio']:.2f})"
            cc_s = f"{result['avg_cyclomatic']:.1f}" if result['avg_cyclomatic'] is not None else "N/A"
            cog_s = str(result['cognitive_complexity']) if result['cognitive_complexity'] is not None else "N/A"
            tqdm.write(f"  {result['entry_point']:<28} {status:<12} "
                       f"cc={cc_s:<6} cog={cog_s:<5} tokens={result.get('total_tokens', 'N/A')}")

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

pass_at_1 = np.mean(scores) if N_SAMPLES == 1 and CATEGORY != 3 else None
if pass_at_1 is None:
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
print(f"  {API_MODEL} | Cat{CATEGORY}: {CATEGORY_NAMES[CATEGORY]}")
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
