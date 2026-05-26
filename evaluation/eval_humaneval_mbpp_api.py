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

API_MODEL   = os.environ["API_MODEL"]
DATA_PATH   = os.environ["DATA_PATH"]
OUTPUT_JSON = os.environ["OUTPUT_JSON"]
VERL_ROOT   = os.environ.get("VERL_ROOT", "/workspace/verl")
N_SAMPLES   = int(os.environ.get("N_SAMPLES", "1"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.85"))
TOP_P       = float(os.environ.get("TOP_P", "1.0"))
MAX_TOKENS  = int(os.environ.get("MAX_TOKENS", "20480"))
MAX_CONCURRENT = int(os.environ.get("MAX_CONCURRENT", "10"))
API_KEYS    = [k.strip() for k in os.environ.get("API_KEY", "bsk-9ea517c77d92cbda3e05b174e0b4d236").split(",") if k.strip()]
API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000/v1")
API_KEY = API_KEYS[0]  # will be updated after probing

_raw_rates = os.environ.get("COMPLEXITY_COMPRESS_RATES", "")
COMPLEXITY_COMPRESS_RATES = {}
if _raw_rates:
    for _part in _raw_rates.split(","):
        _k, _v = _part.strip().split(":")
        COMPLEXITY_COMPRESS_RATES[_k.strip()] = float(_v.strip())
    print(f"Complexity compress rates: {COMPLEXITY_COMPRESS_RATES}")

if VERL_ROOT not in sys.path:
    sys.path.insert(0, VERL_ROOT)

from sandbox_fusion import set_endpoint, run_code, RunCodeRequest, RunStatus
from radon.complexity import cc_visit
from radon.raw import analyze as raw_analyze
from cognitive_complexity.api import get_cognitive_complexity
from verl.utils.reward_score.code_complexity import _sandbox_selector

RETRY_CNT = 3
SLEEP_SEC = 3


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
            return None
        return wrapper
    return dec


def _probe_api_keys(model):
    """Try each API key with a trivial request, return the first working one."""
    global API_KEY
    if len(API_KEYS) == 1:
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
    print(f"[API] WARNING: no working key found for model={model}, using first key")
    API_KEY = API_KEYS[0]


@retry(retry_count=RETRY_CNT, sleep_seconds=SLEEP_SEC)
def call_api(messages, model):
    client = openai.OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    if model == "qwen3-235b-a22b":
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=MAX_TOKENS,
            extra_body={"enable_thinking": True},
            stream=True,
        )
        response_text = ""
        for chunk in resp:
            if hasattr(chunk, 'choices') and len(chunk.choices) > 0:
                delta = chunk.choices[0].delta
                if hasattr(delta, 'content') and delta.content:
                    response_text += delta.content
        return response_text

    elif model in ("gemini-2.5-flash", "gemini-2.5-pro", "gemini-3.1-pro", "claude-4.1-opus-uncensored", "claude-4.6-opus"):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=MAX_TOKENS,
            reasoning_effort="high",
        )
        if resp and resp.choices and len(resp.choices) > 0:
            return resp.choices[0].message.content
        return None

    else:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=MAX_TOKENS,
        )
        if resp and resp.choices and len(resp.choices) > 0:
            return resp.choices[0].message.content
        return None


def parse_chat_template(content):
    """Parse Qwen chat template into standard messages list."""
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


def extract_code(raw_output, entry_point=None):
    """Extract code from API model output (no <think> wrapper expected)."""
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
        # entry_point not found in standard blocks — try fallback extraction
        if entry_point:
            fallback = _fallback_extract(text, entry_point)
            if fallback:
                return _clean_code(fallback)
        return _clean_code(blocks[-1][1].strip())
    # No standard blocks found — try fallback
    if entry_point:
        fallback = _fallback_extract(text, entry_point)
        if fallback:
            return _clean_code(fallback)
    return _clean_code(text.strip())


def _fallback_extract(text, entry_point):
    """Find the last code block containing entry_point, using greedy matching."""
    matches = list(re.finditer(r"```(\w+)?\n", text))
    for m in reversed(matches):
        start = m.end()
        rest = text[start:]
        # Find closing ``` (could be \n``` or end-of-string ```
        close = re.search(r"\n```(?:\s*\n|\s*$)", rest)
        if not close:
            close_pos = len(rest)
        else:
            close_pos = close.start()
        code = rest[:close_pos].strip()
        if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, re.MULTILINE):
            return code
    return None


def _clean_code(code):
    """Remove trailing markdown artifacts and non-code text after last function."""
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


# --- Main ---

df = pd.read_parquet(DATA_PATH)
print(f"共 {len(df)} 题, 模型: {API_MODEL}")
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

    if COMPLEXITY_COMPRESS_RATES:
        _metric_map = [
            ("cc",   "base_cyclomatic_complexity", "cyclomatic complexity", 1),
            ("sloc", "base_source_lines_of_code",  "source lines of code",  1),
            ("cog",  "base_cognitive_complexity",   "cognitive complexity",  0),
        ]
        _parts = []
        for _key, _col, _label, _min_val in _metric_map:
            if _key not in COMPLEXITY_COMPRESS_RATES:
                continue
            _base = row.get(_col)
            if _base is not None:
                _target = max(_min_val, round(float(_base) * COMPLEXITY_COMPRESS_RATES[_key]))
                if _target < int(_base):
                    _parts.append(f"{_label} close to {_target}")
        if _parts:
            requirement = "\n\nThe solution should have " + ", ".join(_parts) + "."
            for msg in messages:
                if msg["role"] == "user":
                    msg["content"] += requirement
                    break

    problems.append({
        "task_id":      extra["task_id"],
        "entry_point":  extra["entry_point"],
        "ground_truth": reward["ground_truth"],
        "messages":     messages,
    })


def eval_one(idx, problem, sample_id):
    """Call API, extract code, compute complexity, run tests."""
    raw_output = call_api(problem["messages"], API_MODEL)
    if raw_output is None:
        raw_output = ""
    code = extract_code(raw_output, entry_point=problem["entry_point"])
    cx = compute_complexity(code)
    answer_score, pass_ratio, detail, n_error = run_pytest(code, problem["ground_truth"])
    return {
        "task_id":              problem["task_id"],
        "entry_point":          problem["entry_point"],
        "sample_id":            sample_id,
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
    }


print(f"开始评测 (n={N_SAMPLES}, temp={TEMPERATURE}, concurrent={MAX_CONCURRENT})...")

results = []
futures = []
with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
    for i, problem in enumerate(problems):
        for j in range(N_SAMPLES):
            futures.append(executor.submit(eval_one, i, problem, j))

    for future in tqdm(as_completed(futures), total=len(futures), desc="评测"):
        result = future.result()
        if result:
            results.append(result)
            status = "PASS" if result["answer_score"] == 1.0 else f"FAIL({result['pass_ratio']:.2f})"
            cc_s = f"{result['avg_cyclomatic']:.1f}" if result['avg_cyclomatic'] is not None else "N/A"
            sloc_s = str(result['sloc']) if result['sloc'] is not None else "N/A"
            cog_s = str(result['cognitive_complexity']) if result['cognitive_complexity'] is not None else "N/A"
            tqdm.write(f"  {result['entry_point']:<28} {status:<12} "
                       f"tests={result['detail']:<8} cc={cc_s:<6} sloc={sloc_s:<5} cog={cog_s}")

results.sort(key=lambda r: (r["task_id"], r["sample_id"]))

os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
with open(OUTPUT_JSON, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\n结果已保存 → {OUTPUT_JSON}")

# --- Summary ---
scores = [r["answer_score"] for r in results]
ratios = [r["pass_ratio"] for r in results]
cc_vals = [r["avg_cyclomatic"] for r in results if r["avg_cyclomatic"] is not None]
sloc_vals = [r["sloc"] for r in results if r["sloc"] is not None]
cog_vals = [r["cognitive_complexity"] for r in results if r["cognitive_complexity"] is not None]
correct = [r for r in results if r["answer_score"] == 1.0]
cc_correct = [r["avg_cyclomatic"] for r in correct if r["avg_cyclomatic"] is not None]
sloc_correct = [r["sloc"] for r in correct if r["sloc"] is not None]
cog_correct = [r["cognitive_complexity"] for r in correct if r["cognitive_complexity"] is not None]

if N_SAMPLES == 1:
    pass_at_1 = np.mean(scores)
else:
    from collections import defaultdict
    by_task = defaultdict(list)
    for r in results:
        by_task[r["task_id"]].append(r["answer_score"])
    pass_at_1_list = []
    for tid, sc in by_task.items():
        n, c = len(sc), sum(1 for s in sc if s == 1.0)
        pass_at_1_list.append(1.0 - math.comb(n - c, 1) / math.comb(n, 1) if n >= 1 and c <= n else float(c > 0))
    pass_at_1 = np.mean(pass_at_1_list)

print(f"\n{'='*60}")
print(f"  {API_MODEL} ({len(results)} samples, {len(problems)} problems)")
print(f"{'='*60}")
print(f"  pass@1         : {pass_at_1:.4f}")
print(f"  answer_score   : {np.mean(scores):.4f}")
print(f"  pass_ratio     : {np.mean(ratios):.4f}")
print(f"  [全部样本] ({len(cc_vals)} extracted)")
if cc_vals:
    print(f"    avg_cyclomatic : {np.mean(cc_vals):.2f} / {np.median(cc_vals):.2f}")
    print(f"    sloc           : {np.mean(sloc_vals):.2f} / {np.median(sloc_vals):.2f}")
    print(f"    cognitive      : {np.mean(cog_vals):.2f} / {np.median(cog_vals):.2f}")
print(f"  [正确样本] ({len(correct)} samples)")
if cc_correct:
    print(f"    avg_cyclomatic : {np.mean(cc_correct):.2f} / {np.median(cc_correct):.2f}")
    print(f"    sloc           : {np.mean(sloc_correct):.2f} / {np.median(sloc_correct):.2f}")
    print(f"    cognitive      : {np.mean(cog_correct):.2f} / {np.median(cog_correct):.2f}")
print(f"{'='*60}")
