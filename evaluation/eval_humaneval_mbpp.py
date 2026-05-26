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

MODEL_PATH  = os.environ["MODEL_PATH"]
DATA_PATH   = os.environ["DATA_PATH"]
OUTPUT_JSON = os.environ["OUTPUT_JSON"]
VERL_ROOT   = os.environ.get("VERL_ROOT", "/workspace/verl/verl")
N_SAMPLES   = int(os.environ.get("N_SAMPLES", "1"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.85"))
TOP_P       = float(os.environ.get("TOP_P", "1.0"))
MAX_TOKENS  = int(os.environ.get("MAX_TOKENS", "20480"))
TP_SIZE     = int(os.environ.get("TP_SIZE", "1"))
GPU_MEM     = float(os.environ.get("GPU_MEM", "0.9"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "21504"))

_raw_rates = os.environ.get("COMPLEXITY_COMPRESS_RATES", "")
COMPLEXITY_COMPRESS_RATES = {}
if _raw_rates:
    for _part in _raw_rates.split(","):
        _k, _v = _part.strip().split(":")
        COMPLEXITY_COMPRESS_RATES[_k.strip()] = float(_v.strip())
    print(f"Complexity compress rates: {COMPLEXITY_COMPRESS_RATES}")

if VERL_ROOT not in sys.path:
    sys.path.insert(0, VERL_ROOT)

from vllm import LLM, SamplingParams
from sandbox_fusion import set_endpoint, run_code, RunCodeRequest, RunStatus
from radon.complexity import cc_visit
from radon.raw import analyze as raw_analyze
from cognitive_complexity.api import get_cognitive_complexity
from verl.utils.reward_score.code_complexity import _sandbox_selector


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
    if n_total == 0 and n_error == 0:
        stderr = result.run_result.stderr if result.run_result else "no run_result"
        print(f"  [DEBUG] 0/0 tests, status={result.status}, stdout={stdout[:200]}, stderr={stderr[:200] if stderr else 'None'}")
    return answer_score, pass_ratio, f"{n_passed}/{n_total}", n_error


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
            marker = "<|im_end|>\n<|im_start|>assistant"
            if marker in content:
                pos = content.index(marker)
                content = content[:pos] + requirement + content[pos:]

    problems.append({
        "task_id":      extra["task_id"],
        "entry_point":  extra["entry_point"],
        "ground_truth": reward["ground_truth"],
        "chat_prompt":  content,
    })

print(f"加载模型 {MODEL_PATH} (tp={TP_SIZE})...")
llm = LLM(model=MODEL_PATH, tensor_parallel_size=TP_SIZE, trust_remote_code=True,
           gpu_memory_utilization=GPU_MEM, max_model_len=MAX_MODEL_LEN)
params = SamplingParams(n=N_SAMPLES, temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_TOKENS)
print(f"生成中 (n={N_SAMPLES}, temp={TEMPERATURE})...")
outputs = llm.generate([p["chat_prompt"] for p in problems], params)
del llm

results = []
for i, (problem, output) in enumerate(tqdm(zip(problems, outputs), total=len(problems), desc="评测")):
    for j, completion in enumerate(output.outputs):
        raw_text = completion.text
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
        })
        status = "PASS" if answer_score == 1.0 else f"FAIL({pass_ratio:.2f})"
        cc_s   = f"{cx['avg_cyclomatic']:.1f}" if cx['avg_cyclomatic'] is not None else "N/A"
        sloc_s = str(cx['sloc']) if cx['sloc'] is not None else "N/A"
        cog_s  = str(cx['cognitive_complexity']) if cx['cognitive_complexity'] is not None else "N/A"
        err_s = f" err={n_error}" if n_error else ""
        tqdm.write(f"  [{i+1:>4}/{len(problems)}] {problem['entry_point']:<28} {status:<12} "
                   f"tests={detail:<8} cc={cc_s:<6} sloc={sloc_s:<5} cog={cog_s}{err_s}")
    if (i + 1) % 20 == 0:
        tqdm.write(f"  --- [{i+1}/{len(problems)}] running avg: "
                   f"answer={np.mean([r['answer_score'] for r in results]):.3f}  "
                   f"pass_ratio={np.mean([r['pass_ratio'] for r in results]):.3f}  "
                   f"cc={np.nanmean([r['avg_cyclomatic'] for r in results if r['avg_cyclomatic']]):.2f}  "
                   f"sloc={np.nanmean([r['sloc'] for r in results if r['sloc']]):.1f}  "
                   f"cog={np.nanmean([r['cognitive_complexity'] for r in results if r['cognitive_complexity']]):.1f} ---")

os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
with open(OUTPUT_JSON, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\n结果已保存 → {OUTPUT_JSON}")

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
print(f"  HumanEval ({len(results)} samples, {len(problems)} problems)")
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
