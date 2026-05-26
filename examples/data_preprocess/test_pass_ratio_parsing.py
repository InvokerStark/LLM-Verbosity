#!/usr/bin/env python3
"""
test_pass_ratio_parsing.py — 测试 pytest pass_ratio 解析可靠性

对 N_SAMPLES 个 pytest 样本各 rollout N_ROLLOUTS 次，提取代码 → sandbox 执行
pytest --tb=no -q → 解析 stdout 中的 passed/failed 计数。
解析失败不 fallback，记 NaN，最终给出解析成功率。

环境变量:
  INPUT_PATH   训练数据 parquet
  MODEL_PATH   模型路径
  N_SAMPLES    采样数 (默认 32)
  N_ROLLOUTS   rollout 数 (默认 8)
  TP_SIZE      tensor parallel (默认 8)
  MAX_TOKENS   最大生成长度 (默认 20480)
  OUTPUT_PATH  结果保存 csv (默认 test_pass_ratio_results.csv)
"""

import os
import sys
import re
import json
import math
import base64
import numpy as np
import pandas as pd
from tqdm import tqdm

# NOTE: 不在顶层 import verl / sandbox_fusion / torch，
#       避免在 vLLM fork worker 之前触发 CUDA 初始化。

VERL_ROOT = os.environ.get("VERL_ROOT", "/workspace/verl")
if VERL_ROOT not in sys.path:
    sys.path.insert(0, VERL_ROOT)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
INPUT_PATH  = os.environ["INPUT_PATH"]
MODEL_PATH  = os.environ["MODEL_PATH"]
N_SAMPLES   = int(os.environ.get("N_SAMPLES", "32"))
N_ROLLOUTS  = int(os.environ.get("N_ROLLOUTS", "8"))
MAX_TOKENS  = int(os.environ.get("MAX_TOKENS", "20480"))
TP_SIZE     = int(os.environ.get("TP_SIZE", "8"))
GPU_MEM     = float(os.environ.get("GPU_MEM_UTIL", "0.9"))
OUTPUT_PATH = os.environ.get("OUTPUT_PATH", "test_pass_ratio_results.csv")


# ---------------------------------------------------------------------------
# 纯 Python 工具函数（不依赖 verl / sandbox，可在 vLLM 之前安全调用）
# ---------------------------------------------------------------------------
def extract_answer(completion: str):
    """Split completion at </think>, return (answer_text, full_str)."""
    parts = completion.split("</think>")
    if len(parts) <= 1:
        return None, completion
    return parts[1], completion


def extract_code_blocks(text):
    """Extract ```lang\\n...\\n``` code blocks from text."""
    if not text:
        return []
    matches = re.findall(r"```(\w+)?\n(.*?)\n```", text, re.DOTALL)
    return [{"language": (lang.strip() if lang else "python"),
             "code": f"\n{code.strip()}\n"} for lang, code in matches]


def parse_pytest_stdout(stdout: str):
    """
    解析 pytest --tb=no -q 的 stdout。
    返回 (pass_ratio, n_passed, n_failed, n_error, parsed_ok)。

    三种情况:
      1. n_passed + n_failed > 0  → pass_ratio = n_passed / total, parsed_ok=True
      2. 仅 n_error > 0 (语法/导入错误) → pass_ratio = 0.0, parsed_ok=True
      3. 全部为空 (sandbox 崩溃等) 或格式不符 → pass_ratio = NaN, parsed_ok=False
    """
    n_passed = n_failed = n_error = 0
    if stdout and stdout.strip():
        m = re.search(r'(\d+)\s+passed', stdout)
        if m:
            n_passed = int(m.group(1))
        m = re.search(r'(\d+)\s+failed', stdout)
        if m:
            n_failed = int(m.group(1))
        m = re.search(r'(\d+)\s+error', stdout)
        if m:
            n_error = int(m.group(1))
    total = n_passed + n_failed
    if total > 0:
        return n_passed / total, n_passed, n_failed, n_error, True
    if n_error > 0:
        return 0.0, n_passed, n_failed, n_error, True
    return float('nan'), n_passed, n_failed, n_error, False


def check_stdout(result, expected, tol=1e-9):
    """Compare sandbox stdout against expected output. Returns 1/0/-1(error)."""
    # Inline from code_complexity.check_stdout to avoid early import
    from sandbox_fusion import RunStatus
    if result.status != RunStatus.Success:
        return -1
    ret_str = result.run_result.stdout
    if not ret_str or not ret_str.strip():
        return 0
    ret_tokens = ret_str.strip().split()
    gt_tokens = expected.strip().split()
    if len(ret_tokens) != len(gt_tokens):
        return 0
    for r, g in zip(ret_tokens, gt_tokens):
        try:
            if not math.isclose(float(r), float(g), rel_tol=tol, abs_tol=tol):
                return 0
        except ValueError:
            if r != g:
                return 0
    return 1


# ---------------------------------------------------------------------------
# Sandbox 执行（调用 sandbox_fusion，仅在 vLLM 生成完毕后使用）
# ---------------------------------------------------------------------------
def run_pytest(solution_code, ground_truth, sandbox_selector):
    """在 sandbox 中执行 pytest --tb=no -q，返回解析结果。"""
    from sandbox_fusion import set_endpoint, run_code, RunCodeRequest, RunStatus

    node = sandbox_selector.select()
    set_endpoint(f"http://{node.ip}:{node.port}")

    b64_sol = base64.b64encode(solution_code.encode('utf-8')).decode('utf-8')
    gt_bytes = ground_truth.encode('utf-8') if isinstance(ground_truth, str) else ground_truth
    b64_test = base64.b64encode(gt_bytes).decode('utf-8')

    result = run_code(RunCodeRequest(
        code="pytest test_code.py --tb=no -q", language='bash',
        files={'solution.py': b64_sol, 'test_code.py': b64_test},
    ), max_attempts=10)

    answer_score = 1.0 if result.status == RunStatus.Success else 0.0
    stdout = result.run_result.stdout if result.run_result else ""
    stderr = result.run_result.stderr if result.run_result else ""
    pass_ratio, n_passed, n_failed, n_error, parsed_ok = parse_pytest_stdout(stdout)

    return {
        "answer_score": answer_score,
        "pass_ratio": pass_ratio,
        "parsed_ok": parsed_ok,
        "n_passed": n_passed,
        "n_failed": n_failed,
        "n_error": n_error,
        "stdout": stdout,
        "stderr": stderr[:300],
        "sandbox_status": str(result.status),
    }


def run_stdin(solution_code, language, ground_truth, sandbox_selector):
    """stdin 任务：逐 case 比较 stdout（始终可解析）。"""
    from sandbox_fusion import set_endpoint, run_code, run_concurrent, RunCodeRequest

    node = sandbox_selector.select()
    set_endpoint(f"http://{node.ip}:{node.port}")

    test_cases = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    results = run_concurrent(run_code, args=[
        [RunCodeRequest(code=solution_code, language=language, stdin=inp)]
        for inp in test_cases["inputs"]
    ])
    scores = []
    for r, gt in zip(results, test_cases["outputs"]):
        s = check_stdout(r, gt)
        if s == -1:
            scores = [0.0]
            break
        scores.append(s)

    n = len(test_cases["inputs"])
    pr = sum(scores) / n if n > 0 else 0.0
    return {
        "answer_score": 1.0 if abs(pr - 1.0) < 1e-7 else 0.0,
        "pass_ratio": pr,
        "parsed_ok": True,
        "n_passed": int(sum(scores)),
        "n_total": n,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    # ── Phase 1: 加载数据（纯 pandas，无 CUDA） ──
    print(f"Loading {INPUT_PATH}")
    df = pd.read_parquet(INPUT_PATH)
    print(f"Total: {len(df)}")
    task_dist = dict(df['task'].value_counts())
    print(f"Task distribution: {task_dist}")

    # 优先选 pytest 样本
    pytest_df = df[df['task'] == 'pytest']
    stdin_df = df[df['task'] == 'stdin']

    if len(pytest_df) >= N_SAMPLES:
        sample_df = pytest_df.sample(N_SAMPLES, random_state=42)
    elif len(pytest_df) > 0:
        rest = min(N_SAMPLES - len(pytest_df), len(stdin_df))
        sample_df = pd.concat([pytest_df, stdin_df.sample(rest, random_state=42)])
    else:
        sample_df = df.sample(min(N_SAMPLES, len(df)), random_state=42)

    sample_df = sample_df.reset_index(drop=True)
    n_pt = (sample_df['task'] == 'pytest').sum()
    n_st = (sample_df['task'] == 'stdin').sum()
    print(f"\nSampled {len(sample_df)}: pytest={n_pt}, stdin={n_st}")

    # ── Phase 2: vLLM rollout（首次初始化 CUDA，安全 fork workers） ──
    from vllm import LLM, SamplingParams

    print(f"\nLoading model {MODEL_PATH} (tp={TP_SIZE})")
    llm = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=TP_SIZE,
        gpu_memory_utilization=GPU_MEM,
        trust_remote_code=True,
    )
    params = SamplingParams(
        n=N_ROLLOUTS, temperature=0.7,
        top_p=1.0, max_tokens=MAX_TOKENS,
    )

    prompts = []
    for i in range(len(sample_df)):
        p = sample_df.at[i, 'prompt']
        prompts.append(p[0]['content'] if isinstance(p, list) else str(p))

    total_rollouts = len(prompts) * N_ROLLOUTS
    print(f"Generating {len(prompts)} x {N_ROLLOUTS} = {total_rollouts} rollouts ...")
    outputs = llm.generate(prompts, params)

    # 释放 vLLM 显存
    del llm
    import gc; gc.collect()

    # ── Phase 3: 初始化 sandbox（vLLM 已完成 fork，现在安全） ──
    from py_common.addressing.bili_selector import BiliSelector
    sandbox_selector = BiliSelector(
        "http://ai.llm.llm-sandbox", {'loadbalancer': {'type': 'random'}}
    )

    # ── Phase 4: 提取代码 + sandbox 执行 + 解析 ──
    records = []
    for i in tqdm(range(len(sample_df)), desc="Testing"):
        task = sample_df.at[i, 'task']
        rm = sample_df.at[i, 'reward_model']
        gt = rm['ground_truth'] if isinstance(rm, dict) else ""

        for j, c in enumerate(outputs[i].outputs):
            text = c.text
            answer, _ = extract_answer("<think>\n" + text)

            rec = {
                "sample": i, "rollout": j, "task": task,
                "has_answer": False, "has_code": False,
                "parsed_ok": False, "pass_ratio": float("nan"),
                "answer_score": 0.0, "fail_reason": "",
            }

            if answer is None:
                rec["fail_reason"] = "no_</think>"
                records.append(rec)
                continue
            rec["has_answer"] = True

            blocks = extract_code_blocks(answer)
            if not blocks or not blocks[-1]['code'].strip():
                rec["fail_reason"] = "no_code_block"
                records.append(rec)
                continue
            rec["has_code"] = True

            code = blocks[-1]['code']
            lang = blocks[-1]['language']

            if task == "pytest":
                r = run_pytest(code, gt, sandbox_selector)
                rec["answer_score"] = r["answer_score"]
                rec["pass_ratio"]   = r["pass_ratio"]
                rec["parsed_ok"]    = r["parsed_ok"]
                rec["n_passed"]     = r["n_passed"]
                rec["n_failed"]     = r["n_failed"]
                rec["n_error"]      = r["n_error"]
                rec["sandbox_status"] = r["sandbox_status"]
                rec["stdout_snippet"] = r["stdout"][:300].replace("\n", "\\n")
                if not r["parsed_ok"]:
                    if not r["stdout"] or not r["stdout"].strip():
                        rec["fail_reason"] = f"empty_stdout | status={r['sandbox_status']}"
                    else:
                        rec["fail_reason"] = (
                            f"unexpected_format | status={r['sandbox_status']} | "
                            f"stdout={r['stdout'][:100]}"
                        )
            elif task == "stdin":
                r = run_stdin(code, lang, gt, sandbox_selector)
                rec["answer_score"] = r["answer_score"]
                rec["pass_ratio"]   = r["pass_ratio"]
                rec["parsed_ok"]    = True

            records.append(rec)

    rdf = pd.DataFrame(records)

    # ═══════════════════════════════════════════════════════════════════
    #  报告
    # ═══════════════════════════════════════════════════════════════════
    total = len(rdf)
    with_answer = int(rdf["has_answer"].sum())
    with_code   = int(rdf["has_code"].sum())

    print(f"\n{'='*70}")
    print(f"  pass_ratio 解析可靠性报告")
    print(f"{'='*70}")
    print(f"\n总 rollout:       {total}")
    print(f"有 </think>:      {with_answer} ({with_answer/total:.1%})")
    print(f"有代码块:         {with_code} ({with_code/total:.1%})")

    # ── pytest 详情 ──
    pt = rdf[rdf["task"] == "pytest"]
    if len(pt) > 0:
        pt_code   = pt[pt["has_code"]]
        pt_parsed = int(pt_code["parsed_ok"].sum())
        pt_total  = len(pt_code)
        print(f"\n--- pytest ({len(pt)} rollouts, {pt_total} 有代码块) ---")

        if pt_total > 0:
            rate = pt_parsed / pt_total
            print(f"  解析成功: {pt_parsed}/{pt_total} = {rate:.1%}")

            # 按解析路径分类
            has_err_col = "n_error" in pt_code.columns
            n_normal = int(((pt_code["n_passed"].fillna(0) + pt_code["n_failed"].fillna(0)) > 0).sum()) if "n_passed" in pt_code.columns else 0
            n_error_only = int((pt_code["parsed_ok"] & (pt_code["n_passed"].fillna(0) + pt_code["n_failed"].fillna(0) == 0)).sum()) if has_err_col else 0
            print(f"    正常解析 (passed+failed > 0): {n_normal}")
            print(f"    error 分支 (仅 error):        {n_error_only}")

            n_fail = pt_total - pt_parsed
            if n_fail > 0:
                fails = pt_code[~pt_code["parsed_ok"]]
                n_empty = int(fails["fail_reason"].str.startswith("empty_stdout").sum())
                n_unexpected = int(fails["fail_reason"].str.startswith("unexpected_format").sum())
                print(f"  解析失败: {n_fail}")
                print(f"    stdout 为空 (sandbox 异常):   {n_empty}")
                print(f"    格式不符 (有输出但无法解析):  {n_unexpected}")
                print(f"\n  失败详情 (最多 20 条):")
                for _, f in fails.head(20).iterrows():
                    print(f"    [sample={f['sample']}, rollout={f['rollout']}] {f['fail_reason']}")

            # pass_ratio 分布
            parsed_vals = pt_code[pt_code["parsed_ok"]]["pass_ratio"]
            if len(parsed_vals) > 0:
                n_full = int((parsed_vals >= 1.0 - 1e-7).sum())
                n_part = int(((parsed_vals > 1e-7) & (parsed_vals < 1.0 - 1e-7)).sum())
                n_zero = int((parsed_vals <= 1e-7).sum())
                print(f"\n  pass_ratio 分布 (已解析 {len(parsed_vals)} 条):")
                print(f"    mean={parsed_vals.mean():.3f}  median={parsed_vals.median():.3f}")
                print(f"    全通过(=1.0):   {n_full}")
                print(f"    部分通过(0<x<1): {n_part}")
                print(f"    全失败(=0):      {n_zero}")

            # error 与 passed/failed 共存的情况
            if "n_error" in pt_code.columns and "n_passed" in pt_code.columns:
                mixed = pt_code[
                    (pt_code["n_error"].fillna(0) > 0) &
                    ((pt_code["n_passed"].fillna(0) + pt_code["n_failed"].fillna(0)) > 0)
                ]
                if len(mixed) > 0:
                    print(f"\n  注意: {len(mixed)} 条 rollout 同时有 error 和 passed/failed")
                    print(f"    pass_ratio 只计 passed/(passed+failed), error 不计入分母")

    # ── stdin 详情 ──
    st = rdf[rdf["task"] == "stdin"]
    if len(st) > 0:
        st_code = st[st["has_code"]]
        print(f"\n--- stdin ({len(st)} rollouts, {len(st_code)} 有代码块) ---")
        print(f"  stdin 逐 case 比较, 始终可解析")
        vals = st_code["pass_ratio"]
        if len(vals) > 0:
            n_full = int((vals >= 1.0 - 1e-7).sum())
            print(f"  pass_ratio: mean={vals.mean():.3f}, 全通过={n_full}/{len(vals)}")

    # ── 结论 ──
    all_code   = rdf[rdf["has_code"]]
    all_parsed = int(all_code["parsed_ok"].sum())
    all_total  = len(all_code)

    print(f"\n{'='*70}")
    if all_total > 0:
        overall_rate = all_parsed / all_total
        print(f"  总解析成功率: {all_parsed}/{all_total} = {overall_rate:.1%}")
        if len(pt) > 0:
            pt_code   = pt[pt["has_code"]]
            pt_parsed = int(pt_code["parsed_ok"].sum())
            pt_total  = len(pt_code)
            pt_rate   = pt_parsed / pt_total if pt_total > 0 else 0
            if pt_rate >= 1.0 - 1e-7:
                print(f"  pytest 解析率: {pt_parsed}/{pt_total} = 100%  --> 不需要 fallback")
            else:
                print(f"  pytest 解析率: {pt_parsed}/{pt_total} = {pt_rate:.1%}  --> 需要保留 fallback")
                print(f"  可能失败原因: sandbox 异常(stdout 为空) 或 pytest 输出格式不符预期")
    else:
        print(f"  所有 rollout 均未提取到代码块，无法测试解析")
    print(f"{'='*70}")

    rdf.to_csv(OUTPUT_PATH, index=False)
    print(f"\n详细结果 -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
