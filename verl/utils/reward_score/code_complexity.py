"""
Code Complexity Compression Scorer

score = format_score + answer_score + answer_score * complexity
- format_score: 0.0 if <think>...</think> tags valid, -1.0 otherwise (penalty)
- answer_score: 1.0 if all test cases pass, 0.0 otherwise (binary, logged only)
- pass_ratio: fraction of test cases passed (0~1, continuous)
- complexity: sigmoid-weighted combination of avg_cyclomatic, sloc, cognitive_complexity
- complexity is always computed when a code block is available
- partial pass gives complexity bonus proportional to pass_ratio
"""

import re
import ast
import time
import math
import json
import base64
import textwrap
from typing import Tuple, Optional

from sandbox_fusion import (set_endpoint, run_code, run_concurrent,
                            RunCodeRequest, RunCodeResponse, RunStatus)
from radon.complexity import cc_visit
from radon.raw import analyze as raw_analyze
from cognitive_complexity.api import get_cognitive_complexity

from verl.utils.logging_utils import LogCollector
from py_common.addressing.bili_selector import BiliSelector

# Sandbox load-balancing (correctness check only, same as sandbox.py)
_SANDBOX_APP_ADDRESS = "http://ai.llm.llm-sandbox"
_sandbox_selector = BiliSelector(_SANDBOX_APP_ADDRESS, {'loadbalancer': {'type': 'random'}})

# Complexity sigmoid thresholds: transition zone where reward goes from ~0.95 to ~0.05
# Calibrated on kodcode solvable samples (5.2k filtered, Qwen3-8B base rollouts)
CC_LOW, CC_HIGH = 2.0, 8.0      # avg cyclomatic complexity (lower is better)
LOC_LOW, LOC_HIGH = 5, 25       # source lines of code (lower is better)
COG_LOW, COG_HIGH = 2.0, 12.0   # cognitive complexity (lower is better)
CODE_LEN_LOW, CODE_LEN_HIGH = 150, 600  # extracted code char count (lower is better)

# Complexity composite weights
CC_WEIGHT = 0.2
LOC_WEIGHT = 0.3
COG_WEIGHT = 0.5



# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def extract_code_blocks(text):
    """Extract ```lang\n...\n``` code blocks from text."""
    if not text:
        return []
    matches = re.findall(r"```(\w+)?\n(.*?)\n```", text, re.DOTALL)
    return [{"language": (lang.strip() if lang else "python"),
             "code": f"\n{code.strip()}\n"} for lang, code in matches]


def extract_answer(completion: str) -> Tuple[Optional[str], str]:
    """Split completion at </think>, return (answer_text, full_str)."""
    parts = completion.split("</think>")
    if len(parts) <= 1:
        return None, completion
    return parts[1], completion


def validate_response_structure(processed_str: str, logger: LogCollector) -> bool:
    """Check <think>...</think> tag presence, count, and order."""
    logger.log("\n[Structure Validation]")
    valid = True

    for tag_str, expected in [('<think>', 1), ('</think>', 1)]:
        count = processed_str.count(tag_str)
        logger.log(f"  {tag_str}: count={count}")
        if count != expected:
            logger.log(f"  [Error] {tag_str} appears {count} times (expected {expected})")
            valid = False

    start_pos = processed_str.find('<think>')
    end_pos = processed_str.find('</think>')
    if start_pos >= end_pos:
        logger.log("  [Error] Incorrect tag order: Expected <think>...</think>")
        valid = False
    else:
        logger.log("  Tag sequence validation passed")

    return valid


def _count_think_and_answer_tokens(extra_info: dict) -> Tuple[int, int]:
    """Count think tokens and answer tokens via exact token id search (reuses long2short logic)."""
    from verl.utils.reward_score.long2short import cal_think_token_count, cal_answer_token_count

    response_id = extra_info.get("response_id")
    if response_id is None:
        return 0, 0

    try:
        think_token_count = cal_think_token_count(response_id, extra_info)
        answer_token_count = cal_answer_token_count(response_id, extra_info)
    except Exception:
        think_token_count = 0
        answer_token_count = len(response_id)

    return think_token_count, answer_token_count


def check_stdout(result: RunCodeResponse, expected: str, logger: LogCollector, tol=1e-9):
    """Compare sandbox stdout against expected output. Returns 1/0/-1(error)."""
    if result.status != RunStatus.Success:
        logger.log(f"  Predicted: {result}")
        return -1
    ret_str = result.run_result.stdout
    logger.log(f"  Predicted: {ret_str}")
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
# Complexity (local radon, no sandbox)
# ---------------------------------------------------------------------------
def _compute_cognitive_complexity(code: str) -> int:
    """Compute total cognitive complexity across all functions, or for top-level code."""
    tree = ast.parse(code)
    funcs = [node for node in ast.walk(tree)
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if funcs:
        return sum(get_cognitive_complexity(f) for f in funcs)
    # No function definitions: wrap top-level code in a dummy function
    indented = textwrap.indent(code, "    ")
    wrapped_tree = ast.parse(f"def _main():\n{indented}")
    return get_cognitive_complexity(wrapped_tree.body[0])


def compute_complexity_local(code: str, language: str, logger: LogCollector) -> dict:
    """Compute complexity metrics locally. Only supports Python."""
    if language.lower() not in ("python", "py", "python3"):
        logger.log(f"  [Complexity] Skipping: language '{language}' not Python")
        return {"success": False}
    try:
        cc_results = cc_visit(code)
        if cc_results:
            avg_cc = sum(b.complexity for b in cc_results) / len(cc_results)
            max_cc = max(b.complexity for b in cc_results)
        else:
            avg_cc, max_cc = 1.0, 1.0
        sloc = raw_analyze(code).sloc
        cog = _compute_cognitive_complexity(code)
        metrics = {"avg_cyclomatic": round(avg_cc, 2), "max_cyclomatic": round(max_cc, 2),
                   "sloc": sloc, "cognitive_complexity": cog, "success": True}
        logger.log(f"  [Complexity] {metrics}")
        return metrics
    except Exception as e:
        logger.log(f"  [Complexity] Exception: {e}")
        return {"success": False}


def _sigmoid_decay(value, low, high):
    """~0.95 at low, ~0.05 at high, always non-zero gradient."""
    k = 6.0 / (high - low)
    return 1.0 / (1.0 + math.exp(k * (value - (low + high) / 2.0)))


def _linear_threshold_reward(value, threshold, upper):
    if value <= threshold:
        return 1.0
    if upper <= threshold or value >= upper:
        return 0.0
    return (upper - value) / (upper - threshold)


def complexity_to_reward(avg_cc: float, sloc: int, cog: int) -> float:
    return (CC_WEIGHT * _sigmoid_decay(avg_cc, CC_LOW, CC_HIGH) +
            LOC_WEIGHT * _sigmoid_decay(sloc, LOC_LOW, LOC_HIGH) +
            COG_WEIGHT * _sigmoid_decay(cog, COG_LOW, COG_HIGH))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def compute_score(completion, test_cases_str, extra_info):
    try:
        return _compute_score_inner(completion, test_cases_str, extra_info)
    except Exception as e:
        print(f"[CODE_COMPLEXITY] Error: {e}\n  completion: {completion[:200]}")
        return {"score": 0.0, "extra_info": _default_extra_info()}, ""


def _default_extra_info():
    return {"answer_score": 0.0, "pass_ratio": 0.0, "format_score": 0.0, "length_score": 0.0,
            "rm_response": "",
            "think_length_success": True, "answer_length_success": True,
            "think_token_count": 0, "answer_token_count": 0,
            "avg_cyclomatic": float('nan'), "max_cyclomatic": float('nan'),
            "sloc": float('nan'), "cognitive_complexity": float('nan'),
            "complexity": 0.0, "cc_reward": 0.0, "sloc_reward": 0.0, "cog_reward": 0.0,
            "code_len": 0, "code_len_reward": 0.0}


def _compute_score_inner(completion, test_cases_str, extra_info):
    node = _sandbox_selector.select()
    set_endpoint(f"http://{node.ip}:{node.port}")
    tic = time.time()

    logger = LogCollector(prefix="CODE_COMPLEXITY")
    logger.clear()
    logger.log("=" * 80)
    logger.log(" Code Complexity Scoring ".center(80, "="))

    task_id = extra_info.get("question_id") or extra_info.get("task_id") or extra_info.get("index", "?")
    task_type = extra_info.get("task", "?")
    logger.log(f"\n[Task] id={task_id}, type={task_type}")
    thresholds_preview = extra_info.get("complexity_thresholds")
    if thresholds_preview:
        logger.log(f"[Thresholds] cc<={thresholds_preview.get('cyclomatic_complexity')}(upper={thresholds_preview.get('cyclomatic_complexity_upper')}), "
                   f"sloc<={thresholds_preview.get('source_lines_of_code')}(upper={thresholds_preview.get('source_lines_of_code_upper')}), "
                   f"cog<={thresholds_preview.get('cognitive_complexity')}(upper={thresholds_preview.get('cognitive_complexity_upper')})")

    # 1. Prepend <think> tag (matches how sandbox.py handles it)
    if int(extra_info.get("token_upper", 32768)) == 0:
        completion = "<think>\n\n</think>\n\n" + completion
    else:
        completion = "<think>\n" + completion

    # 2. Extract answer after </think>
    answer_text, processed_str = extract_answer(completion)
    logger.log(f"\n[Response]\n{processed_str[:2000]}...")
    logger.log(f"\n[Answer]\n{answer_text[:2000] if answer_text else 'None'}...")

    # 2.5 Format validation (same logic as sandbox.py)
    format_correct = validate_response_structure(processed_str, logger)
    format_score = 0.0 if format_correct else -1.0
    logger.log(f"  Format validation: {'PASS' if format_correct else 'FAIL'} (score={format_score})")

    # 3. Extract code blocks; penalise if format is OK but code block is missing/truncated
    code_blocks = extract_code_blocks(answer_text)
    has_code = bool(code_blocks and code_blocks[-1]['code'].strip())
    if format_correct and not has_code:
        format_score = -1.0
        logger.log("  [Penalty] Format OK but no complete code block (likely truncated)")

    answer_score = 0.0
    pass_ratio = 0.0
    complexity = 0.0
    avg_cc, max_cc, sloc, cog = float('nan'), float('nan'), float('nan'), float('nan')
    cc_reward, sloc_reward, cog_reward = 0.0, 0.0, 0.0
    code_len = 0
    code_len_reward = 0.0

    # 4. Complexity (local, always computed when code available — even if format fails)
    if has_code:
        solution_code = code_blocks[-1]['code']
        language = code_blocks[-1]['language']

        logger.log(f"\n[Extracted Code] (block {len(code_blocks)}/{len(code_blocks)}, lang={language})\n{solution_code}")

        logger.log(f"\n[Complexity]")
        metrics = compute_complexity_local(solution_code, language, logger)
        if metrics.get("success"):
            avg_cc = metrics["avg_cyclomatic"]
            max_cc = metrics["max_cyclomatic"]
            sloc = metrics["sloc"]
            cog = metrics["cognitive_complexity"]

            thresholds = extra_info.get("complexity_thresholds")
            if thresholds:
                cc_thresh = thresholds["cyclomatic_complexity"]
                sloc_thresh = thresholds["source_lines_of_code"]
                cog_thresh = thresholds["cognitive_complexity"]
                cc_upper = thresholds.get("cyclomatic_complexity_upper")
                sloc_upper = thresholds.get("source_lines_of_code_upper")
                cog_upper = thresholds.get("cognitive_complexity_upper")
                reward_mode = thresholds.get("reward_mode", "binary")
                if reward_mode == "sigmoid" and cc_upper is not None:
                    cc_reward = _sigmoid_decay(avg_cc, cc_thresh, cc_upper)
                    sloc_reward = _sigmoid_decay(sloc, sloc_thresh, sloc_upper)
                    cog_reward = _sigmoid_decay(cog, cog_thresh, cog_upper)
                else:
                    cc_reward = 1.0 if avg_cc <= cc_thresh else 0.0
                    sloc_reward = 1.0 if sloc <= sloc_thresh else 0.0
                    cog_reward = 1.0 if cog <= cog_thresh else 0.0
                logger.log(f"  [{reward_mode}] cc<={cc_thresh}(upper={cc_upper}):{cc_reward:.2f}, "
                           f"sloc<={sloc_thresh}(upper={sloc_upper}):{sloc_reward:.2f}, "
                           f"cog<={cog_thresh}(upper={cog_upper}):{cog_reward:.2f}")
            else:
                anchors = extra_info.get("sigmoid_anchors") if extra_info else None
                _cc_lo = anchors["cc_low"] if anchors else CC_LOW
                _cc_hi = anchors["cc_high"] if anchors else CC_HIGH
                _sloc_lo = anchors["sloc_low"] if anchors else LOC_LOW
                _sloc_hi = anchors["sloc_high"] if anchors else LOC_HIGH
                _cog_lo = anchors["cog_low"] if anchors else COG_LOW
                _cog_hi = anchors["cog_high"] if anchors else COG_HIGH
                cc_reward = _sigmoid_decay(avg_cc, _cc_lo, _cc_hi)
                sloc_reward = _sigmoid_decay(sloc, _sloc_lo, _sloc_hi)
                cog_reward = _sigmoid_decay(cog, _cog_lo, _cog_hi)
            complexity = CC_WEIGHT * cc_reward + LOC_WEIGHT * sloc_reward + COG_WEIGHT * cog_reward

        # Code length reward (always computed when code available)
        code_len = len(solution_code)
        anchors = extra_info.get("sigmoid_anchors") if extra_info else None
        _cl_lo = anchors["code_len_low"] if anchors and "code_len_low" in anchors else CODE_LEN_LOW
        _cl_hi = anchors["code_len_high"] if anchors and "code_len_high" in anchors else CODE_LEN_HIGH
        code_len_reward = _sigmoid_decay(code_len, _cl_lo, _cl_hi)
        logger.log(f"  code_len={code_len}, code_len_reward={code_len_reward:.4f} (anchors={_cl_lo},{_cl_hi})")
    else:
        logger.log("\n[Skipped] No code block found")

    # 5. Correctness: run in sandbox (skip if format failed or no code)
    if not format_correct:
        logger.log("\n[Correctness Skipped] Format validation failed")
    elif not has_code:
        logger.log("\n[Correctness Skipped] No code block")
    elif extra_info.get("task") == "stdin":
        test_cases = json.loads(test_cases_str)
        results = run_concurrent(run_code, args=[
            [RunCodeRequest(code=solution_code, language=language, stdin=inp)]
            for inp in test_cases["inputs"]
        ])
        logger.log(f"\n[Correctness]")
        scores = []
        for result, gt, inp in zip(results, test_cases["outputs"], test_cases["inputs"]):
            logger.log("  Input: {}".format(inp.replace('\n', '\\n')))
            logger.log(f"  Expected: {gt}")
            s = check_stdout(result, gt, logger)
            if s == -1:
                scores = [0.0]
                break
            scores.append(s)
        n_cases = len(test_cases["inputs"])
        pass_ratio = sum(scores) / n_cases if n_cases > 0 else 0.0
        answer_score = 1.0 if abs(pass_ratio - 1.0) < 1e-7 else 0.0

    elif extra_info.get("task") == "pytest":
        b64_solution = base64.b64encode(solution_code.encode('utf-8')).decode('utf-8')
        b64_tests = base64.b64encode(test_cases_str.encode('utf-8') if isinstance(test_cases_str, str) else test_cases_str).decode('utf-8')
        logger.log(f"\n[Correctness]")
        result = run_code(RunCodeRequest(
            code="pytest test_code.py --tb=no -q", language='bash',
            files={'solution.py': b64_solution, 'test_code.py': b64_tests}
        ), max_attempts=10)
        answer_score = 1.0 if result.status == RunStatus.Success else 0.0
        # Parse pytest summary to get pass_ratio (e.g. "3 passed, 2 failed")
        pass_ratio = answer_score
        _n_passed, _n_failed, _n_error, _total_tests = 0, 0, 0, 0
        if result.run_result and result.run_result.stdout:
            _m = re.search(r'(\d+)\s+passed', result.run_result.stdout)
            _n_passed = int(_m.group(1)) if _m else 0
            _m = re.search(r'(\d+)\s+failed', result.run_result.stdout)
            _n_failed = int(_m.group(1)) if _m else 0
            _m = re.search(r'(\d+)\s+error', result.run_result.stdout)
            _n_error = int(_m.group(1)) if _m else 0
            _total_tests = _n_passed + _n_failed
            if _total_tests > 0:
                pass_ratio = _n_passed / _total_tests
            elif _n_error > 0:
                # Solution syntax/import error: all tests errored, none passed
                pass_ratio = 0.0
        logger.log(f"  pytest: {'PASS' if answer_score else 'FAIL'}, {_n_passed}/{_total_tests} passed, {_n_error} errors, pass_ratio={pass_ratio:.2f}")

    # 6. Token length metrics
    think_token_count, answer_token_count = _count_think_and_answer_tokens(extra_info)

    # 7. Final score: format_score + answer_score + answer_score * complexity
    total = format_score + answer_score + answer_score * complexity
    logger.log(f"\n[Score] format={format_score}, answer={answer_score}, pass_ratio={pass_ratio:.4f}, complexity={complexity:.4f}, total={total:.4f}")
    logger.log(f"  avg_cc={avg_cc}, max_cc={max_cc}, sloc={sloc}, cog={cog}")
    logger.log(f"  think_tokens={think_token_count}, answer_tokens={answer_token_count}")

    _sandbox_selector.report(node, time.time() - tic, True)

    return {
        "score": total,
        "extra_info": {
            # PrimeRewardManager contract fields
            "answer_score": answer_score,
            "pass_ratio": pass_ratio,
            "format_score": format_score,
            "length_score": 0.0,
            "rm_response": "",
            "think_length_success": True,
            "answer_length_success": True,
            "think_token_count": think_token_count,
            "answer_token_count": answer_token_count,
            # Complexity raw values
            "avg_cyclomatic": avg_cc,
            "max_cyclomatic": max_cc,
            "sloc": sloc,
            "cognitive_complexity": cog,
            # Complexity rewards (sigmoid-transformed, 0~1, higher=simpler)
            "complexity": round(complexity, 4),
            "cc_reward": round(cc_reward, 4),
            "sloc_reward": round(sloc_reward, 4),
            "cog_reward": round(cog_reward, 4),
            # Code length
            "code_len": code_len,
            "code_len_reward": round(code_len_reward, 4),
        }
    }, logger.get_logs()
