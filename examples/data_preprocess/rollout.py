import os
import sys
import json
import base64
import tempfile
import numpy as np
import pandas as pd
from tqdm import tqdm

# ===========================================================================
# Configuration
# ===========================================================================
INPUT_PATH   = os.environ["INPUT_PATH"]
OUTPUT_PATH  = os.environ["OUTPUT_PATH"]
VERL_ROOT    = "/workspace/verl"
MODEL_PATH   = os.environ["MODEL_PATH"]
N_ROLLOUTS   = 8
TEMPERATURE  = 0.85
TOP_P        = 1.0
MAX_TOKENS   = 20480
BATCH_SIZE   = 64
TP_SIZE      = 8
GPU_MEM_UTIL = 0.9

# ===========================================================================
# Import verl utilities
# ===========================================================================
if VERL_ROOT not in sys.path:
    sys.path.insert(0, VERL_ROOT)

from verl.utils.reward_score.code_complexity import (
    extract_answer, extract_code_blocks, compute_complexity_local,
    check_stdout, _sandbox_selector,
)
from verl.utils.logging_utils import LogCollector
from sandbox_fusion import set_endpoint, run_code, run_concurrent, RunCodeRequest, RunStatus

def compute_answer_score(solution_code, language, task, ground_truth):
    """Run code against test cases via sandbox. Returns score in [0, 1]."""
    node = _sandbox_selector.select()
    set_endpoint(f"http://{node.ip}:{node.port}")
    logger = LogCollector()

    try:
        if task == "stdin":
            test_cases = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
            results = run_concurrent(run_code, args=[
                [RunCodeRequest(code=solution_code, language=language, stdin=inp)]
                for inp in test_cases["inputs"]
            ])
            n_total = len(test_cases["inputs"])
            n_pass = 0
            for result, gt in zip(results, test_cases["outputs"]):
                s = check_stdout(result, gt, logger)
                if s == -1:
                    return 0.0
                n_pass += s
            return n_pass / n_total if n_total > 0 else 0.0

        elif task == "pytest":
            b64_solution = base64.b64encode(solution_code.encode('utf-8')).decode('utf-8')
            gt_bytes = ground_truth.encode('utf-8') if isinstance(ground_truth, str) else ground_truth
            b64_tests = base64.b64encode(gt_bytes).decode('utf-8')
            result = run_code(RunCodeRequest(
                code="pytest test_code.py", language='bash',
                files={'solution.py': b64_solution, 'test_code.py': b64_tests}
            ), max_attempts=10)
            return 1.0 if result.status == RunStatus.Success else 0.0

    except Exception as e:
        print(f"  [sandbox error] {e}")
    return 0.0

def process_rollout(text, task, ground_truth):
    """Process one rollout → dict with complexity, correctness, and extraction info."""
    nan = float("nan")
    empty = {
        "rollout_text": text,
        "extracted_code": nan, "n_code_blocks": 0,
        "extracted_block_index": nan, "extracted_language": nan,
        "cc": None, "sloc": None, "cog": None, "score": None,
    }

    answer, _ = extract_answer("<think>\n" + text)
    if answer is None:
        return empty

    blocks = extract_code_blocks(answer)
    if not blocks or not blocks[-1]["code"].strip():
        empty["n_code_blocks"] = len(blocks) if blocks else 0
        return empty

    code = blocks[-1]["code"]
    lang = blocks[-1]["language"]
    block_idx = len(blocks) - 1

    # Complexity (local, no sandbox)
    m = compute_complexity_local(code, lang, LogCollector())
    cc   = m["avg_cyclomatic"] if m.get("success") else None
    sloc_val = m["sloc"] if m.get("success") else None
    cog  = m["cognitive_complexity"] if m.get("success") else None

    # Correctness (remote sandbox)
    score = compute_answer_score(code, lang, task, ground_truth)

    return {
        "rollout_text": text,
        "extracted_code": code,
        "n_code_blocks": len(blocks),
        "extracted_block_index": block_idx,
        "extracted_language": lang,
        "cc": cc, "sloc": sloc_val, "cog": cog, "score": score,
    }

def save_parquet_atomic(df, path):
    fd, tmp = tempfile.mkstemp(suffix=".parquet", dir=os.path.dirname(path))
    os.close(fd)
    try:
        df.to_parquet(tmp)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

def get_pending_indices(df):
    if "cyclomatic_complexity" not in df.columns:
        return list(df.index)
    return [i for i in df.index if df.at[i, "cyclomatic_complexity"] is None]

def non_none(vals):
    return [v for v in vals if v is not None]

def print_summary(df):
    annotated = df[df["cyclomatic_complexity"].apply(lambda x: x is not None and any(v is not None for v in x))]
    n = len(annotated)
    if n == 0:
        print("No annotated samples.")
        return
    print(f"\n{'='*70}")
    print(f" Summary ({n} annotated samples, {N_ROLLOUTS} rollouts each)")
    print(f"{'='*70}")
    for col, label in [("cyclomatic_complexity", "Cyclomatic"),
                       ("source_lines_of_code", "SLOC"),
                       ("cognitive_complexity", "Cognitive")]:
        sample_medians, sample_means, sample_stds = [], [], []
        for v in annotated[col]:
            valid = non_none(v)
            if valid:
                sample_medians.append(float(np.median(valid)))
                sample_means.append(float(np.mean(valid)))
                if len(valid) >= 2:
                    sample_stds.append(float(np.std(valid)))
        print(f"\n  [{label}]")
        if sample_medians:
            print(f"    per-sample median : p25={np.percentile(sample_medians, 25):.1f}, "
                  f"p50={np.median(sample_medians):.1f}, "
                  f"p75={np.percentile(sample_medians, 75):.1f}, "
                  f"mean={np.mean(sample_medians):.1f}")
            print(f"    per-sample mean   : p25={np.percentile(sample_means, 25):.1f}, "
                  f"p50={np.median(sample_means):.1f}, "
                  f"p75={np.percentile(sample_means, 75):.1f}, "
                  f"mean={np.mean(sample_means):.1f}")
        if sample_stds:
            print(f"    per-sample std    : p25={np.percentile(sample_stds, 25):.2f}, "
                  f"p50={np.median(sample_stds):.2f}, "
                  f"p75={np.percentile(sample_stds, 75):.2f}, "
                  f"mean={np.mean(sample_stds):.2f}")
    print(f"\n  [Answer Score]")
    all_scores = []
    for scores in annotated["answer_score"]:
        all_scores.extend(non_none(scores))
    if all_scores:
        print(f"    mean score        : {np.mean(all_scores):.3f}")
        print(f"    full pass rate    : {sum(1 for s in all_scores if s >= 1.0) / len(all_scores):.1%} "
              f"(all test cases passed)")
        print(f"    any pass rate     : {sum(1 for s in all_scores if s > 0.0) / len(all_scores):.1%} "
              f"(at least one test case passed)")
    per_sample_pass = sum(1 for scores in annotated["answer_score"]
                         if any(s >= 1.0 for s in non_none(scores))) / n
    print(f"    sample solvable   : {per_sample_pass:.1%} (>= 1 rollout fully correct)")
    print(f"{'='*70}")

def main():
    print(f"Loading {INPUT_PATH}")
    df = pd.read_parquet(INPUT_PATH)
    print(f"Total samples: {len(df)}")

    if os.path.exists(OUTPUT_PATH):
        print(f"Resuming from {OUTPUT_PATH}")
        df = pd.read_parquet(OUTPUT_PATH)

    for col in ("rollout_text", "extracted_code", "n_code_blocks",
                "extracted_block_index", "extracted_language",
                "cyclomatic_complexity", "source_lines_of_code",
                "cognitive_complexity", "answer_score"):
        if col not in df.columns:
            df[col] = None

    pending = get_pending_indices(df)
    print(f"Pending: {len(pending)}")
    if not pending:
        print("Nothing to do.")
        return

    from vllm import LLM, SamplingParams

    print(f"Loading {MODEL_PATH} (tp={TP_SIZE})")
    llm = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=TP_SIZE,
        gpu_memory_utilization=GPU_MEM_UTIL,
        trust_remote_code=True,
    )
    params = SamplingParams(
        n=N_ROLLOUTS, temperature=TEMPERATURE,
        top_p=TOP_P, max_tokens=MAX_TOKENS,
    )

    n_batches = (len(pending) + BATCH_SIZE - 1) // BATCH_SIZE
    pbar = tqdm(total=len(pending), desc="Rollout", unit="sample")
    for b in range(n_batches):
        batch_idx = pending[b * BATCH_SIZE : (b + 1) * BATCH_SIZE]

        prompts = []
        for idx in batch_idx:
            p = df.at[idx, "prompt"]
            prompts.append(p[0]["content"] if isinstance(p, list) else str(p))

        outputs = llm.generate(prompts, params)

        for idx, output in zip(batch_idx, outputs):
            task = df.at[idx, "task"]
            rm = df.at[idx, "reward_model"]
            ground_truth = rm["ground_truth"] if isinstance(rm, dict) else ""

            rollout_text_list, extracted_code_list = [], []
            n_blocks_list, block_idx_list, lang_list = [], [], []
            cc_list, sloc_list, cog_list, score_list = [], [], [], []

            for c in output.outputs:
                r = process_rollout(c.text, task, ground_truth)
                rollout_text_list.append(r["rollout_text"])
                extracted_code_list.append(r["extracted_code"])
                n_blocks_list.append(r["n_code_blocks"])
                block_idx_list.append(r["extracted_block_index"])
                lang_list.append(r["extracted_language"])
                cc_list.append(r["cc"])
                sloc_list.append(r["sloc"])
                cog_list.append(r["cog"])
                score_list.append(r["score"])

            df.at[idx, "rollout_text"] = rollout_text_list
            df.at[idx, "extracted_code"] = extracted_code_list
            df.at[idx, "n_code_blocks"] = n_blocks_list
            df.at[idx, "extracted_block_index"] = block_idx_list
            df.at[idx, "extracted_language"] = lang_list
            df.at[idx, "cyclomatic_complexity"] = cc_list
            df.at[idx, "source_lines_of_code"] = sloc_list
            df.at[idx, "cognitive_complexity"] = cog_list
            df.at[idx, "answer_score"] = score_list

        save_parquet_atomic(df, OUTPUT_PATH)
        pbar.update(len(batch_idx))

    pbar.close()
    print(f"\nDone. {len(pending)} samples annotated → {OUTPUT_PATH}")
    print_summary(df)

if __name__ == "__main__":
    main()
