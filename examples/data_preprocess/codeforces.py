import os
import json
import glob
import random
import numpy as np
import pandas as pd

random.seed(42)

# ===========================================================================
# Configuration (modify these before running)
# ===========================================================================
INPUT_DIR = "/data/data/codeforces"
OUTPUT_DIR = "/data/code-complexity/dataset/codeforces"
MAX_TRAIN = None        # None = no limit
MAX_TEST = None
TEST_RATIO = 0.05       # 5% for test
MIN_TEST_CASES = 2      # discard problems with fewer test cases
INSPECT_ONLY = False    # True = only print schema, skip conversion

# ===========================================================================
# Prompt template (ChatML format)
# rl_dataset.py:168 takes chat[0]['content'] directly, so content must
# already contain full ChatML tokens.
# ===========================================================================
SYSTEM_PROMPT = "You are a helpful assistant."

QUERY_TEMPLATE = (
    "You will be given a competitive programming problem. "
    "Please read the problem carefully and write a correct Python solution "
    "that reads input from stdin and prints output to stdout. "
    "Focus on writing clean, efficient code with low complexity.\n\n"
    "{problem}\n\n"
    "Write a Python solution that reads from stdin and prints to stdout. "
    "Please reason step by step, and put your final answer between ``` and ``` tags."
)

def build_chatml_prompt(system: str, user_query: str) -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user_query}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n"
    )

# ===========================================================================
# Test case parsing
# ===========================================================================
def parse_test_cases(tc_raw):
    """Parse test_cases into {"inputs": [...], "outputs": [...]}."""
    if tc_raw is None:
        return None
    if isinstance(tc_raw, np.ndarray):
        tc_raw = tc_raw.tolist()
    if isinstance(tc_raw, str):
        tc_raw = tc_raw.strip()
        if not tc_raw:
            return None
        try:
            tc_raw = json.loads(tc_raw)
        except json.JSONDecodeError:
            return None

    # dict format: {"inputs": [...], "outputs": [...]}
    if isinstance(tc_raw, dict):
        inputs = tc_raw.get("inputs") or tc_raw.get("input")
        outputs = tc_raw.get("outputs") or tc_raw.get("output")
        if inputs is not None and outputs is not None:
            if isinstance(inputs, str):
                inputs = [inputs]
            if isinstance(outputs, str):
                outputs = [outputs]
            if len(inputs) > 0 and len(inputs) == len(outputs):
                return {
                    "inputs": [str(x).strip() for x in inputs],
                    "outputs": [str(x).strip() for x in outputs],
                }

    # list format: [{"input": "...", "output": "..."}, ...]
    if isinstance(tc_raw, list) and len(tc_raw) > 0:
        inputs, outputs = [], []
        for item in tc_raw:
            if isinstance(item, dict):
                inp = item.get("input", item.get("inputs", ""))
                out = item.get("output", item.get("outputs", ""))
                inputs.append(str(inp).strip())
                outputs.append(str(out).strip())
        if inputs and len(inputs) == len(outputs):
            return {"inputs": inputs, "outputs": outputs}

    return None

# ===========================================================================
# Problem text builder (fallback when 'prompt' column is missing)
# ===========================================================================
def build_problem_text(row):
    parts = []
    name = row.get("name", "")
    if name:
        parts.append(f"Title: {name}")
    for field, label in [("problem-description", "Problem Description"),
                         ("input-specification", "Input"),
                         ("output-specification", "Output")]:
        val = row.get(field, "")
        if val and not isinstance(val, float):
            parts.append(f"\n{label}:\n{val}")
    # demo examples
    demo_in = row.get("demo-input")
    demo_out = row.get("demo-output")
    if demo_in is not None and demo_out is not None:
        if isinstance(demo_in, np.ndarray):
            demo_in = demo_in.tolist()
        if isinstance(demo_out, np.ndarray):
            demo_out = demo_out.tolist()
        if isinstance(demo_in, list) and isinstance(demo_out, list):
            parts.append("\nExamples:")
            for di, do in zip(demo_in, demo_out):
                parts.append(f"\nInput:\n{str(di).strip()}\nOutput:\n{str(do).strip()}")
    note = row.get("note", "")
    if note and str(note).strip() not in ("", "none", "None", "nan") and not isinstance(note, float):
        parts.append(f"\nNote:\n{note}")
    return "\n".join(parts) if parts else None

# ===========================================================================
# Row conversion
# ===========================================================================
def convert_row(row, idx, split):
    """Convert one raw row -> target training format. Returns (result, skip_reason)."""
    # filter: only accepted submissions
    verdict = str(row.get("verdict", "")).strip().upper()
    if verdict not in ("OK", "ACCEPTED", "AC"):
        return None, "not_accepted"

    # parse test cases
    tc = parse_test_cases(row.get("test_cases"))
    if tc is None:
        return None, "no_test_cases"
    if len(tc["inputs"]) < MIN_TEST_CASES:
        return None, "too_few_tests"

    # build problem text (prefer raw 'prompt' column)
    problem_text = row.get("prompt", "")
    if not problem_text or isinstance(problem_text, float) or str(problem_text).strip() == "":
        problem_text = build_problem_text(row)
    if not problem_text:
        return None, "no_problem_text"

    # build ChatML prompt
    user_query = QUERY_TEMPLATE.format(problem=problem_text)
    full_prompt = build_chatml_prompt(SYSTEM_PROMPT, user_query)

    extra_info = {
        "index": idx,
        "split": split,
        "contest_id": row.get("contestId"),
        "problem_index": row.get("index"),
        "problem_name": row.get("name"),
        "rating": row.get("rating"),
        "tags": row.get("tags") if not isinstance(row.get("tags"), np.ndarray) else row.get("tags").tolist(),
        "programming_language": row.get("programmingLanguage"),
    }

    return {
        "data_source": "code_complexity",
        "prompt": [{"role": "user", "content": full_prompt}],
        "ability": "coding",
        "task": "stdin",
        "token_upper": 32768,
        "answer_token_origin": 0,
        "reward_model": {
            "style": "rule",
            "ground_truth": json.dumps(tc),
        },
        "extra_info": extra_info,
    }, None

# ===========================================================================
# Deduplication
# ===========================================================================
def deduplicate_by_problem(rows):
    """Keep one row per unique problem (by prompt content prefix)."""
    seen = set()
    result = []
    for row in rows:
        key = row["prompt"][0]["content"][:500]
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result

# ===========================================================================
# Load & inspect
# ===========================================================================
def load_parquets(input_dir):
    """Auto-discover and load all parquet shards from input_dir."""
    patterns = [os.path.join(input_dir, "*.parquet"),
                os.path.join(input_dir, "**", "*.parquet")]
    files = sorted(set(f for pat in patterns for f in glob.glob(pat, recursive=True)))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {input_dir}")
    print(f"Loading {len(files)} parquet file(s):")
    for f in files:
        print(f"  {f}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

def inspect_dataset(df, n=2):
    print("=" * 70)
    print(f"  Shape: {df.shape}, Columns: {list(df.columns)}")
    print("=" * 70)
    for col in df.columns:
        print(f"  {col:30s} {str(df[col].dtype):15s} nulls={df[col].isna().sum()}")
    for i in range(min(n, len(df))):
        print(f"\n  --- Row {i} ---")
        for col in df.columns:
            val = str(df.iloc[i][col])
            print(f"    {col}: {val[:300]}{'...' if len(val) > 300 else ''}")

# ===========================================================================
# Main
# ===========================================================================
def main():
    df = load_parquets(INPUT_DIR)
    print(f"\nLoaded {len(df)} rows")

    if INSPECT_ONLY:
        inspect_dataset(df)
        return

    # convert
    print("Converting...")
    converted = []
    skip = {"not_accepted": 0, "no_test_cases": 0, "too_few_tests": 0,
            "no_problem_text": 0, "error": 0}

    for i, (_, row) in enumerate(df.iterrows()):
        if i > 0 and i % 10000 == 0:
            print(f"  {i}/{len(df)}, converted {len(converted)}")
        try:
            result, reason = convert_row(row.to_dict(), idx=i, split="train")
            if result is None:
                skip[reason] = skip.get(reason, 0) + 1
            else:
                converted.append(result)
        except Exception as e:
            skip["error"] += 1
            if skip["error"] <= 5:
                print(f"  Error row {i}: {e}")

    print(f"\nConverted {len(converted)} / {len(df)}")
    print(f"Skipped: {skip}")

    # deduplicate
    before = len(converted)
    converted = deduplicate_by_problem(converted)
    print(f"After dedup: {len(converted)} (removed {before - len(converted)})")

    # shuffle & split
    random.shuffle(converted)
    n_test = max(1, int(len(converted) * TEST_RATIO))
    test_data = converted[:n_test]
    train_data = converted[n_test:]
    if MAX_TRAIN and len(train_data) > MAX_TRAIN:
        train_data = train_data[:MAX_TRAIN]
    if MAX_TEST and len(test_data) > MAX_TEST:
        test_data = test_data[:MAX_TEST]

    # re-index
    for i, row in enumerate(train_data):
        row["extra_info"]["split"] = "train"
        row["extra_info"]["index"] = i
    for i, row in enumerate(test_data):
        row["extra_info"]["split"] = "test"
        row["extra_info"]["index"] = i
    print(f"\nFinal: {len(train_data)} train, {len(test_data)} test")

    # save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    train_path = os.path.join(OUTPUT_DIR, "codeforces_train.parquet")
    test_path = os.path.join(OUTPUT_DIR, "codeforces_test.parquet")
    pd.DataFrame(train_data).to_parquet(train_path)
    pd.DataFrame(test_data).to_parquet(test_path)
    print(f"\nSaved:\n  {train_path} ({len(train_data)} rows)\n  {test_path} ({len(test_data)} rows)")

    # quick verify
    print("\n--- Verification ---")
    vdf = pd.read_parquet(train_path)
    r = vdf.iloc[0]
    print(f"Columns: {list(vdf.columns)}")
    print(f"data_source: {r['data_source']}")
    print(f"prompt[0] role: {r['prompt'][0]['role']}")
    print(f"prompt content[:200]: {r['prompt'][0]['content'][:200]}...")
    gt = json.loads(r["reward_model"]["ground_truth"])
    print(f"ground_truth: {len(gt['inputs'])} test cases")
    print(f"extra_info: {r['extra_info']}")

if __name__ == "__main__":
    main()
