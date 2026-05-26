import os
import ast
import glob
import json
import math
import random
import pandas as pd

random.seed(42)

# ===========================================================================
# Configuration
# ===========================================================================
INPUT_PATH   = "/data/data/kodcode-hard"
OUTPUT_DIR   = "/data/code-complexity/dataset/kodcode-hard"
DATE         = "0415"
MODE         = "all"          # "all" = single file; "split" = train/test split
TEST_RATIO   = 0.01
MAX_TEST     = None           # Fixed test size; None = use TEST_RATIO
MAX_TRAIN    = None           # Cap train size; None = no cap
INSPECT_ONLY = False           # True = only print schema & samples, no conversion

# ===========================================================================
# Prompt template (ChatML format, pytest only — this dataset has no stdin tasks)
# ===========================================================================
SYSTEM_PROMPT = "You are a helpful assistant."

PYTEST_QUERY_TEMPLATE = (
    "You will be given a coding problem. "
    "Please read the problem carefully and write a correct Python solution. "
    "Your solution should be a Python module that can be imported "
    "(e.g., `from solution import function_name`). "
    "Focus on writing clean, efficient code with low complexity.\n\n"
    "{question}\n\n"
    "Write a Python solution as a module with importable functions. "
    "Please reason step by step, and put your final answer between ``` and ``` tags."
)

def build_chatml_prompt(system: str, user_query: str) -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user_query}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n"
    )

# ===========================================================================
# Validation
# ===========================================================================
def is_valid_pytest(test_str: str) -> bool:
    if not test_str or not test_str.strip():
        return False
    try:
        ast.parse(test_str)
        return True
    except SyntaxError:
        return False

# ===========================================================================
# Row conversion
# ===========================================================================
def convert_row(row, idx, split):
    """Convert one KodCode-Hard row -> training format. Returns (result, skip_reason)."""
    # Extract question from conversations (may be list, numpy array, or nested struct)
    conversations = row.get("conversations")
    if conversations is None:
        return None, "no_conversations"
    # Normalize to list of dicts
    if not isinstance(conversations, list):
        try:
            conversations = list(conversations)
        except Exception:
            return None, "no_conversations"

    question = None
    for turn in conversations:
        # turn may be dict, or a pandas/numpy struct — normalize
        if not isinstance(turn, dict):
            try:
                turn = dict(turn)
            except Exception:
                continue
        if turn.get("from") == "human":
            question = str(turn.get("value", "")).strip()
            break

    if not question:
        return None, "no_question"

    # Extract test code (already valid pytest)
    test_code = row.get("test_code")
    if not test_code or not isinstance(test_code, str):
        return None, "no_test_code"
    test_code = test_code.strip()

    if not is_valid_pytest(test_code):
        return None, "invalid_pytest"

    # Difficulty
    difficulty = str(row.get("gpt_difficulty", "")).strip()

    # Build prompt
    user_query = PYTEST_QUERY_TEMPLATE.format(question=question)
    full_prompt = build_chatml_prompt(SYSTEM_PROMPT, user_query)

    extra_info = {
        "index": idx,
        "split": split,
        "difficulty": difficulty,
        "dataset": "kodcode_hard_18k",
    }

    return {
        "data_source": "code_complexity",
        "prompt": [{"role": "user", "content": full_prompt}],
        "ability": "coding",
        "task": "pytest",
        "token_upper": 32768,
        "answer_token_origin": 0,
        "reward_model": {
            "style": "rule",
            "ground_truth": test_code,
        },
        "extra_info": extra_info,
    }, None

# ===========================================================================
# Deduplication
# ===========================================================================
def deduplicate_by_question(rows):
    seen = set()
    result = []
    for row in rows:
        key = row["prompt"][0]["content"][:500]
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result

# ===========================================================================
# Filename generation
# ===========================================================================
def make_filename(split, date, total_count, test_ratio=None):
    count_k = math.ceil(total_count / 1000)
    if split == "all":
        return f"kodcode-hard_all_{date}_{count_k}k.parquet"
    train_pct = round((1 - test_ratio) * 100)
    test_pct = round(test_ratio * 100)
    ratio_str = f"{train_pct:03d}" if split == "train" else f"{test_pct:03d}"
    return f"kodcode-hard_{split}_{date}_{count_k}k_{ratio_str}.parquet"

# ===========================================================================
# Main
# ===========================================================================
def load_local(path):
    """Load data from local path. Supports directory of parquet/jsonl, or single file."""
    if os.path.isdir(path):
        files = sorted(set(
            glob.glob(os.path.join(path, "*.parquet")) +
            glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True) +
            glob.glob(os.path.join(path, "*.jsonl")) +
            glob.glob(os.path.join(path, "**", "*.jsonl"), recursive=True) +
            glob.glob(os.path.join(path, "*.json")) +
            glob.glob(os.path.join(path, "**", "*.json"), recursive=True)
        ))
        if not files:
            raise FileNotFoundError(f"No parquet/jsonl/json files in {path}")
        print(f"Found {len(files)} file(s):")
        dfs = []
        for f in files:
            print(f"  {f}")
            if f.endswith(".parquet"):
                dfs.append(pd.read_parquet(f))
            else:
                dfs.append(pd.read_json(f, lines=f.endswith(".jsonl")))
        return pd.concat(dfs, ignore_index=True)
    else:
        print(f"Loading: {path}")
        if path.endswith(".parquet"):
            return pd.read_parquet(path)
        else:
            return pd.read_json(path, lines=path.endswith(".jsonl"))


def main():
    df = load_local(INPUT_PATH)
    print(f"\nTotal: {len(df)} rows")
    print(f"Columns: {list(df.columns)}")

    # === Inspect mode ===
    if INSPECT_ONLY:
        print("\n" + "=" * 70)
        print("  INSPECT MODE")
        print("=" * 70)
        for col in df.columns:
            print(f"  {col:30s} {str(df[col].dtype):15s} nulls={df[col].isna().sum()}")

        # Difficulty distribution
        if "gpt_difficulty" in df.columns:
            print(f"\n  gpt_difficulty distribution:\n{df['gpt_difficulty'].value_counts()}")

        # Show sample rows
        for i in range(min(3, len(df))):
            print(f"\n  --- Row {i} ---")
            for col in df.columns:
                val = str(df.iloc[i][col])
                print(f"    {col}: {val[:500]}{'...' if len(val) > 500 else ''}")
        return

    # === Convert ===
    print(f"\nMode: {MODE}")
    print("Converting...")
    converted = []
    skip = {}

    split_label = "all" if MODE == "all" else "train"
    for i, (_, row) in enumerate(df.iterrows()):
        if i > 0 and i % 5000 == 0:
            print(f"  {i}/{len(df)}, converted {len(converted)}")
        try:
            result, reason = convert_row(row.to_dict(), idx=i, split=split_label)
            if result is None:
                skip[reason] = skip.get(reason, 0) + 1
            else:
                converted.append(result)
        except Exception as e:
            skip["error"] = skip.get("error", 0) + 1
            if skip.get("error", 0) <= 5:
                print(f"  Error row {i}: {e}")

    print(f"\nConverted {len(converted)} / {len(df)}")
    print(f"Skipped: {skip}")

    # Difficulty distribution
    diff_counts = {}
    for row in converted:
        d = row["extra_info"]["difficulty"]
        diff_counts[d] = diff_counts.get(d, 0) + 1
    print(f"Difficulty distribution: {diff_counts}")

    # Deduplicate
    before = len(converted)
    converted = deduplicate_by_question(converted)
    print(f"After dedup: {len(converted)} (removed {before - len(converted)})")

    total_count = len(converted)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if MODE == "all":
        for i, row in enumerate(converted):
            row["extra_info"]["index"] = i
        fname = make_filename("all", DATE, total_count)
        out_path = os.path.join(OUTPUT_DIR, fname)
        pd.DataFrame(converted).to_parquet(out_path)
        print(f"\nSaved:\n  {out_path} ({total_count} rows)")

    else:
        random.shuffle(converted)
        if MAX_TEST is not None:
            n_test = min(MAX_TEST, len(converted))
        else:
            n_test = max(1, int(len(converted) * TEST_RATIO))
        test_data = converted[:n_test]
        train_data = converted[n_test:]
        if MAX_TRAIN and len(train_data) > MAX_TRAIN:
            train_data = train_data[:MAX_TRAIN]

        for i, row in enumerate(train_data):
            row["extra_info"]["split"] = "train"
            row["extra_info"]["index"] = i
        for i, row in enumerate(test_data):
            row["extra_info"]["split"] = "test"
            row["extra_info"]["index"] = i

        actual_ratio = n_test / total_count
        train_fname = make_filename("train", DATE, total_count, actual_ratio)
        test_fname = make_filename("test", DATE, total_count, actual_ratio)
        train_path = os.path.join(OUTPUT_DIR, train_fname)
        test_path = os.path.join(OUTPUT_DIR, test_fname)

        pd.DataFrame(train_data).to_parquet(train_path)
        pd.DataFrame(test_data).to_parquet(test_path)
        print(f"\nSaved:\n  {train_path} ({len(train_data)} rows)\n  {test_path} ({len(test_data)} rows)")

    # Quick verify
    print("\n--- Verification ---")
    verify_path = out_path if MODE == "all" else train_path
    vdf = pd.read_parquet(verify_path)
    print(f"Columns: {list(vdf.columns)}")

    r = vdf.iloc[0]
    print(f"\n[Sample]")
    print(f"  data_source: {r['data_source']}")
    print(f"  task: {r['task']}")
    print(f"  prompt[:200]: {r['prompt'][0]['content'][:200]}...")
    print(f"  ground_truth[:200]: {r['reward_model']['ground_truth'][:200]}...")
    print(f"  extra_info: {r['extra_info']}")

if __name__ == "__main__":
    main()
