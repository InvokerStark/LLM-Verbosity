import os
import ast
import json
import glob
import math
import random
import pandas as pd

random.seed(42)

# ===========================================================================
# Configuration
# ===========================================================================
INPUT_DIR = "/data/data/kodcode-v1"
OUTPUT_DIR = "/data/code-complexity/dataset/kodcode"
DATE = "0414"                       # Date tag for output filename
MODE = "all"                        # "split" = train/test split; "all" = single file, no shuffle
TEST_RATIO = 0.01                   # Test set ratio when MODE=split
MAX_TEST = None                     # Fixed test size (overrides TEST_RATIO); None = use TEST_RATIO
MAX_TRAIN = None                    # Cap train size; None = no cap
SKIP_EASY = False                   # True = filter out easy problems
MIN_GPT_PASS = None                 # Min gpt_pass_percentage threshold; None = no filtering
SKIP_USE_WITH_CAUTION = True
INSPECT_ONLY = False

# ===========================================================================
# Prompt templates (ChatML format)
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

STDIN_QUERY_TEMPLATE = (
    "You will be given a competitive programming problem. "
    "Please read the problem carefully and write a correct Python solution "
    "that reads input from stdin and prints output to stdout. "
    "Focus on writing clean, efficient code with low complexity.\n\n"
    "{question}\n\n"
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
# Test validation
# ===========================================================================
def is_valid_pytest(test_str: str) -> bool:
    if not test_str or not test_str.strip():
        return False
    try:
        ast.parse(test_str)
        return True
    except SyntaxError:
        return False

def parse_stdin_tests(test_raw) -> dict:
    if test_raw is None:
        return None
    if isinstance(test_raw, str):
        test_raw = test_raw.strip()
        if not test_raw:
            return None
        try:
            test_raw = json.loads(test_raw)
        except json.JSONDecodeError:
            try:
                test_raw = ast.literal_eval(test_raw)
            except (ValueError, SyntaxError):
                return None

    if not isinstance(test_raw, dict):
        return None

    inputs = test_raw.get("stdin") or test_raw.get("inputs") or test_raw.get("input")
    outputs = test_raw.get("stdout") or test_raw.get("outputs") or test_raw.get("output")

    if inputs is None or outputs is None:
        return None
    if isinstance(inputs, str):
        inputs = [inputs]
    if isinstance(outputs, str):
        outputs = [outputs]
    if len(inputs) == 0 or len(inputs) != len(outputs):
        return None

    return {
        "inputs": [str(x).strip() for x in inputs],
        "outputs": [str(x).strip() for x in outputs],
    }

# ===========================================================================
# Row conversion
# ===========================================================================
def convert_row(row, idx, split, min_gpt_pass=None, skip_easy=False):
    """Convert one raw KodCode row -> training format. Returns (result, skip_reason)."""
    style = str(row.get("style", "")).strip()
    question = str(row.get("question", "")).strip()
    test_raw = row.get("test")
    question_id = str(row.get("question_id", ""))
    gpt_pass_pct = row.get("gpt_pass_percentage", 0.0)
    gpt_difficulty = str(row.get("gpt_difficulty", ""))

    # Filter: non-empty filter_reason (error data)
    filter_reason = str(row.get("filter_reason", "")).strip()
    if filter_reason:
        return None, "has_filter_reason"

    # Filter: no question
    if not question:
        return None, "no_question"

    # Filter: quality threshold (None = no filtering)
    if min_gpt_pass is not None and gpt_pass_pct <= min_gpt_pass:
        return None, "low_quality"

    # Filter: skip easy problems
    if skip_easy and gpt_difficulty.lower() == "easy":
        return None, "easy_problem"

    if style in ("instruct", "complete"):
        test_str = str(test_raw).strip() if test_raw is not None else ""
        if not is_valid_pytest(test_str):
            return None, "invalid_pytest"

        user_query = PYTEST_QUERY_TEMPLATE.format(question=question)
        full_prompt = build_chatml_prompt(SYSTEM_PROMPT, user_query)
        ground_truth = test_str
        task = "pytest"

    elif style == "online_judge":
        tc = parse_stdin_tests(test_raw)
        if tc is None:
            return None, "invalid_stdin_tests"
        if len(tc["inputs"]) < 2:
            return None, "too_few_tests"

        user_query = STDIN_QUERY_TEMPLATE.format(question=question)
        full_prompt = build_chatml_prompt(SYSTEM_PROMPT, user_query)
        ground_truth = json.dumps(tc)
        task = "stdin"

    else:
        return None, f"unknown_style_{style}"

    extra_info = {
        "index": idx,
        "split": split,
        "style": style,
        "question_id": question_id,
        "gpt_pass_percentage": float(gpt_pass_pct) if gpt_pass_pct is not None else None,
        "gpt_difficulty": gpt_difficulty,
    }

    return {
        "data_source": "code_complexity",
        "prompt": [{"role": "user", "content": full_prompt}],
        "ability": "coding",
        "task": task,
        "token_upper": 32768,
        "answer_token_origin": 0,
        "reward_model": {
            "style": "rule",
            "ground_truth": ground_truth,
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
# Load & inspect
# ===========================================================================
def load_parquets(input_dir, skip_use_with_caution=True):
    patterns = [os.path.join(input_dir, "*.parquet"),
                os.path.join(input_dir, "**", "*.parquet")]
    files = sorted(set(f for pat in patterns for f in glob.glob(pat, recursive=True)))

    if skip_use_with_caution:
        files = [f for f in files if "use_with_caution" not in os.path.basename(f)]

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
    if "style" in df.columns:
        print(f"\n  style distribution:\n{df['style'].value_counts()}")
    for i in range(min(n, len(df))):
        print(f"\n  --- Row {i} ---")
        for col in df.columns:
            val = str(df.iloc[i][col])
            print(f"    {col}: {val[:300]}{'...' if len(val) > 300 else ''}")

# ===========================================================================
# Filename generation
# ===========================================================================
def make_filename(split, date, total_count, test_ratio=None):
    """
    Generate output filename.
      all:   kodcode_all_{date}_{N}k.parquet
      train: kodcode_train_{date}_{N}k_{ratio}.parquet
      test:  kodcode_test_{date}_{N}k_{ratio}.parquet

    ratio is a 3-digit string, e.g. test_ratio=0.05 -> train="095", test="005"
    """
    count_k = math.ceil(total_count / 1000)
    if split == "all":
        return f"kodcode_all_{date}_{count_k}k.parquet"
    train_pct = round((1 - test_ratio) * 100)
    test_pct = round(test_ratio * 100)
    ratio_str = f"{train_pct:03d}" if split == "train" else f"{test_pct:03d}"
    return f"kodcode_{split}_{date}_{count_k}k_{ratio_str}.parquet"

# ===========================================================================
# Main
# ===========================================================================
def main():
    df = load_parquets(INPUT_DIR, SKIP_USE_WITH_CAUTION)
    print(f"\nLoaded {len(df)} rows")
    print(f"Style distribution:\n{df['style'].value_counts()}")

    if INSPECT_ONLY:
        inspect_dataset(df)
        return

    print(f"\nMode: {MODE}")
    print(f"Filter easy: {SKIP_EASY}, Min GPT pass: {MIN_GPT_PASS}")
    print("\nConverting...")
    converted = []
    skip = {}

    split_label = "all" if MODE == "all" else "train"
    for i, (_, row) in enumerate(df.iterrows()):
        if i > 0 and i % 50000 == 0:
            print(f"  {i}/{len(df)}, converted {len(converted)}")
        try:
            result, reason = convert_row(
                row.to_dict(), idx=i, split=split_label,
                min_gpt_pass=MIN_GPT_PASS, skip_easy=SKIP_EASY,
            )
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

    # Task distribution
    task_counts = {}
    for row in converted:
        task_counts[row["task"]] = task_counts.get(row["task"], 0) + 1
    print(f"Task distribution: {task_counts}")

    # Difficulty distribution
    diff_counts = {}
    for row in converted:
        d = row["extra_info"]["gpt_difficulty"]
        diff_counts[d] = diff_counts.get(d, 0) + 1
    print(f"Difficulty distribution: {diff_counts}")

    # Deduplicate
    before = len(converted)
    converted = deduplicate_by_question(converted)
    print(f"After dedup: {len(converted)} (removed {before - len(converted)})")

    total_count = len(converted)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if MODE == "all":
        # No shuffle, no split, single file
        for i, row in enumerate(converted):
            row["extra_info"]["index"] = i
        fname = make_filename("all", DATE, total_count)
        out_path = os.path.join(OUTPUT_DIR, fname)
        pd.DataFrame(converted).to_parquet(out_path)
        print(f"\nSaved:\n  {out_path} ({total_count} rows)")

    else:
        # Shuffle & split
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

    pytest_rows = vdf[vdf["task"] == "pytest"]
    if len(pytest_rows) > 0:
        r = pytest_rows.iloc[0]
        print(f"\n[pytest example]")
        print(f"  data_source: {r['data_source']}")
        print(f"  task: {r['task']}")
        print(f"  prompt[:200]: {r['prompt'][0]['content'][:200]}...")
        print(f"  ground_truth[:200]: {r['reward_model']['ground_truth'][:200]}...")
        print(f"  extra_info: {r['extra_info']}")

    stdin_rows = vdf[vdf["task"] == "stdin"]
    if len(stdin_rows) > 0:
        r = stdin_rows.iloc[0]
        tc = json.loads(r["reward_model"]["ground_truth"])
        print(f"\n[stdin example]")
        print(f"  data_source: {r['data_source']}")
        print(f"  task: {r['task']}")
        print(f"  prompt[:200]: {r['prompt'][0]['content'][:200]}...")
        print(f"  ground_truth: {len(tc['inputs'])} test cases")
        print(f"  extra_info: {r['extra_info']}")

if __name__ == "__main__":
    main()
