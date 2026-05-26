import os
import math
import random
import numpy as np
import pandas as pd

random.seed(42)

# ===========================================================================
# Configuration
# ===========================================================================
INPUT_PATH   = "/data/code-complexity/dataset/kodcode/kodcode_all_0414_479k_qwen3-8b.parquet"
OUTPUT_DIR   = "/data/code-complexity/dataset/kodcode"
DATE         = "0414"
TAG          = "qwen3-8b"
TEST_RATIO   = 0.01
MAX_TRAIN    = None
MAX_TEST     = None
SKIP_EASY    = False
MIN_GPT_PASS = None
# Trivial filter: remove if median of ALL three below thresholds (None=disable)
TRIVIAL_CC_MAX   = 2.0
TRIVIAL_SLOC_MAX = 10
TRIVIAL_COG_MAX  = 3
# Variation filter: remove if std of ALL three below thresholds (None=disable)
MIN_STD_CC   = 0.5
MIN_STD_SLOC = 2.0
MIN_STD_COG  = 1.0

# ===========================================================================
# Filter logic
# ===========================================================================
def non_none(values):
    return [v for v in values if v is not None]

def should_keep(row):
    cc  = row.get("cyclomatic_complexity")
    sloc = row.get("source_lines_of_code")
    cog = row.get("cognitive_complexity")
    if cc is None or sloc is None or cog is None:
        return False, "not_annotated"

    extra = row.get("extra_info", {})
    if isinstance(extra, dict):
        if SKIP_EASY and extra.get("gpt_difficulty", "").lower() == "easy":
            return False, "easy_problem"
        if MIN_GPT_PASS is not None:
            gpp = extra.get("gpt_pass_percentage", 0.0)
            if gpp is not None and gpp <= MIN_GPT_PASS:
                return False, "low_gpt_pass"

    cc_valid   = non_none(cc)
    sloc_valid = non_none(sloc)
    cog_valid  = non_none(cog)
    n_valid    = len(cc_valid)
    if n_valid == 0:
        return False, "all_none"

    if (TRIVIAL_CC_MAX is not None and TRIVIAL_SLOC_MAX is not None
            and TRIVIAL_COG_MAX is not None):
        if (float(np.median(cc_valid)) <= TRIVIAL_CC_MAX
                and float(np.median(sloc_valid)) <= TRIVIAL_SLOC_MAX
                and float(np.median(cog_valid)) <= TRIVIAL_COG_MAX):
            return False, "trivial"

    if (MIN_STD_CC is not None and MIN_STD_SLOC is not None
            and MIN_STD_COG is not None and n_valid >= 2):
        if (float(np.std(cc_valid)) < MIN_STD_CC
                and float(np.std(sloc_valid)) < MIN_STD_SLOC
                and float(np.std(cog_valid)) < MIN_STD_COG):
            return False, "no_variation"

    return True, "ok"

# ===========================================================================
# Filename generation
# ===========================================================================
def make_filenames(total_count):
    count_k = math.ceil(total_count / 1000)
    train_pct = round((1 - TEST_RATIO) * 100)
    test_pct  = round(TEST_RATIO * 100)
    base = f"kodcode"
    result = {
        "train": f"{base}_train_{DATE}_{count_k}k_{TAG}_{train_pct:03d}.parquet",
        "test":  f"{base}_test_{DATE}_{count_k}k_{TAG}_{test_pct:03d}.parquet",
    }
    if MAX_TRAIN is not None:
        cap_k = math.ceil(MAX_TRAIN / 1000)
        result["train_cap"] = f"{base}_train_{DATE}_{count_k}k_{TAG}_{cap_k}k.parquet"
    if MAX_TEST is not None:
        result["test_cap"] = f"{base}_test_{DATE}_{count_k}k_{TAG}_{MAX_TEST}.parquet"
    return result

# ===========================================================================
# Main
# ===========================================================================
def main():
    print(f"Loading {INPUT_PATH}")
    df = pd.read_parquet(INPUT_PATH)
    print(f"Total: {len(df)}")

    keep_mask = []
    skip_reasons = {}
    for _, row in df.iterrows():
        keep, reason = should_keep(row.to_dict())
        keep_mask.append(keep)
        if not keep:
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1

    kept = df[keep_mask].reset_index(drop=True)
    print(f"Kept: {len(kept)} / {len(df)}")
    print(f"Filtered: {skip_reasons}")

    records = kept.to_dict("records")
    total_count = len(records)
    random.shuffle(records)
    n_test = max(1, int(total_count * TEST_RATIO))
    test_data  = records[:n_test]
    train_data = records[n_test:]
    print(f"Split: {len(train_data)} train, {len(test_data)} test")

    fnames = make_filenames(total_count)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    train_path = os.path.join(OUTPUT_DIR, fnames["train"])
    test_path  = os.path.join(OUTPUT_DIR, fnames["test"])
    pd.DataFrame(train_data).to_parquet(train_path)
    pd.DataFrame(test_data).to_parquet(test_path)
    print(f"\nSaved:")
    print(f"  {train_path} ({len(train_data)})")
    print(f"  {test_path} ({len(test_data)})")

    if MAX_TRAIN is not None and len(train_data) > MAX_TRAIN:
        p = os.path.join(OUTPUT_DIR, fnames["train_cap"])
        pd.DataFrame(train_data[:MAX_TRAIN]).to_parquet(p)
        print(f"  {p} ({MAX_TRAIN})")
    if MAX_TEST is not None and len(test_data) > MAX_TEST:
        p = os.path.join(OUTPUT_DIR, fnames["test_cap"])
        pd.DataFrame(test_data[:MAX_TEST]).to_parquet(p)
        print(f"  {p} ({MAX_TEST})")

    print("\n--- Kept Samples Stats ---")
    for col, label in [("cyclomatic_complexity", "Cyclomatic"),
                       ("source_lines_of_code", "SLOC"),
                       ("cognitive_complexity", "Cognitive")]:
        medians, stds = [], []
        for vals in kept[col]:
            valid = non_none(vals)
            if valid:
                medians.append(float(np.median(valid)))
                stds.append(float(np.std(valid)))
        if medians:
            print(f"  {label}: median={np.median(medians):.1f}, "
                  f"mean={np.mean(medians):.1f}, avg_std={np.mean(stds):.2f}")

if __name__ == "__main__":
    main()
