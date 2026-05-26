import numpy as np
import pandas as pd

INPUT_PATH  = "/data/code-complexity/dataset/kodcode/kodcode_qwen3-8b_100k.parquet"
OUTPUT_DIR  = "/data/code-complexity/dataset/kodcode-crl"
OUTPUT_NAME = "kodcode_qwen3-8b_100k_{min_pass}-{max_pass}_{compress_tag}_{n_kept}.parquet"
MAX_PASS = 1
MIN_PASS = 8
FILTER_TOO_SIMPLE = True
FILTER_COMPRESSIBLE = True
COMPRESS_METRICS = ["cc", "cog"]
CC_MEAN_MIN = 2
SLOC_MEAN_MIN = 5
COG_MEAN_MIN = 2
MIN_RATIO_MAX = 0.8

def _is_valid(v):
    try:
        return v is not None and np.isfinite(v)
    except (TypeError, ValueError):
        return False

def _iter(val):
    if val is not None and hasattr(val, '__iter__'):
        return list(val)
    return []

def _passed_values(row, col):
    scores = _iter(row["answer_score"])
    vals = _iter(row[col])
    return [vals[i] for i, s in enumerate(scores)
            if _is_valid(s) and s >= 1.0 and i < len(vals) and _is_valid(vals[i])]

def passes_filter(row, min_pass=1, max_pass=None):
    """检查样本是否有 min_pass ~ max_pass 次 rollout answer_score >= 1.0"""
    scores = _iter(row["answer_score"])
    valid_scores = [s for s in scores if _is_valid(s)]
    if not valid_scores:
        return False
    n_pass = sum(1 for s in valid_scores if s >= 1.0)
    if max_pass is None:
        return n_pass >= min_pass
    return min_pass <= n_pass <= max_pass

def is_too_simple(row):
    """所有有效 rollout 的 CC=1 且 cognitive=0"""
    cc_vals = [v for v in _iter(row["cyclomatic_complexity"]) if _is_valid(v)]
    cog_vals = [v for v in _iter(row["cognitive_complexity"]) if _is_valid(v)]
    if not cc_vals or not cog_vals:
        return False
    return all(v <= 1.0 for v in cc_vals) and all(v == 0.0 for v in cog_vals)

def has_compression_room(row):
    """COMPRESS_METRICS 指定的指标中，至少一个满足: mean >= 阈值 且 min/mean < min_ratio_max"""
    all_checks = {
        "cc":   ("cyclomatic_complexity", CC_MEAN_MIN),
        "sloc": ("source_lines_of_code", SLOC_MEAN_MIN),
        "cog":  ("cognitive_complexity", COG_MEAN_MIN),
    }
    checks = [all_checks[m] for m in COMPRESS_METRICS if m in all_checks]
    for col, mean_threshold in checks:
        vals = _passed_values(row, col)
        if not vals:
            continue
        mean_val = np.mean(vals)
        min_val = np.min(vals)
        if mean_val >= mean_threshold and (min_val / mean_val) < MIN_RATIO_MAX:
            return True
    return False

def main():
    print(f"Loading {INPUT_PATH}")
    df = pd.read_parquet(INPUT_PATH)
    n_total = len(df)
    print(f"Total rows: {n_total}")

    def _is_annotated(row):
        cc = row.get("cyclomatic_complexity")
        if cc is None:
            return False
        try:
            return hasattr(cc, '__iter__') and len(cc) > 0
        except Exception:
            return False

    annotated_mask = df.apply(_is_annotated, axis=1)
    n_annotated = annotated_mask.sum()
    n_unannotated = n_total - n_annotated
    print(f"Annotated: {n_annotated}, Unannotated: {n_unannotated}")

    remove_mask = pd.Series(False, index=df.index)

    pass_mask = annotated_mask & df.apply(lambda row: passes_filter(row, MIN_PASS, MAX_PASS), axis=1)
    n_pass = pass_mask.sum()
    print(f"[MIN_PASS={MIN_PASS} MAX_PASS={MAX_PASS}] {n_pass}/{n_annotated} = {n_pass/n_annotated:.1%} samples pass")
    remove_mask |= (annotated_mask & ~pass_mask)

    if FILTER_TOO_SIMPLE:
        simple_mask = annotated_mask & df.apply(is_too_simple, axis=1)
        n_simple = simple_mask.sum()
        n_overlap = (simple_mask & remove_mask).sum()
        print(f"[FILTER_TOO_SIMPLE] {n_simple}/{n_annotated} = {n_simple/n_annotated:.1%} removed"
              f" (overlap: {n_overlap})")
        remove_mask |= simple_mask

    if FILTER_COMPRESSIBLE:
        remaining = annotated_mask & ~remove_mask
        compress_mask = remaining & df.apply(has_compression_room, axis=1)
        n_no_room = (remaining & ~compress_mask).sum()
        print(f"[FILTER_COMPRESSIBLE] cc_mean>={CC_MEAN_MIN}, sloc_mean>={SLOC_MEAN_MIN}, "
              f"cog_mean>={COG_MEAN_MIN}, min/mean<{MIN_RATIO_MAX}")
        print(f"  No compression room: {n_no_room}/{remaining.sum()} = {n_no_room/remaining.sum():.1%} removed")
        remove_mask |= (remaining & ~compress_mask)

    keep_mask = annotated_mask & ~remove_mask
    df_out = df[keep_mask]
    n_kept = len(df_out)
    print(f"\nAnnotated: {n_annotated}, Removed: {remove_mask.sum()}, Unannotated (dropped): {n_unannotated}")
    print(f"Output: {n_kept} samples")

    def _count_pass(row):
        scores = _iter(row["answer_score"])
        return sum(1 for s in scores if _is_valid(s) and s >= 1.0)

    orig_counts = df[annotated_mask].apply(_count_pass, axis=1).value_counts().sort_index()
    kept_counts = df_out.apply(_count_pass, axis=1).value_counts().sort_index()
    all_passes = sorted(set(orig_counts.index) | set(kept_counts.index))
    print(f"\nPass count distribution:")
    print(f"  {'passes':>8}  {'original':>10}  {'kept':>10}  {'ratio':>8}")
    for p in all_passes:
        o = orig_counts.get(p, 0)
        k = kept_counts.get(p, 0)
        ratio = f"{k/o:.1%}" if o > 0 else "-"
        print(f"  {p:>8}  {o:>10}  {k:>10}  {ratio:>8}")
    print(f"  {'total':>8}  {n_annotated:>10}  {n_kept:>10}  {n_kept/n_annotated:.1%}")

    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    metric_thresholds = {"cc": CC_MEAN_MIN, "sloc": SLOC_MEAN_MIN, "cog": COG_MEAN_MIN}
    compress_tag = "-".join(f"{m}{metric_thresholds[m]}" for m in COMPRESS_METRICS) + f"-{int(MIN_RATIO_MAX*10)}"
    output_path = os.path.join(OUTPUT_DIR, OUTPUT_NAME.format(min_pass=MIN_PASS, max_pass=MAX_PASS, compress_tag=compress_tag, n_kept=n_kept))
    print(f"Saving → {output_path}")
    df_out.to_parquet(output_path)
    print("Done.")

if __name__ == "__main__":
    main()
