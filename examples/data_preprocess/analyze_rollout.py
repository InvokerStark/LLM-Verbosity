import numpy as np
import pandas as pd

PARQUET_PATH = "/data/code-complexity/dataset/kodcode/kodcode_all_0414_479k_qwen3-8b_13k.parquet"
START = 0
END   = None

def non_none(vals):
    if vals is None:
        return []
    try:
        return [float(v) for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v)) and np.isfinite(v)]
    except (TypeError, ValueError):
        return []

def pct_str(arr):
    return (f"p5={np.percentile(arr,5):.2f}, p25={np.percentile(arr,25):.2f}, "
            f"p50={np.median(arr):.2f}, p75={np.percentile(arr,75):.2f}, "
            f"p95={np.percentile(arr,95):.2f}, mean={np.mean(arr):.2f}")

def _is_valid(v):
    try:
        return v is not None and np.isfinite(v)
    except (TypeError, ValueError):
        return False

def is_annotated(row):
    """已处理 = cc 列是 list/array（长度>0），而非标量 None/NaN"""
    try:
        cc = row.get("cyclomatic_complexity")
        if cc is None:
            return False
        return hasattr(cc, '__iter__') and len(cc) > 0
    except Exception:
        return False

def main():
    print(f"Loading {PARQUET_PATH}")
    try:
        df = pd.read_parquet(PARQUET_PATH)
    except Exception as e:
        print(f"Failed to read parquet (file may be mid-write): {e}")
        return
    print(f"Total rows: {len(df)}")

    end = END if END is not None else len(df)
    df = df.iloc[START:end].copy()
    print(f"Selected range: [{START}, {end}) = {len(df)} rows")

    required = ["cyclomatic_complexity", "source_lines_of_code",
                "cognitive_complexity", "answer_score"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"Missing columns: {missing}")
        return

    annotated = df[df.apply(is_annotated, axis=1)]
    n = len(annotated)
    print(f"Annotated: {n} / {len(df)}")
    if n == 0:
        print("No annotated samples.")
        return

    # Rollout-level None analysis
    total_rollouts = 0
    n_cc_none, n_score_none, n_both_none = 0, 0, 0
    n_cc_ok_score_zero = 0
    for _, row in annotated.iterrows():
        cc_raw = row["cyclomatic_complexity"]
        sc_raw = row["answer_score"]
        cc_list = list(cc_raw) if cc_raw is not None and hasattr(cc_raw, '__iter__') else []
        sc_list = list(sc_raw) if sc_raw is not None and hasattr(sc_raw, '__iter__') else []
        for cc_val, sc_val in zip(cc_list, sc_list):
            total_rollouts += 1
            cc_is_none = not _is_valid(cc_val)
            sc_is_none = not _is_valid(sc_val)
            if cc_is_none and sc_is_none:
                n_both_none += 1
            elif cc_is_none:
                n_cc_none += 1
            elif sc_is_none:
                n_score_none += 1
            elif sc_val == 0.0:
                n_cc_ok_score_zero += 1
    n_all_ok = total_rollouts - n_both_none - n_cc_none - n_score_none

    print(f"\n{'='*70}")
    print(f" Rollout Statistics ({n} samples, {total_rollouts} rollouts)")
    print(f"{'='*70}")

    print(f"\n  [Rollout Outcome]")
    def _pct(x): return f"{x}/{total_rollouts} = {x/total_rollouts:.1%}" if total_rollouts else "0"
    print(f"    both valid        : {_pct(n_all_ok)}")
    print(f"    cc=None & sc=None : {_pct(n_both_none)}  (no code block extracted / truncated)")
    print(f"    cc=None only      : {_pct(n_cc_none)}  (code block found but complexity parse failed)")
    print(f"    sc=None only      : {_pct(n_score_none)}  (complexity ok but score missing)")
    print(f"    cc ok & sc=0.0    : {_pct(n_cc_ok_score_zero)}  (code parsed but tests failed)")

    # Sample-level: how many samples have ALL rollouts = None
    def _iter_col(val):
        if val is not None and hasattr(val, '__iter__'):
            return val
        return []
    n_all_none_samples = sum(1 for _, row in annotated.iterrows()
                             if not any(_is_valid(v) for v in _iter_col(row["cyclomatic_complexity"])))
    print(f"\n    samples all-None  : {n_all_none_samples}/{n} = {n_all_none_samples/n:.1%} (every rollout failed to extract code)")

    for col, label in [("cyclomatic_complexity", "Cyclomatic Complexity"),
                       ("source_lines_of_code", "SLOC"),
                       ("cognitive_complexity", "Cognitive Complexity")]:
        sample_medians, sample_means, sample_stds = [], [], []
        sample_mins, sample_maxs, n_valid_rollouts = [], [], []
        for v in annotated[col]:
            valid = non_none(v)
            if not valid:
                continue
            sample_medians.append(float(np.median(valid)))
            sample_means.append(float(np.mean(valid)))
            sample_mins.append(float(np.min(valid)))
            sample_maxs.append(float(np.max(valid)))
            n_valid_rollouts.append(len(valid))
            if len(valid) >= 2:
                sample_stds.append(float(np.std(valid)))

        print(f"\n  [{label}] ({len(sample_medians)} samples with valid rollouts, "
              f"avg {np.mean(n_valid_rollouts):.1f} valid/sample)")
        if sample_medians:
            print(f"    per-sample median : {pct_str(sample_medians)}")
            print(f"    per-sample mean   : {pct_str(sample_means)}")
            print(f"    per-sample min    : {pct_str(sample_mins)}")
            print(f"    per-sample max    : {pct_str(sample_maxs)}")
        if sample_stds:
            print(f"    per-sample std    : {pct_str(sample_stds)}")

    print(f"\n  [Answer Score]")
    sample_means_s, sample_stds_s = [], []
    all_scores = []
    per_sample_full_pass_count = []
    for scores in annotated["answer_score"]:
        valid = non_none(scores)
        if not valid:
            continue
        sample_means_s.append(float(np.mean(valid)))
        all_scores.extend(valid)
        per_sample_full_pass_count.append(sum(1 for s in valid if s >= 1.0))
        if len(valid) >= 2:
            sample_stds_s.append(float(np.std(valid)))

    if all_scores:
        n_total = len(all_scores)
        n_full = sum(1 for s in all_scores if s >= 1.0)
        n_partial = sum(1 for s in all_scores if 0.0 < s < 1.0)
        n_zero = sum(1 for s in all_scores if s == 0.0)
        print(f"    total rollouts    : {n_total} (excluding None)")
        print(f"    per-sample mean   : {pct_str(sample_means_s)}")
        if sample_stds_s:
            print(f"    per-sample std    : {pct_str(sample_stds_s)}")
        print(f"    full pass (=1.0)  : {n_full}/{n_total} = {n_full/n_total:.1%}")
        print(f"    partial (0<s<1)   : {n_partial}/{n_total} = {n_partial/n_total:.1%}")
        print(f"    zero (=0.0)       : {n_zero}/{n_total} = {n_zero/n_total:.1%}")

    if per_sample_full_pass_count:
        n_solvable = sum(1 for c in per_sample_full_pass_count if c > 0)
        n_all_pass = sum(1 for scores in annotated["answer_score"]
                         if non_none(scores) and all(s >= 1.0 for s in non_none(scores)))
        print(f"\n    per-sample full pass count (out of N rollouts):")
        print(f"      {pct_str(per_sample_full_pass_count)}")
        print(f"    sample solvable   : {n_solvable}/{n} = {n_solvable/n:.1%} (>= 1 rollout fully correct)")
        print(f"    always correct    : {n_all_pass}/{n} = {n_all_pass/n:.1%} (all rollouts fully correct)")

    print(f"\n{'='*70}")

if __name__ == "__main__":
    main()
