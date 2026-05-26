import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

INPUT_PATH = "/data/code-complexity/dataset/kodcode/kodcode_all_0414_479k_deepseek-r1-0528-qwen3-8b_18k_min8_max8_13k.parquet"
OUTPUT_PNG = "complexity_mean_std.png"

def _is_valid(v):
    try:
        return v is not None and np.isfinite(v)
    except (TypeError, ValueError):
        return False

def _iter(val):
    if val is not None and hasattr(val, '__iter__'):
        return list(val)
    return []

def compute_stats(row):
    scores = _iter(row["answer_score"])
    cc_all = _iter(row["cyclomatic_complexity"])
    sloc_all = _iter(row["source_lines_of_code"])
    cog_all = _iter(row["cognitive_complexity"])

    passed_cc, passed_sloc, passed_cog = [], [], []
    for i, s in enumerate(scores):
        if _is_valid(s) and s >= 1.0:
            if i < len(cc_all) and _is_valid(cc_all[i]):
                passed_cc.append(cc_all[i])
            if i < len(sloc_all) and _is_valid(sloc_all[i]):
                passed_sloc.append(sloc_all[i])
            if i < len(cog_all) and _is_valid(cog_all[i]):
                passed_cog.append(cog_all[i])

    def _stats(vals):
        if not vals:
            return np.nan, np.nan, np.nan
        return np.mean(vals), np.std(vals), np.min(vals)

    cc_mean, cc_std, cc_min = _stats(passed_cc)
    sloc_mean, sloc_std, sloc_min = _stats(passed_sloc)
    cog_mean, cog_std, cog_min = _stats(passed_cog)
    return pd.Series({
        "cc_mean": cc_mean, "cc_std": cc_std, "cc_min": cc_min,
        "sloc_mean": sloc_mean, "sloc_std": sloc_std, "sloc_min": sloc_min,
        "cog_mean": cog_mean, "cog_std": cog_std, "cog_min": cog_min,
    })


def has_compression_room(row, cc_mean_min=2.0, sloc_mean_min=5, cog_mean_min=2.0,
                          min_ratio_max=0.8):
    """判断样本是否有压缩空间。
    条件：至少一个指标同时满足 mean 不太低 且 min/mean < min_ratio_max（最优解远低于平均）。
    """
    checks = [
        (row["cc_mean"], row["cc_min"], cc_mean_min),
        (row["sloc_mean"], row["sloc_min"], sloc_mean_min),
        (row["cog_mean"], row["cog_min"], cog_mean_min),
    ]
    for mean_val, min_val, mean_threshold in checks:
        if np.isnan(mean_val) or np.isnan(min_val):
            continue
        if mean_val >= mean_threshold and (min_val / mean_val) < min_ratio_max:
            return True
    return False

def main():
    print(f"Loading {INPUT_PATH}")
    df = pd.read_parquet(INPUT_PATH)
    print(f"Total rows: {len(df)}")

    stats = df.apply(compute_stats, axis=1)
    stats = stats.dropna(subset=["cc_mean", "sloc_mean", "cog_mean"])
    print(f"Valid samples: {len(stats)}")

    compressible = stats.apply(has_compression_room, axis=1)
    n_compress = compressible.sum()
    print(f"Has compression room: {n_compress}/{len(stats)} = {n_compress/len(stats):.1%}")

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    metrics = [
        ("cc_mean", "cc_std", "Cyclomatic Complexity", "#2563eb", "o"),
        ("sloc_mean", "sloc_std", "Source Lines of Code", "#16a34a", "s"),
        ("cog_mean", "cog_std", "Cognitive Complexity", "#dc2626", "^"),
    ]

    for ax, (mask, title) in zip(axes, [
        (pd.Series(True, index=stats.index), f"All Samples (n={len(stats)})"),
        (compressible, f"Compressible Samples (n={n_compress})"),
    ]):
        subset = stats[mask]
        for mean_col, std_col, label, color, marker in metrics:
            ax.scatter(
                subset[mean_col], subset[std_col],
                c=color, marker=marker, label=label,
                alpha=0.3, s=15, edgecolors="none",
            )
        ax.set_xlabel("Mean (across passed rollouts)", fontsize=12)
        ax.set_ylabel("Std (across passed rollouts)", fontsize=12)
        ax.set_title(title, fontsize=13)
        ax.legend(fontsize=10, markerscale=2)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_PNG, dpi=150)
    print(f"Saved → {OUTPUT_PNG}")

if __name__ == "__main__":
    main()
