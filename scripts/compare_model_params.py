"""
比较训练后模型与 base 模型的参数变化，按层统计并可视化。

用法:
  python scripts/compare_model_params.py \
      --base /mnt/oss-write/opensource_models/Qwen3-8B \
      --trained /mnt/oss-write/models/<JOB_ID>/global_step_<N> \
      --plot output.png
"""
import argparse
import torch
from safetensors.torch import load_file
from pathlib import Path
from collections import defaultdict
import re


def load_state_dict(model_dir: str) -> dict:
    model_dir = Path(model_dir)
    state_dict = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        state_dict.update(load_file(str(f), device="cpu"))
    if not state_dict:
        for f in sorted(model_dir.glob("*.bin")):
            state_dict.update(torch.load(str(f), map_location="cpu", weights_only=True))
    assert state_dict, f"No model files found in {model_dir}"
    return state_dict


def extract_layer_id(key: str) -> str:
    m = re.match(r"(model\.layers\.\d+)\.", key)
    if m:
        return m.group(1)
    return key.rsplit(".", 1)[0] if "." in key else key


def extract_layer_num(layer_id: str):
    m = re.search(r"(\d+)", layer_id)
    return int(m.group(1)) if m else -1


def compute_submodule_stats(results):
    sub_stats = defaultdict(lambda: {"diff_norm_sq": 0.0, "base_norm_sq": 0.0})
    for key, diff_norm, base_norm, _, _, _ in results:
        m = re.match(r"model\.layers\.(\d+)\.(.*?)\.weight", key)
        if not m:
            continue
        layer_num = int(m.group(1))
        submodule = m.group(2)
        cat = "other"
        if "q_proj" in submodule or "k_proj" in submodule or "v_proj" in submodule or "o_proj" in submodule:
            cat = "attn"
        elif "gate_proj" in submodule or "up_proj" in submodule or "down_proj" in submodule:
            cat = "mlp"
        elif "layernorm" in submodule or "norm" in submodule:
            cat = "norm"
        sub_stats[(layer_num, cat)]["diff_norm_sq"] += diff_norm ** 2
        sub_stats[(layer_num, cat)]["base_norm_sq"] += base_norm ** 2
    return sub_stats


def plot_layer_changes(layer_results, sub_stats, trained_name, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    transformer_layers = [(lid, lr, ld) for lid, ld, lb, lr, cnt in layer_results
                          if lid.startswith("model.layers.")]
    transformer_layers.sort(key=lambda x: extract_layer_num(x[0]))

    layer_nums = [extract_layer_num(lid) for lid, _, _ in transformer_layers]
    rel_changes = [lr * 1000 for _, lr, _ in transformer_layers]
    diff_norms = [ld for _, _, ld in transformer_layers]

    n_layers = len(layer_nums)

    attn_rel = []
    mlp_rel = []
    for num in layer_nums:
        a = sub_stats.get((num, "attn"), {"diff_norm_sq": 0, "base_norm_sq": 1})
        m = sub_stats.get((num, "mlp"), {"diff_norm_sq": 0, "base_norm_sq": 1})
        attn_rel.append(a["diff_norm_sq"] ** 0.5 / max(a["base_norm_sq"] ** 0.5, 1e-9) * 1000)
        mlp_rel.append(m["diff_norm_sq"] ** 0.5 / max(m["base_norm_sq"] ** 0.5, 1e-9) * 1000)

    fig, axes = plt.subplots(3, 1, figsize=(16, 14), gridspec_kw={"hspace": 0.35})
    fig.suptitle(f"Parameter Changes: {trained_name} vs Base", fontsize=14, fontweight="bold")

    # 1. 整层相对变化
    ax1 = axes[0]
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, n_layers))
    norm_vals = np.array(rel_changes)
    colors = plt.cm.RdYlGn_r((norm_vals - norm_vals.min()) / max(norm_vals.max() - norm_vals.min(), 1e-9))
    bars = ax1.bar(layer_nums, rel_changes, color=colors, edgecolor="none", width=0.8)
    ax1.set_xlabel("Layer")
    ax1.set_ylabel("Relative Change (×10⁻³)")
    ax1.set_title("Per-Layer Relative Change (||Δw|| / ||w||)")
    ax1.set_xlim(-1, n_layers)
    ax1.grid(axis="y", alpha=0.3)
    peak_idx = int(np.argmax(rel_changes))
    ax1.annotate(f"peak: L{layer_nums[peak_idx]}\n{rel_changes[peak_idx]:.3f}",
                 xy=(layer_nums[peak_idx], rel_changes[peak_idx]),
                 xytext=(layer_nums[peak_idx] + 2, rel_changes[peak_idx] * 1.05),
                 fontsize=9, arrowprops=dict(arrowstyle="->", color="red"), color="red")

    # 2. Attn vs MLP 分解
    ax2 = axes[1]
    x = np.array(layer_nums)
    w = 0.35
    ax2.bar(x - w/2, attn_rel, w, label="Attention", color="#3b82f6", alpha=0.8)
    ax2.bar(x + w/2, mlp_rel, w, label="MLP", color="#f97316", alpha=0.8)
    ax2.set_xlabel("Layer")
    ax2.set_ylabel("Relative Change (×10⁻³)")
    ax2.set_title("Attention vs MLP Breakdown")
    ax2.set_xlim(-1, n_layers)
    ax2.legend(loc="upper right")
    ax2.grid(axis="y", alpha=0.3)

    # 3. 绝对 diff_norm
    ax3 = axes[2]
    ax3.bar(layer_nums, diff_norms, color="#8b5cf6", alpha=0.8, width=0.8)
    ax3.set_xlabel("Layer")
    ax3.set_ylabel("Diff Norm (L2)")
    ax3.set_title("Per-Layer Absolute Change (||Δw||₂)")
    ax3.set_xlim(-1, n_layers)
    ax3.grid(axis="y", alpha=0.3)

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\n[Plot] Saved to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="base 模型目录")
    parser.add_argument("--trained", required=True, help="训练后模型目录")
    parser.add_argument("--top", type=int, default=0, help="只显示变化最大的 N 个参数，0=全部")
    parser.add_argument("--plot", type=str, default=None, help="输出图片路径，如 output.png")
    args = parser.parse_args()

    print(f"Loading base: {args.base}")
    base_sd = load_state_dict(args.base)
    print(f"Loading trained: {args.trained}")
    trained_sd = load_state_dict(args.trained)

    results = []
    layer_stats = defaultdict(lambda: {"diff_norm_sq": 0.0, "base_norm_sq": 0.0, "count": 0})

    for key in sorted(base_sd.keys()):
        if key not in trained_sd:
            print(f"  MISSING in trained: {key}")
            continue
        b = base_sd[key].float()
        t = trained_sd[key].float()
        diff = t - b
        diff_norm = diff.norm().item()
        base_norm = b.norm().item()
        rel_change = diff_norm / base_norm if base_norm > 0 else float("inf")
        cos_sim = torch.nn.functional.cosine_similarity(b.flatten().unsqueeze(0),
                                                         t.flatten().unsqueeze(0)).item()

        results.append((key, diff_norm, base_norm, rel_change, cos_sim, b.numel()))

        layer_id = extract_layer_id(key)
        layer_stats[layer_id]["diff_norm_sq"] += diff_norm ** 2
        layer_stats[layer_id]["base_norm_sq"] += base_norm ** 2
        layer_stats[layer_id]["count"] += 1

    # ---- 逐参数表 ----
    results.sort(key=lambda x: x[3], reverse=True)
    print(f"\n{'='*100}")
    print(f"{'参数名':<60s} {'相对变化':>10s} {'diff_norm':>10s} {'cos_sim':>8s} {'numel':>10s}")
    print(f"{'='*100}")
    show = results[:args.top] if args.top > 0 else results
    for key, dn, bn, rel, cos, numel in show:
        print(f"{key:<60s} {rel:>10.6f} {dn:>10.4f} {cos:>8.6f} {numel:>10,d}")

    # ---- 逐层汇总 ----
    layer_results = []
    for layer_id, s in layer_stats.items():
        l_diff = s["diff_norm_sq"] ** 0.5
        l_base = s["base_norm_sq"] ** 0.5
        l_rel = l_diff / l_base if l_base > 0 else float("inf")
        layer_results.append((layer_id, l_diff, l_base, l_rel, s["count"]))
    layer_results.sort(key=lambda x: x[3], reverse=True)

    print(f"\n{'='*80}")
    print(f"{'层':<40s} {'相对变化':>10s} {'diff_norm':>12s} {'参数组数':>8s}")
    print(f"{'='*80}")
    for lid, ld, lb, lr, cnt in layer_results:
        print(f"{lid:<40s} {lr:>10.6f} {ld:>12.4f} {cnt:>8d}")

    # ---- 摘要 ----
    total_diff = sum(r[1]**2 for r in results) ** 0.5
    total_base = sum(r[2]**2 for r in results) ** 0.5
    print(f"\n总体相对变化: {total_diff/total_base:.6f}  (diff_norm={total_diff:.4f}, base_norm={total_base:.4f})")
    print(f"参数总数: {sum(r[5] for r in results):,d}")

    # ---- 画图 ----
    if args.plot:
        sub_stats = compute_submodule_stats(results)
        trained_name = Path(args.trained).name
        plot_layer_changes(layer_results, sub_stats, trained_name, args.plot)


if __name__ == "__main__":
    main()
