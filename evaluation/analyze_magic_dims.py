"""
分析 dim 1838 / 2276 的语义含义
通过 lm_head (Unembedding Matrix) 解码这两个维度对应的 token 偏好

关键背景:
  Base 模型中 dim 1838/2276 的激活值是大正值 (Layer 34: +398/+416)
  RL 训练降低了这些值 (0.7-650: 降到+323/+320, codelen-700: 降到+213/+251)
  logit 贡献 = W[i,d] × h_d, h_d > 0 且被 RL 降低
    W > 0 的 token: base 通过该维度促进它们, RL 减弱促进 → 等效抑制
    W < 0 的 token: base 通过该维度抑制它们, RL 减弱抑制 → 等效促进
  所以: lm_head top tokens (W>0) = RL 试图抑制的 token

用法:
  python analyze_magic_dims.py --model_path /mnt/oss-write/opensource_models/Qwen3-8B
  python analyze_magic_dims.py --model_path /mnt/oss-write/opensource_models/Qwen3-8B --ft_path /mnt/oss-write/models/5875938/global_step_700
"""

import argparse
import torch
import json
from safetensors import safe_open
from transformers import AutoTokenizer


def load_lm_head(model_path):
    index_file = f"{model_path}/model.safetensors.index.json"
    with open(index_file) as f:
        index = json.load(f)

    lm_head_file = index["weight_map"].get("lm_head.weight")
    embed_file = index["weight_map"].get("model.embed_tokens.weight")

    target_file = lm_head_file or embed_file
    target_key = "lm_head.weight" if lm_head_file else "model.embed_tokens.weight"

    path = f"{model_path}/{target_file}"
    import os, glob
    candidates = glob.glob(path + "*")
    if not os.path.exists(path) and candidates:
        path = candidates[0]

    with safe_open(path, framework="pt", device="cpu") as f:
        w = f.get_tensor(target_key)

    print(f"加载 {target_key} from {path}")
    print(f"  shape: {w.shape} (vocab_size={w.shape[0]}, hidden_dim={w.shape[1]})")
    return w


def analyze_dim(W, tokenizer, dim, top_k=30):
    col = W[:, dim].float()

    print(f"\n{'='*70}")
    print(f"  维度 {dim} 语义解码")
    print(f"  (h_d在base中为大正值, RL降低h_d: W>0的token被RL抑制, W<0的token被RL促进)")
    print(f"{'='*70}")

    # --- 正权重 top = base通过该维度促进的token, RL减弱促进(抑制) ---
    top_vals, top_ids = col.topk(top_k)
    print(f"\n  ▼ W>0 Top-{top_k}: RL降低该维度后被抑制的token")
    print(f"    (如果 if/for/while 出现在这里 → 证实RL通过该维度抑制控制流)")
    print(f"  {'rank':>4s}  {'token_id':>8s}  {'weight':>8s}  token")
    print(f"  {'-'*50}")
    for i, (val, idx) in enumerate(zip(top_vals, top_ids)):
        token_str = tokenizer.decode([idx.item()])
        print(f"  {i+1:>4d}  {idx.item():>8d}  {val.item():>+8.4f}  {repr(token_str)}")

    # --- 负权重 bottom = base通过该维度抑制的token, RL减弱抑制(促进) ---
    bot_vals, bot_ids = col.topk(top_k, largest=False)
    print(f"\n  ▲ W<0 Bottom-{top_k}: RL降低该维度后被促进的token")
    print(f"    (如果简单表达式token出现在这里 → 证实RL通过该维度鼓励简洁写法)")
    print(f"  {'rank':>4s}  {'token_id':>8s}  {'weight':>8s}  token")
    print(f"  {'-'*50}")
    for i, (val, idx) in enumerate(zip(bot_vals, bot_ids)):
        token_str = tokenizer.decode([idx.item()])
        print(f"  {i+1:>4d}  {idx.item():>8d}  {val.item():>+8.4f}  {repr(token_str)}")

    # --- 复杂度相关 token 定向查询 ---
    complexity_tokens = [
        "if", " if", "else", " else", "elif", " elif",
        "for", " for", "while", " while",
        "try", " try", "except", " except",
        "def", " def", "class", " class",
        "return", " return", "break", " break", "continue",
        "and", " and", "or", " or", "not", " not",
        "in", " in", "is", " is",
        "\n", "\n    ", "\n        ", "\n            ",
        "    ", "        ",
        "(", ")", "[", "]", "{", "}",
        ":", ";", ",",
        "import", " import", "from", " from",
        "lambda", " lambda", "with", " with",
        "yield", "pass", "raise", "assert",
    ]

    print(f"\n  复杂度相关 token 在 dim {dim} 的权重:")
    print(f"  (W>0 → base促进/RL抑制, W<0 → base抑制/RL促进)")
    print(f"  {'token':>24s}  {'token_id':>8s}  {'weight':>8s}  {'rank':>6s}/{W.shape[0]}  effect")
    print(f"  {'-'*70}")

    sorted_indices = col.argsort(descending=True)
    rank_map = torch.zeros(W.shape[0], dtype=torch.long)
    rank_map[sorted_indices] = torch.arange(W.shape[0])

    seen = set()
    for tok_str in complexity_tokens:
        ids = tokenizer.encode(tok_str, add_special_tokens=False)
        for tid in ids:
            if tid in seen:
                continue
            seen.add(tid)
            w = col[tid].item()
            r = rank_map[tid].item() + 1
            decoded = repr(tokenizer.decode([tid]))
            effect = "▼RL抑制" if w > 0 else "▲RL促进"
            pct_rank = r / W.shape[0] * 100
            print(f"  {decoded:>24s}  {tid:>8d}  {w:>+8.4f}  {r:>6d}  ({pct_rank:>5.1f}%)  {effect}")

    # --- 统计: 复杂度 token 的权重分布 ---
    weights_for_complexity = []
    for tok_str in complexity_tokens:
        ids = tokenizer.encode(tok_str, add_special_tokens=False)
        for tid in ids:
            weights_for_complexity.append(col[tid].item())
    if weights_for_complexity:
        wt = torch.tensor(weights_for_complexity)
        pos = (wt > 0).sum().item()
        neg = (wt < 0).sum().item()
        print(f"\n  统计: {len(weights_for_complexity)}个复杂度token中")
        print(f"    W>0 (RL抑制): {pos}个 ({pos/len(weights_for_complexity)*100:.0f}%)")
        print(f"    W<0 (RL促进): {neg}个 ({neg/len(weights_for_complexity)*100:.0f}%)")
        print(f"    平均权重: {wt.mean().item():+.4f}")


def compare_models(W_base, W_ft, tokenizer, dim, top_k=30):
    col_base = W_base[:, dim].float()
    col_ft = W_ft[:, dim].float()
    diff = col_ft - col_base

    print(f"\n{'='*70}")
    print(f"  维度 {dim}: RL 训练前后 lm_head 权重变化 (ft - base)")
    print(f"  (h_d < 0 → ΔW>0的token: RL间接抑制减弱 / ΔW<0: RL间接抑制增强)")
    print(f"{'='*70}")

    top_vals, top_ids = diff.topk(top_k)
    print(f"\n  ΔW 最大 (RL后该维度对这些token的投影增加):")
    print(f"  {'rank':>4s}  {'token_id':>8s}  {'Δweight':>8s}  {'base':>8s}  {'ft':>8s}  token")
    print(f"  {'-'*65}")
    for i, (val, idx) in enumerate(zip(top_vals, top_ids)):
        token_str = tokenizer.decode([idx.item()])
        print(f"  {i+1:>4d}  {idx.item():>8d}  {val.item():>+8.4f}  {col_base[idx].item():>+8.4f}  {col_ft[idx].item():>+8.4f}  {repr(token_str)}")

    bot_vals, bot_ids = diff.topk(top_k, largest=False)
    print(f"\n  ΔW 最小 (RL后该维度对这些token的投影减少):")
    print(f"  {'rank':>4s}  {'token_id':>8s}  {'Δweight':>8s}  {'base':>8s}  {'ft':>8s}  token")
    print(f"  {'-'*65}")
    for i, (val, idx) in enumerate(zip(bot_vals, bot_ids)):
        token_str = tokenizer.decode([idx.item()])
        print(f"  {i+1:>4d}  {idx.item():>8d}  {val.item():>+8.4f}  {col_base[idx].item():>+8.4f}  {col_ft[idx].item():>+8.4f}  {repr(token_str)}")

    # 复杂度 token 的权重变化
    complexity_tokens = [
        "if", " if", "else", " else", "elif", " elif",
        "for", " for", "while", " while",
        "try", " try", "except", " except",
        "def", " def", "return", " return",
        "\n", "\n    ", "\n        ", "\n            ",
        "    ", "        ", "(", ")", "[", "]",
        "import", " import", "lambda", " lambda",
    ]

    print(f"\n  复杂度相关 token 的权重变化:")
    print(f"  {'token':>24s}  {'Δweight':>8s}  {'base':>8s}  {'ft':>8s}")
    print(f"  {'-'*55}")

    seen = set()
    for tok_str in complexity_tokens:
        ids = tokenizer.encode(tok_str, add_special_tokens=False)
        for tid in ids:
            if tid in seen:
                continue
            seen.add(tid)
            d = diff[tid].item()
            b = col_base[tid].item()
            ft_v = col_ft[tid].item()
            decoded = repr(tokenizer.decode([tid]))
            print(f"  {decoded:>24s}  {d:>+8.4f}  {b:>+8.4f}  {ft_v:>+8.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True, help="Base model path")
    parser.add_argument("--ft_path", default=None, help="FT model path (optional, for comparison)")
    parser.add_argument("--dims", default="1838,2276", help="Dimensions to analyze")
    parser.add_argument("--top_k", type=int, default=30)
    args = parser.parse_args()

    dims = [int(d) for d in args.dims.split(",")]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    print(f"Tokenizer vocab size: {tokenizer.vocab_size}")
    print(f"分析维度: {dims}")

    W = load_lm_head(args.model_path)

    for dim in dims:
        analyze_dim(W, tokenizer, dim, top_k=args.top_k)

    if args.ft_path:
        print(f"\n\n{'#'*70}")
        print(f"  对比分析: Base vs FT")
        print(f"{'#'*70}")
        W_ft = load_lm_head(args.ft_path)
        for dim in dims:
            compare_models(W, W_ft, tokenizer, dim, top_k=args.top_k)


if __name__ == "__main__":
    main()
