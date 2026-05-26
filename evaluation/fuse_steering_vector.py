import os
import sys
import json
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH        = os.environ["MODEL_PATH"]
STEERING_VEC_PATH = os.environ["STEERING_VEC_PATH"]
STEERING_LAYERS   = [int(x) for x in os.environ["STEERING_LAYER"].split(",")]
STEERING_DIMS     = os.environ["STEERING_DIMS"]
STEERING_ALPHA    = float(os.environ["STEERING_ALPHA"])
OUTPUT_MODEL_PATH = os.environ["OUTPUT_MODEL_PATH"]

print(f"加载 steering vector: {STEERING_VEC_PATH}")
with open(STEERING_VEC_PATH) as f:
    steering_data = json.load(f)

available_layers = list(steering_data["steering_vectors"].keys())
for l in STEERING_LAYERS:
    if str(l) not in steering_data["steering_vectors"]:
        raise ValueError(f"Layer {l} not found in steering vector file. Available: {available_layers}")

first_vec = np.array(steering_data["steering_vectors"][str(STEERING_LAYERS[0])]["vector"], dtype=np.float32)
hidden_dim = len(first_vec)

def build_mask(steering_vec_full, dims_str):
    abs_vec = np.abs(steering_vec_full)
    sorted_idx = np.argsort(abs_vec)[::-1]
    if dims_str.lower() == "all":
        mask = np.ones(hidden_dim, dtype=np.float32)
        desc = "all"
        show_dims = sorted_idx[:30]
    elif dims_str.lower().startswith("top"):
        k = int(dims_str[3:])
        show_dims = sorted_idx[:k]
        mask = np.zeros(hidden_dim, dtype=np.float32)
        mask[show_dims] = 1.0
        desc = f"top{k}"
    else:
        mask = np.zeros(hidden_dim, dtype=np.float32)
        show_dims = [int(d.strip()) for d in dims_str.split(",")]
        for d in show_dims:
            if d >= hidden_dim:
                raise ValueError(f"Dimension {d} out of range (hidden_dim={hidden_dim})")
            mask[d] = 1.0
        desc = dims_str
    return mask, desc, sorted_idx

print(f"加载模型 {MODEL_PATH} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="cpu",
)

for l in STEERING_LAYERS:
    steering_vec_full = np.array(steering_data["steering_vectors"][str(l)]["vector"], dtype=np.float32)
    mask, dims_desc, sorted_idx = build_mask(steering_vec_full, STEERING_DIMS)
    steering_vec_masked = steering_vec_full * mask * STEERING_ALPHA

    print(f"\n--- Layer {l} ---")
    print(f"  dims={dims_desc}, alpha={STEERING_ALPHA}")
    print(f"  L2 norm (masked): {np.linalg.norm(steering_vec_masked):.4f}")
    print(f"  非零维度数: {int(np.sum(mask))}/{hidden_dim}")
    abs_vec = np.abs(steering_vec_full)
    n_show = min(30, int(np.sum(mask))) if dims_desc != "all" else 30
    print(f"  Top-{n_show} 维度 (按|diff|降序):")
    for rank, idx in enumerate(sorted_idx[:n_show]):
        marker = " <-- selected" if mask[idx] > 0 else ""
        print(f"    [{rank+1:>2}] dim={int(idx):>5}  diff={steering_vec_full[idx]:+.4f}  |diff|={abs_vec[idx]:.4f}{marker}")

    down_proj = model.model.layers[l].mlp.down_proj
    steering_tensor = torch.tensor(steering_vec_masked, dtype=down_proj.weight.dtype)

    if down_proj.bias is None:
        down_proj.bias = torch.nn.Parameter(steering_tensor)
    else:
        down_proj.bias.data += steering_tensor

    print(f"  已融合到 model.model.layers[{l}].mlp.down_proj.bias")
    print(f"  bias L2 norm: {down_proj.bias.data.float().norm().item():.4f}")

print(f"\n保存模型到 {OUTPUT_MODEL_PATH} ...")
os.makedirs(OUTPUT_MODEL_PATH, exist_ok=True)
model.save_pretrained(OUTPUT_MODEL_PATH)
tokenizer.save_pretrained(OUTPUT_MODEL_PATH)

layers_str = ",".join(str(l) for l in STEERING_LAYERS)
print(f"完成 → {OUTPUT_MODEL_PATH}")
print(f"  steering: layers={layers_str}, dims={STEERING_DIMS}, alpha={STEERING_ALPHA}")
