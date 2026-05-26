import os
import sys
import json
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_PATH = os.environ["BASE_MODEL_PATH"]
FT_MODEL_PATH   = os.environ["FT_MODEL_PATH"]
DATA_PATH       = os.environ["DATA_PATH"]
OUTPUT_PATH     = os.environ["OUTPUT_PATH"]
LAYERS          = [int(x) for x in os.environ.get("LAYERS", "36").split(",")]

df = pd.read_parquet(DATA_PATH)
print(f"共 {len(df)} 题")


def _load(v):
    return json.loads(v) if isinstance(v, str) else v


prompts = []
for _, row in df.iterrows():
    prompt_list = _load(row["prompt"])
    content = prompt_list[0]["content"]
    prompts.append(content)


def collect_hidden_states(model_path, prompts, layers, device="cuda"):
    print(f"加载模型 {model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map=device,
    )
    model.eval()

    all_hidden = {l: [] for l in layers}

    for i, prompt in enumerate(tqdm(prompts, desc=f"Forward pass ({os.path.basename(model_path)})")):
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        for l in layers:
            hs = outputs.hidden_states[l + 1][0, -1, :].float().cpu().numpy()
            all_hidden[l].append(hs)

    del model
    torch.cuda.empty_cache()

    means = {}
    for l in layers:
        means[l] = np.mean(all_hidden[l], axis=0)
    return means


print(f"目标层: {LAYERS}")

base_means = collect_hidden_states(BASE_MODEL_PATH, prompts, LAYERS)
ft_means = collect_hidden_states(FT_MODEL_PATH, prompts, LAYERS)

result = {
    "base_model": BASE_MODEL_PATH,
    "ft_model": FT_MODEL_PATH,
    "data_path": DATA_PATH,
    "num_prompts": len(prompts),
    "layers": LAYERS,
    "steering_vectors": {},
}

for l in LAYERS:
    vec = ft_means[l] - base_means[l]
    result["steering_vectors"][str(l)] = {
        "vector": vec.tolist(),
        "l2_norm": float(np.linalg.norm(vec)),
        "base_mean_norm": float(np.linalg.norm(base_means[l])),
        "ft_mean_norm": float(np.linalg.norm(ft_means[l])),
        "top_dims": [],
    }
    top_idx = np.argsort(np.abs(vec))[::-1][:30]
    for idx in top_idx:
        result["steering_vectors"][str(l)]["top_dims"].append({
            "dim": int(idx),
            "diff": float(vec[idx]),
            "base_val": float(base_means[l][idx]),
            "ft_val": float(ft_means[l][idx]),
        })
    print(f"\nLayer {l}: steering vector L2={np.linalg.norm(vec):.4f}")
    print(f"  Top-5 dims: {[(int(top_idx[i]), f'{vec[top_idx[i]]:+.4f}') for i in range(5)]}")

os.makedirs(os.path.dirname(OUTPUT_PATH) or ".", exist_ok=True)
with open(OUTPUT_PATH, "w") as f:
    json.dump(result, f, ensure_ascii=False)
print(f"\nSteering vector 已保存 → {OUTPUT_PATH}")
