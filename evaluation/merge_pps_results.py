import os
import json
import glob

OUTPUT_DIR = os.environ["OUTPUT_DIR"]
TASK_NAME = os.environ.get("TASK_NAME", "humanevalplus")
MODEL_NAME = os.environ.get("MODEL_NAME", "")
STEERING_CONFIGS = os.environ.get("STEERING_CONFIGS", "")

pattern = os.path.join(OUTPUT_DIR, f"{TASK_NAME}_{MODEL_NAME}_pps_*_crl_rank*.json")
rank_files = sorted(glob.glob(pattern))

if not rank_files:
    print(f"未找到 rank 文件: {pattern}")
    exit(0)

groups = {}
for f in rank_files:
    base = f.rsplit("_rank", 1)[0] + ".json"
    groups.setdefault(base, []).append(f)

for final_path, parts in groups.items():
    all_results = []
    for p in sorted(parts):
        with open(p) as f:
            all_results.extend(json.load(f))

    seen = set()
    merged = []
    for r in all_results:
        key = (r["task_id"], r.get("sample_id", 0))
        if key not in seen:
            seen.add(key)
            merged.append(r)

    with open(final_path, "w") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    print(f"合并完成: {len(parts)} rank files → {final_path} ({len(merged)} 条)")
