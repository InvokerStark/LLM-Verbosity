import os
import re
import torch
from concurrent.futures import ThreadPoolExecutor
from torch.distributed._tensor import DTensor


def load_fsdp_shards(ckpt_dir: str) -> list:
    world_size = 0
    for fn in os.listdir(ckpt_dir):
        m = re.match(r"model_world_size_(\d+)_rank_0\.pt", fn)
        if m:
            world_size = int(m.group(1))
            break
    assert world_size, f"No model_world_size_*_rank_0.pt found in {ckpt_dir}"

    shards = [None] * world_size
    shards[0] = torch.load(
        os.path.join(ckpt_dir, f"model_world_size_{world_size}_rank_0.pt"),
        map_location="cpu", weights_only=False,
    )

    def _load(rank):
        shards[rank] = torch.load(
            os.path.join(ckpt_dir, f"model_world_size_{world_size}_rank_{rank}.pt"),
            map_location="cpu", weights_only=False,
        )

    with ThreadPoolExecutor(max_workers=min(world_size, os.cpu_count())) as pool:
        list(pool.map(_load, range(1, world_size)))

    print(f"[merge_fsdp_to_hf] Loaded {world_size} shards from {ckpt_dir}")
    return shards


def merge_and_save_hf(shards: list, hf_config_dir: str, output_dir: str, base_model: str = None):
    try:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        merged = {}
        for key in sorted(shards[0].keys()):
            vals = [s.pop(key) for s in shards]
            if isinstance(vals[0], DTensor):
                placement = vals[0].placements[0]
                tensors = [v._local_tensor.bfloat16() for v in vals]
                if placement.is_replicate():
                    merged[key] = tensors[0]
                elif placement.is_shard():
                    merged[key] = torch.cat(tensors, dim=placement.dim).contiguous()
                else:
                    raise ValueError(f"Unsupported placement: {placement}")
            else:
                merged[key] = vals[0].bfloat16()
        del shards
        print(f"[merge_fsdp_to_hf] Merged {len(merged)} parameters")

        config = AutoConfig.from_pretrained(hf_config_dir, trust_remote_code=True)
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
        model.to_empty(device="cpu")

        os.makedirs(output_dir, exist_ok=True)
        model.save_pretrained(output_dir, state_dict=merged)
        del merged, model

        if base_model:
            AutoTokenizer.from_pretrained(base_model, trust_remote_code=True).save_pretrained(output_dir)
            import shutil
            for fn in os.listdir(base_model):
                if fn.endswith('.jinja') or fn == 'chat_template.jinja':
                    src = os.path.join(base_model, fn)
                    if os.path.isfile(src) and not os.path.exists(os.path.join(output_dir, fn)):
                        shutil.copy2(src, output_dir)

        print(f"[merge_fsdp_to_hf] Saved HF model → {output_dir}")
    except Exception as e:
        print(f"[merge_fsdp_to_hf] ERROR: {e}")
        import traceback
        traceback.print_exc()
