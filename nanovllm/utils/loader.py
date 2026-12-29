import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    experts = dict(model.expert_parameters()) if hasattr(model, "expert_parameters") else {}
    required = set()
    if experts:
        for name, _ in model.named_parameters():
            if name.endswith((".up_gate", ".down")):
                continue
            if ".qkv_proj." in name:
                required.update(name.replace("qkv_proj", part) for part in packed_modules_mapping)
            else:
                required.add(name)
        required.update(experts)
    for file in sorted(glob(os.path.join(path, "*.safetensors"))):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                if experts:
                    if weight_name == "lm_head.weight" and model.lm_head.weight is model.model.embed_tokens.weight:
                        continue
                    if weight_name not in required:
                        raise ValueError(f"Unexpected or duplicate SmallThinker tensor: {weight_name}")
                    required.remove(weight_name)
                    if weight_name in experts:
                        target = experts[weight_name]
                        source = f.get_tensor(weight_name)
                        if target.shape != source.shape:
                            raise ValueError(f"Invalid expert tensor shape for {weight_name}")
                        target.data.copy_(source)
                        continue
                for k in packed_modules_mapping:
                    if k in weight_name:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
    if required:
        raise ValueError(f"Missing {len(required)} checkpoint tensors, including {min(required)}")
