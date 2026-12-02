"""Epoch-boundary training checkpoints and random-state restoration."""

from pathlib import Path
import os
import random

import numpy as np
import torch


FORMAT_VERSION = 1


def seed_everything(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def capture_rng(device):
    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    # NumPy 数组转换为普通列表，便于使用 weights_only 安全加载训练检查点。
    return {"python": random.getstate(),
            "numpy": (algorithm, keys.tolist(), position, has_gauss, cached),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}


def restore_rng(state, device):
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda":
        for index, cuda_state in enumerate(state["cuda"][:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(cuda_state.cpu(), device=index)


def cpu_copy(value):
    """Detach and copy a state snapshot so later training cannot mutate it."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)
    return value


def save_checkpoint(path, current, best):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    # 同目录原子替换：中断写入时，旧的完整检查点仍可恢复。
    torch.save({"format_version": FORMAT_VERSION, "current": current, "best": best}, temporary)
    os.replace(temporary, path)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported checkpoint format")
    if "current" not in checkpoint or "best" not in checkpoint:
        raise ValueError("Incomplete training checkpoint")
    return checkpoint