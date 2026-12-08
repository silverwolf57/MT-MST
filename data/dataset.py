"""Reproducible masked-flow datasets with independent scene and mask streams."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, default_collate
import yaml

from data.flow_generator import MOTION_TYPES, generate_flow
from data.mask_generator import MASK_TYPES, generate_mask

SPLITS = {"train": 0, "validation": 1, "test": 2}


class FlowDataset(Dataset):
    """Generate a stable scene per index, optionally pre-generating samples."""

    def __init__(self, split="train", num_samples=10000, height=64, width=64,
                 seed=42, max_speed=8.0, noise_std=0.0,
                 occlusion_ratio=(0.0, 0.6), motion_types=MOTION_TYPES,
                 mask_types=MASK_TYPES, mask_variant=0, pre_generate=False,
                 min_speed=0.0, center_range=(0.2, 0.8), region_count_range=(2, 4)):
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        if num_samples < 1 or min(height, width) < 2:
            raise ValueError("Invalid dataset size or spatial dimensions")
        if seed < 0 or mask_variant < 0:
            raise ValueError("Seeds and mask variants must be nonnegative")
        self.split = split
        self.num_samples = num_samples
        self.height = height
        self.width = width
        self.seed = seed
        self.max_speed = max_speed
        self.noise_std = noise_std
        # OOD 仅改变指定生成参数；默认设置保持此前数据流一致。
        self.min_speed = min_speed
        self.center_range = tuple(center_range)
        self.region_count_range = tuple(region_count_range)
        self.motion_types = tuple(motion_types)
        self.mask_types = tuple(mask_types)
        if not self.motion_types or not set(self.motion_types) <= set(MOTION_TYPES):
            raise ValueError("Unknown or empty motion_types")
        if not self.mask_types or not set(self.mask_types) <= set(MASK_TYPES):
            raise ValueError("Unknown or empty mask_types")
        if np.isscalar(occlusion_ratio):
            self.ratio_range = (float(occlusion_ratio), float(occlusion_ratio))
        else:
            self.ratio_range = tuple(occlusion_ratio)
        if len(self.ratio_range) != 2 or not 0 <= self.ratio_range[0] <= self.ratio_range[1] <= 0.9:
            raise ValueError("Invalid occlusion ratio range")
        self.mask_variant = mask_variant
        self._samples = ([self._generate(index) for index in range(num_samples)]
                         if pre_generate else None)

    def __len__(self):
        return self.num_samples

    def _generate(self, index):
        # 场景与遮挡使用独立随机流，改变遮挡条件不会改变完整运动场。
        root = [self.seed, SPLITS[self.split], index]
        scene_sequence = np.random.SeedSequence([*root, 0])
        mask_sequence = np.random.SeedSequence([*root, 1, self.mask_variant])
        scene_choice, flow_sequence = scene_sequence.spawn(2)
        mask_choice, mask_geometry = mask_sequence.spawn(2)
        scene_rng = np.random.default_rng(scene_choice)
        mask_rng = np.random.default_rng(mask_choice)
        motion_type = str(scene_rng.choice(self.motion_types))
        occlusion_type = str(mask_rng.choice(self.mask_types))
        ratio = float(mask_rng.uniform(*self.ratio_range))
        flow_seed = int(flow_sequence.generate_state(1, dtype=np.uint64)[0])
        mask_seed = int(mask_geometry.generate_state(1, dtype=np.uint64)[0])

        full, parameters = generate_flow(motion_type, self.height, self.width,
                                         self.max_speed, self.noise_std, flow_seed,
                                         self.min_speed, self.center_range, self.region_count_range)
        visibility, actual_ratio = generate_mask(
            occlusion_type, ratio, self.height, self.width, mask_seed)

        # NumPy 生成器采用 HWC；PyTorch 模型统一采用 CHW，并额外输入可见性掩码。
        full_flow = torch.from_numpy(full).permute(2, 0, 1).contiguous()
        visibility_mask = torch.from_numpy(visibility).unsqueeze(0)
        masked_flow = full_flow * visibility_mask
        return {
            "input": torch.cat((masked_flow, visibility_mask), dim=0),
            "masked_flow": masked_flow,
            "full_flow": full_flow,
            "visibility_mask": visibility_mask,
            "motion_type": motion_type,
            "occlusion_type": occlusion_type,
            "occlusion_ratio": actual_ratio,
            "requested_occlusion_ratio": ratio,
            "scene_id": f"{self.seed}:{self.split}:{index}",
            "scene_seed": flow_seed,
            "mask_seed": mask_seed,
            "motion_parameters": parameters,
        }

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._samples is None:
            return self._generate(index)
        # 避免调用者就地修改张量或嵌套参数后污染下一次读取的缓存。
        return deepcopy(self._samples[index])


def collate_flow_samples(samples):
    """Stack tensors while retaining variable-length generation metadata."""
    # Piecewise 与 Mixed 的参数结构长度可变，不适用 DataLoader 的递归张量拼接。
    per_sample = ("motion_parameters", "scene_seed", "mask_seed")
    batch = default_collate([
        {key: value for key, value in sample.items() if key not in per_sample}
        for sample in samples
    ])
    for key in per_sample:
        batch[key] = [sample[key] for sample in samples]
    return batch


def make_dataloader(dataset, batch_size=32, shuffle=None, num_workers=0, seed=42,
                    pin_memory=False):
    """Create reproducible batches with metadata and identical scene contents."""
    if shuffle is None:
        shuffle = dataset.split == "train"
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, generator=generator,
                      collate_fn=collate_flow_samples, pin_memory=pin_memory)


def load_dataset_config(path):
    with Path(path).open("r", encoding="utf-8") as source:
        return yaml.safe_load(source)["data"]


def dataset_from_config(config, split, **overrides):
    """Build a split from the shared data configuration."""
    settings = dict(config)
    sizes = settings.pop("samples")
    split_ratios = settings.pop("occlusion_ratios")
    settings.update(split=split, num_samples=sizes[split],
                    occlusion_ratio=split_ratios[split])
    settings.update(overrides)
    return FlowDataset(**settings)