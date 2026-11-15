"""Visible pixels are 1, occluded pixels are 0."""

import numpy as np
from scipy.ndimage import gaussian_filter

MASK_TYPES = ("random", "block", "irregular", "multiple_block")


def generate_mask(mask_type, occlusion_ratio, height=64, width=64, seed=None):
    """Return a binary H×W float32 mask and its actual occlusion ratio."""
    if mask_type not in MASK_TYPES:
        raise ValueError(f"Unknown mask type: {mask_type}")
    if min(height, width) < 2 or not 0 <= occlusion_ratio <= 0.9:
        raise ValueError("Invalid dimensions or occlusion ratio")
    rng = np.random.default_rng(seed)
    count = int(round(height * width * occlusion_ratio))
    mask = np.ones((height, width), dtype=np.float32)
    if count == 0:
        return mask, 0.0

    y, x = np.mgrid[:height, :width].astype(float)
    x /= width - 1
    y /= height - 1
    if mask_type == "random":
        score = rng.random(mask.shape)
    elif mask_type == "irregular":
        score = gaussian_filter(rng.standard_normal(mask.shape),
                                sigma=max(1.0, min(height, width) / 16))
    else:
        number = 1 if mask_type == "block" else int(rng.integers(2, 5))
        scores = []
        for _ in range(number):
            cx, cy = rng.uniform(0.15, 0.85, 2)
            rx, ry = rng.uniform(0.15, 0.5, 2)
            scores.append(-np.maximum(np.abs(x - cx) / rx, np.abs(y - cy) / ry))
        score = np.maximum.reduce(scores)

    # Select a precise pixel count, preserving the spatial score structure.
    indices = np.argpartition(score.ravel(), -count)[-count:]
    mask.ravel()[indices] = 0.0
    return mask, count / mask.size