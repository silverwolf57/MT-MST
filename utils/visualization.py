"""Render real generated examples using a consistent speed scale."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
import numpy as np

from data.flow_generator import MOTION_TYPES, generate_flow
from data.mask_generator import MASK_TYPES, generate_mask


def flow_rgb(flow, max_speed=8.0):
    angle = (np.arctan2(flow[..., 1], flow[..., 0]) / (2 * np.pi)) % 1
    speed = np.clip(np.linalg.norm(flow, axis=-1) / max(max_speed, 1e-12), 0, 1)
    return hsv_to_rgb(np.stack((angle, speed, np.ones_like(speed)), axis=-1))


def render_examples(output, seed=42, ratio=0.4):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(MOTION_TYPES), 3, figsize=(8, 16))
    records = []
    for index, kind in enumerate(MOTION_TYPES):
        flow, parameters = generate_flow(kind, seed=seed + index)
        mask_type = MASK_TYPES[index % len(MASK_TYPES)]
        mask, actual = generate_mask(mask_type, ratio, seed=seed + 100 + index)
        observed = flow * mask[..., None]
        records.append({"motion_type": kind, "occlusion_type": mask_type,
                        "occlusion_ratio": actual, "mask_seed": seed + 100 + index,
                        "motion_parameters": parameters})
        for axis, field, visibility in zip(axes[index, :2], (flow, observed),
                                          (np.ones_like(mask), mask)):
            axis.imshow(flow_rgb(field))
            y, x = np.mgrid[0:64:8, 0:64:8]
            # 仅绘制可见区域的箭头，避免将遮挡区域的零填充值误读为真实零速度。
            valid = visibility[::8, ::8] == 1
            axis.quiver(x[valid], y[valid], field[::8, ::8, 0][valid],
                        field[::8, ::8, 1][valid],
                        angles="xy", scale_units="xy", scale=1, width=0.007)
        axes[index, 2].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[index, 0].set_ylabel(kind)
        axes[index, 2].set_title(f"{mask_type}, {actual:.1%}", fontsize=9)
    axes[0, 0].set_title("Full flow")
    axes[0, 1].set_title("Observed flow")
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle("Synthetic masked optical flow, vectors in px/frame")
    fig.text(0.5, 0.965, "Hue: direction | Saturation: speed (0–8 px/frame) | Black mask: missing",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for extension in ("png", "pdf"):
        fig.savefig(output / f"synthetic_examples.{extension}", dpi=160)
    plt.close(fig)
    (output / "synthetic_examples.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/examples")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratio", type=float, default=0.4)
    args = parser.parse_args()
    render_examples(args.output, args.seed, args.ratio)