"""Synthetic optical flow fields in pixel/frame, with x right and y down."""

import numpy as np

MOTION_TYPES = (
    "translation", "expansion", "contraction", "rotation",
    "spiral", "shear", "mixed", "piecewise",
)


def generate_flow(motion_type, height=64, width=64, max_speed=8.0,
                  noise_std=0.0, seed=None, min_speed=0.0,
                  center_range=(0.2, 0.8), region_count_range=(2, 4)):
    """Return a float32 H×W×2 field and JSON-compatible generation parameters."""
    if motion_type not in MOTION_TYPES:
        raise ValueError(f"Unknown motion type: {motion_type}")
    if min(height, width) < 2 or not np.isfinite(max_speed) or max_speed < 0:
        raise ValueError("Invalid dimensions or max_speed")
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and nonnegative")
    if not np.isfinite(min_speed) or not 0 <= min_speed <= max_speed:
        raise ValueError("Invalid minimum speed")
    if len(center_range) != 2 or not 0 <= center_range[0] <= center_range[1] <= 1:
        raise ValueError("Invalid motion center range")
    if len(region_count_range) != 2 or not 1 <= region_count_range[0] <= region_count_range[1]:
        raise ValueError("Invalid region count range")
    rng = np.random.default_rng(seed)
    # 使用归一化图像坐标生成方向场，输出速度仍以像素/帧表示。
    y, x = np.mgrid[:height, :width].astype(np.float64)
    x /= width - 1
    y /= height - 1
    parameters = {"motion_type": motion_type, "seed": seed,
                  "height": height, "width": width, "max_speed": max_speed,
                  "noise_std": noise_std, "min_speed": min_speed,
                  "center_range": list(center_range), "region_count_range": list(region_count_range)}

    def component(kind):
        cx, cy = rng.uniform(*center_range, size=2)
        angle = float(rng.uniform(-np.pi, np.pi))
        speed = float(rng.uniform(0.2, 1.0))
        dx, dy = x - cx, y - cy
        rotation = float(rng.choice([-1, 1]) * rng.uniform(0.3, 1))
        radial = float(rng.uniform(0.3, 1))
        meta = {"kind": kind, "center": [float(cx), float(cy)],
                "angle": angle, "scale": speed, "rotation": rotation,
                "radial": radial}
        if kind == "translation":
            u, v = np.full_like(x, np.cos(angle)), np.full_like(y, np.sin(angle))
        elif kind == "expansion":
            u, v = radial * dx, radial * dy
        elif kind == "contraction":
            u, v = -radial * dx, -radial * dy
        elif kind == "rotation":
            u, v = -rotation * dy, rotation * dx
        elif kind == "spiral":
            radial *= int(rng.choice([-1, 1]))
            meta["radial"] = radial
            u, v = radial * dx - rotation * dy, radial * dy + rotation * dx
        elif kind == "shear":
            u = np.cos(angle) * dx + np.sin(angle) * dy
            v = -np.sin(angle) * dx + np.cos(angle) * dy
            # A simple shear has one nonzero off-diagonal velocity gradient in
            # the rotated coordinate frame.
            u, v = np.cos(angle) * v, np.sin(angle) * v
        else:
            raise ValueError(f"Unsupported component: {kind}")
        field = np.stack((u, v), axis=-1)
        return speed * field / max(float(np.linalg.norm(field, axis=-1).max()), 1e-12), meta

    basic = MOTION_TYPES[:6]
    if motion_type == "mixed":
        count = int(rng.integers(2, 5))
        weights = rng.dirichlet(np.ones(count))
        field = np.zeros((height, width, 2))
        components = []
        for weight in weights:
            part, meta = component(str(rng.choice(basic)))
            field += weight * part
            components.append({**meta, "weight": float(weight)})
        # 空间调制引入非仿射速度分布，避免全局仿射拟合解决混合运动。
        phase = float(rng.uniform(-np.pi, np.pi))
        amplitude = float(rng.uniform(0.15, 0.45))
        field *= (1 + amplitude * np.sin(2 * np.pi * x + phase))[..., None]
        parameters.update(components=components, phase=phase, amplitude=amplitude)
    elif motion_type == "piecewise":
        field, background = component(str(rng.choice(basic)))
        regions = []
        for _ in range(int(rng.integers(region_count_range[0], region_count_range[1] + 1))):
            cx, cy = rng.uniform(0.1, 0.9, 2)
            rx, ry = rng.uniform(0.13, 0.34, 2)
            shape = str(rng.choice(["ellipse", "rectangle"]))
            nx, ny = (x - cx) / rx, (y - cy) / ry
            region = nx**2 + ny**2 <= 1 if shape == "ellipse" else (
                (np.abs(nx) <= 1) & (np.abs(ny) <= 1))
            local, meta = component(str(rng.choice(basic)))
            # 分段覆盖产生运动不连续边界，模拟局部区域独立运动。
            field[region] = local[region]
            regions.append({"center": [float(cx), float(cy)],
                            "radii": [float(rx), float(ry)], "shape": shape,
                            "motion": meta})
        parameters.update(background=background, regions=regions)
    else:
        field, meta = component(motion_type)
        parameters["component"] = meta

    peak = float(rng.uniform(min_speed, max_speed))
    field *= peak / max(float(np.linalg.norm(field, axis=-1).max()), 1e-12)
    parameters["target_peak_speed"] = peak
    if noise_std:
        field += rng.normal(0, noise_std, field.shape)
    magnitude = float(np.linalg.norm(field, axis=-1).max())
    if magnitude > max_speed:
        field *= max_speed / magnitude
    parameters["actual_peak_speed"] = float(np.linalg.norm(field, axis=-1).max())
    return field.astype(np.float32), parameters