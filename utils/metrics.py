"""Flow metrics with pixel-weighted aggregation and explicit missing regions."""

import math
import time

import torch
from torch import nn

from utils.losses import flow_error_map, validate_flow_shapes


def angular_error_map(prediction, target):
    """Per-pixel angle between augmented (u, v, 1) vectors, in degrees."""
    # atan2(||叉积||, 点积) 比 acos 更稳定，完全相同的光流对应 0 度。
    prediction = prediction.to(torch.float64)
    target = target.to(torch.float64)
    pred = torch.cat((prediction, torch.ones_like(prediction[:, :1])), dim=1)
    truth = torch.cat((target, torch.ones_like(target[:, :1])), dim=1)
    cross = torch.linalg.vector_norm(torch.linalg.cross(pred, truth, dim=1), dim=1, keepdim=True)
    dot = (pred * truth).sum(dim=1, keepdim=True)
    return torch.rad2deg(torch.atan2(cross, dot))


class FlowMetricAccumulator:
    """Aggregate pixel sums and counts across uneven batches and masks."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._sums = {"overall_epe": 0.0, "visible_epe": 0.0,
                      "occluded_epe": 0.0, "angular_error": 0.0}
        self._counts = dict.fromkeys(self._sums, 0)

    @torch.no_grad()
    def update(self, prediction, target, visibility_mask):
        validate_flow_shapes(prediction, target, visibility_mask)
        errors = flow_error_map(prediction, target)
        visible = visibility_mask == 1
        occluded = ~visible
        angular = angular_error_map(prediction, target)
        # 累加像素级误差总和及有效像素数，避免按 batch 平均而引入比例偏差。
        values = {
            "overall_epe": errors.double().sum().item(),
            "visible_epe": errors[visible].double().sum().item(),
            "occluded_epe": errors[occluded].double().sum().item(),
            "angular_error": angular.sum().item(),
        }
        visible_count = int(visible.sum().item())
        total_count = errors.numel()
        counts = {"overall_epe": total_count, "visible_epe": visible_count,
                  "occluded_epe": total_count - visible_count,
                  "angular_error": total_count}
        for key, value in values.items():
            self._sums[key] += value
            self._counts[key] += counts[key]

    def compute(self):
        # 没有有效像素的评估区域记为 NaN，不能当作模型的零误差。
        return {key: self._sums[key] / count if count else math.nan
                for key, count in self._counts.items()}

    def counts(self):
        return self._counts.copy()


def flow_metrics(prediction, target, visibility_mask):
    accumulator = FlowMetricAccumulator()
    accumulator.update(prediction, target, visibility_mask)
    return accumulator.compute()


def relative_epe_improvement(baseline_epe, model_epe):
    """Percentage reduction relative to a positive finite baseline error."""
    if not math.isfinite(baseline_epe) or not math.isfinite(model_epe) or baseline_epe <= 0:
        return math.nan
    return 100.0 * (baseline_epe - model_epe) / baseline_epe


def count_parameters(model, trainable_only=False):
    return sum(parameter.numel() for parameter in model.parameters()
               if not trainable_only or parameter.requires_grad)


@torch.inference_mode()
def profile_model(model, example, warmup=5, repeats=20):
    """Measure executed Conv2d/Linear MACs and batch latency on example.device."""
    if warmup < 0 or repeats < 1:
        raise ValueError("Invalid warmup or repeat count")
    macs = 0

    def count_macs(module, inputs, output):
        nonlocal macs
        if isinstance(module, nn.Conv2d):
            kernel_height, kernel_width = module.kernel_size
            macs += (output.numel() * (module.in_channels // module.groups)
                     * kernel_height * kernel_width)
        else:
            macs += output.numel() * module.in_features

    # 按实际执行的层登记 MACs，共享权重在每次循环调用时仍计入计算量。
    training_states = [(module, module.training) for module in model.modules()]
    handles = []
    model.eval()
    try:
        for module in model.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                handles.append(module.register_forward_hook(count_macs))
        try:
            model(example)
        finally:
            for handle in handles:
                handle.remove()
        for _ in range(warmup):
            model(example)
        if example.is_cuda:
            torch.cuda.synchronize(example.device)
        start = time.perf_counter()
        for _ in range(repeats):
            model(example)
            if example.is_cuda:
                torch.cuda.synchronize(example.device)
        latency_ms = 1000 * (time.perf_counter() - start) / repeats
    finally:
        for module, training in training_states:
            module.training = training
    return {"parameters": count_parameters(model),
            "conv_linear_macs": macs,
            "macs_per_sample": macs / example.shape[0],
            "latency_ms_per_batch": latency_ms,
            "latency_ms_per_sample": latency_ms / example.shape[0]}