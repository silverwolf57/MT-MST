import math

import pytest
import torch
from torch import nn

from data.dataset import FlowDataset, dataset_from_config, load_dataset_config, make_dataloader
from utils.losses import MaskedFlowLoss
from utils.metrics import (
    FlowMetricAccumulator, angular_error_map, count_parameters, flow_metrics,
    profile_model, relative_epe_improvement,
)


def test_scene_splits_and_mask_variants():
    datasets = [FlowDataset(split=split, num_samples=10, seed=42)
                for split in ("train", "validation", "test")]
    ids = [{dataset[index]["scene_id"] for index in range(len(dataset))}
           for dataset in datasets]
    seeds = [{dataset[index]["scene_seed"] for index in range(len(dataset))}
             for dataset in datasets]
    assert len(set.union(*ids)) == 30
    assert len(set.union(*seeds)) == 30
    train = datasets[0]
    changed_mask = FlowDataset(split="train", num_samples=10, seed=42,
                               occlusion_ratio=0.9, mask_types=("block",), mask_variant=1)
    for index in range(len(train)):
        original = train[index]
        other = changed_mask[index]
        assert original["scene_id"] == other["scene_id"]
        assert original["scene_seed"] == other["scene_seed"]
        assert original["motion_parameters"] == other["motion_parameters"]
        assert torch.equal(original["full_flow"], other["full_flow"])
        assert original["mask_seed"] != other["mask_seed"]
        assert not torch.equal(original["visibility_mask"], other["visibility_mask"])


def test_online_and_pre_generated_samples_match():
    online = FlowDataset(num_samples=4, seed=123)
    cached = FlowDataset(num_samples=4, seed=123, pre_generate=True)
    for index in range(len(online)):
        a, b = online[index], cached[index]
        for key in ("input", "full_flow", "masked_flow", "visibility_mask"):
            assert torch.equal(a[key], b[key])
        assert a["motion_parameters"] == b["motion_parameters"]
        assert a["occlusion_ratio"] == b["occlusion_ratio"]
    cached[0]["full_flow"].zero_()
    assert torch.equal(cached[0]["full_flow"], online[0]["full_flow"])


def test_yaml_defaults_and_data_loader():
    config = load_dataset_config("configs/data.yaml")
    for split, size in (("train", 10000), ("validation", 1000), ("test", 2000)):
        assert len(dataset_from_config(config, split)) == size
    dataset = dataset_from_config(config, "train", num_samples=8,
                                  motion_types=("mixed", "piecewise"))
    batch = next(iter(make_dataloader(dataset, batch_size=4, shuffle=False)))
    assert batch["input"].shape == (4, 3, 64, 64)
    assert batch["masked_flow"].shape == (4, 2, 64, 64)
    assert batch["full_flow"].shape == (4, 2, 64, 64)
    assert batch["visibility_mask"].shape == (4, 1, 64, 64)
    assert torch.equal(batch["input"][:, :2], batch["masked_flow"])
    assert torch.equal(batch["input"][:, 2:], batch["visibility_mask"])
    assert torch.equal(batch["masked_flow"], batch["full_flow"] * batch["visibility_mask"])
    actual = (1 - batch["visibility_mask"]).mean(dim=(1, 2, 3)).double()
    assert torch.allclose(batch["occlusion_ratio"], actual)
    assert len(batch["motion_parameters"]) == 4
    assert all(isinstance(parameters, dict) for parameters in batch["motion_parameters"])


def test_loader_reproducible_order():
    dataset = FlowDataset(num_samples=10, seed=42)
    a = make_dataloader(dataset, batch_size=3, seed=7)
    b = make_dataloader(dataset, batch_size=3, seed=7)
    assert [key for batch in a for key in batch["scene_id"]] == [
        key for batch in b for key in batch["scene_id"]]


def test_weighted_epe_and_backprop():
    prediction = torch.tensor([[[[3., 0.]], [[4., 2.]]]], requires_grad=True)
    truth = torch.zeros_like(prediction)
    visible = torch.tensor([[[[1., 0.]]]])
    breakdown = MaskedFlowLoss().breakdown(prediction, truth, visible)
    assert breakdown.visible.item() == pytest.approx(5)
    assert breakdown.occluded.item() == pytest.approx(2)
    assert breakdown.total.item() == pytest.approx(9)
    breakdown.total.backward()
    assert torch.isfinite(prediction.grad).all()


@pytest.mark.parametrize("kind", MaskedFlowLoss.KINDS)
@pytest.mark.parametrize("visibility", [0., 1.])
def test_losses_empty_regions_and_zero_gradient(kind, visibility):
    pred = torch.zeros((2, 2, 8, 8), requires_grad=True)
    truth = torch.zeros_like(pred)
    mask = torch.full((2, 1, 8, 8), visibility)
    loss = MaskedFlowLoss(kind).breakdown(pred, truth, mask)
    assert loss.total.item() == pytest.approx(0)
    loss.total.backward()
    assert torch.equal(pred.grad, torch.zeros_like(pred))
    pred = torch.ones_like(pred, requires_grad=True)
    result = MaskedFlowLoss(kind).breakdown(pred, truth, mask)
    empty_loss = result.occluded if visibility else result.visible
    assert empty_loss.item() == 0
    assert result.total.item() > 0
    result.total.backward()
    assert torch.isfinite(pred.grad).all()


@pytest.mark.parametrize("kind", MaskedFlowLoss.KINDS)
def test_exact_loss_values(kind):
    pred = torch.tensor([[[[3.]], [[4.]]]])
    expected = {"epe": 5.0, "mse": 12.5, "l1": 3.5,
                "charbonnier": math.sqrt(25 + 1e-6) - 0.001}
    result = MaskedFlowLoss(kind)(pred, torch.zeros_like(pred), torch.ones((1, 1, 1, 1)))
    assert result.item() == pytest.approx(expected[kind], rel=1e-6)


def test_metrics_valid_and_empty_regions():
    pred = torch.tensor([[[[3., 0.]], [[4., 2.]]]])
    truth = torch.zeros_like(pred)
    result = flow_metrics(pred, truth, torch.tensor([[[[1., 0.]]]]))
    assert result["overall_epe"] == pytest.approx(3.5)
    assert result["visible_epe"] == pytest.approx(5.0)
    assert result["occluded_epe"] == pytest.approx(2.0)
    assert math.isnan(flow_metrics(pred, truth, torch.ones((1, 1, 1, 2)))["occluded_epe"])
    assert math.isnan(flow_metrics(pred, truth, torch.zeros((1, 1, 1, 2)))["visible_epe"])
    assert torch.equal(angular_error_map(pred, pred), torch.zeros((1, 1, 1, 2), dtype=torch.float64))
    expected_angle = math.degrees(math.atan(5))
    assert angular_error_map(pred, truth)[0, 0, 0, 0].item() == pytest.approx(expected_angle)


def test_pixel_weighted_aggregation():
    accumulator = FlowMetricAccumulator()
    p1 = torch.tensor([[[[9., 1.]], [[0., 0.]]]])
    p2 = torch.tensor([[[[3., 3., 3., 3.]], [[0., 0., 0., 0.]]]])
    accumulator.update(p1, torch.zeros_like(p1), torch.tensor([[[[0., 1.]]]]))
    accumulator.update(p2, torch.zeros_like(p2), torch.tensor([[[[0., 0., 0., 1.]]]]))
    assert accumulator.compute()["occluded_epe"] == pytest.approx(4.5)
    assert accumulator.compute()["visible_epe"] == pytest.approx(2)
    assert accumulator.compute()["overall_epe"] == pytest.approx(22 / 6)
    assert accumulator.counts()["occluded_epe"] == 4
    accumulator.reset()
    assert math.isnan(accumulator.compute()["overall_epe"])


def test_relative_improvement_and_model_profiler():
    assert relative_epe_improvement(5, 4) == pytest.approx(20)
    assert relative_epe_improvement(5, 6) == pytest.approx(-20)
    assert math.isnan(relative_epe_improvement(0, 1))

    class SharedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Conv2d(2, 2, 3, padding=1, bias=False)

        def forward(self, x):
            return self.layer(self.layer(x))

    model = SharedModel()
    model.train()
    example = torch.ones((2, 2, 8, 8))
    metrics = profile_model(model, example, warmup=1, repeats=2)
    assert metrics["parameters"] == count_parameters(model) == 36
    assert metrics["conv_linear_macs"] == 2 * 2 * 2 * 8 * 8 * 2 * 3 * 3
    assert metrics["latency_ms_per_batch"] > 0
    assert model.training and model.layer.training


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dataset_loss_integration(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    batch = next(iter(make_dataloader(FlowDataset(num_samples=4), batch_size=4)))
    model = nn.Conv2d(3, 2, 3, padding=1).to(device)
    pred = model(batch["input"].to(device))
    target, mask = batch["full_flow"].to(device), batch["visibility_mask"].to(device)
    assert pred.shape == (4, 2, 64, 64)
    loss = MaskedFlowLoss()(pred, target, mask)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert math.isfinite(flow_metrics(pred, target, mask)["overall_epe"])

def test_worker_count_does_not_change_samples():
    dataset = FlowDataset(num_samples=4, seed=456)
    serial = next(iter(make_dataloader(dataset, batch_size=4, shuffle=False, num_workers=0)))
    parallel = next(iter(make_dataloader(dataset, batch_size=4, shuffle=False, num_workers=1)))
    assert serial["scene_id"] == parallel["scene_id"]
    assert torch.equal(serial["input"], parallel["input"])
    assert serial["motion_parameters"] == parallel["motion_parameters"]


@pytest.mark.parametrize("kind", MaskedFlowLoss.KINDS)
def test_half_precision_loss_uses_float32(kind):
    prediction = torch.zeros((1, 2, 2, 2), dtype=torch.float16, requires_grad=True)
    target = torch.full_like(prediction, 0.001)
    visibility = torch.tensor([[[[1., 0.], [0., 1.]]]], dtype=torch.float16)
    loss = MaskedFlowLoss(kind)(prediction, target, visibility)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(prediction.grad).all()