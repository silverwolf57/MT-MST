"""Verify the PR-MTMST feedback equation and recurrent execution contract."""

import pytest
import torch

from data.dataset import FlowDataset, make_dataloader
from models import build_model, load_model_config
from models.ff_mtmst import FFMTMST
from models.pr_mtmst import PRMTMST, FeedbackUpdate, PredictiveOutput, visible_prediction_error
from utils.losses import MaskedFlowLoss
from utils.metrics import count_parameters, profile_model


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    yield
    torch.set_num_threads(previous)


def sample_batch(num_samples=2):
    dataset = FlowDataset(num_samples=num_samples, seed=42, occlusion_ratio=0.5)
    return next(iter(make_dataloader(dataset, batch_size=num_samples, shuffle=False)))


def test_explicit_visible_error_and_prediction_gradient():
    observed = torch.tensor([[[[3.0, -50.0]], [[-4.0, 50.0]]]])
    prediction = torch.tensor([[[[1.0, 8.0]], [[2.0, -9.0]]]], requires_grad=True)
    mask = torch.tensor([[[[1.0, 0.0]]]])
    error = visible_prediction_error(observed, prediction, mask)
    assert torch.equal(error, torch.tensor([[[[2.0, 0.0]], [[-6.0, 0.0]]]]))
    error.sum().backward()
    # 即使缺失位置的占位值非零，显式误差及其相对 P 的梯度都严格为零。
    assert torch.equal(prediction.grad, -mask.expand_as(prediction))


@pytest.mark.parametrize("iterations", [1, 2, 4, 8])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_recurrent_steps_error_and_gradient(iterations, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = PRMTMST(iterations=iterations).to(device)
    batch = sample_batch(num_samples=1)
    x = batch["input"].to(device)
    target = batch["full_flow"].to(device)
    mask = batch["visibility_mask"].to(device)
    result = model(x, return_intermediates=True)
    assert isinstance(result, PredictiveOutput)
    assert len(result.steps) == iterations + 1
    assert result.prediction is result.steps[-1].reconstruction
    assert result.global_prediction is result.steps[-1].global_prediction
    assert result.prediction_error is result.steps[-1].prediction_error

    for step in result.steps:
        assert step.mt_features.shape == (1, 32, 64, 64)
        assert step.mst_features.shape == (1, 128, 8, 8)
        assert step.global_prediction.shape == step.reconstruction.shape == (1, 2, 64, 64)
        assert step.prediction_error.shape == (1, 2, 64, 64)
        assert all(torch.isfinite(tensor).all() for tensor in (
            step.mt_features, step.mst_features, step.global_prediction,
            step.prediction_error, step.reconstruction))
        assert torch.equal(step.prediction_error, mask * (x[:, :2] - step.global_prediction))
        assert torch.count_nonzero(step.prediction_error * (1 - mask)) == 0

    for before, after in zip(result.steps[:-1], result.steps[1:]):
        assert (after.mt_features - before.mt_features).abs().max() <= model.feedback.scale + 1e-5

    first = result.steps[0]
    first.mt_features.retain_grad()
    first.prediction_error.retain_grad()
    first.global_prediction.retain_grad()
    loss = MaskedFlowLoss()(result.prediction, target, mask)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    for tensor in (first.mt_features, first.prediction_error, first.global_prediction):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0
    with torch.no_grad():
        assert torch.allclose(model(x), result.prediction, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_zero_feedback_matches_ff_mtmst(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(123)
    ff = FFMTMST().to(device)
    torch.manual_seed(123)
    pr = PRMTMST().to(device)
    for name, value in ff.state_dict().items():
        assert torch.equal(value, pr.state_dict()[name])
    assert set(pr.state_dict()) - set(ff.state_dict()) == {
        name for name in pr.state_dict() if name.startswith("feedback.")
    }
    x = sample_batch(num_samples=1)["input"].to(device)
    with torch.no_grad():
        a = ff(x, return_intermediates=True)
        b = pr(x, iterations=0, return_intermediates=True)
        assert len(b.steps) == 1
        assert torch.equal(a.prediction, b.prediction)
        assert torch.equal(a.global_prediction, b.global_prediction)
        assert torch.equal(a.mt_features, b.mt_features)
        assert torch.equal(a.mst_features, b.mst_features)
        assert torch.equal(pr(x, iterations=0), ff(x))


def test_recurrent_call_counts_and_default_decoder_cost():
    model = PRMTMST(mt_channels=8, mst_channels=(16, 24, 32), fusion_channels=8)
    modules = {"mt": model.mt, "mst": model.mst, "feedback": model.feedback,
               "predict": model.decoder.global_head, "fuse": model.decoder.fusion}
    calls = dict.fromkeys(modules, 0)

    def remember(name):
        def update(*args):
            calls[name] += 1
        return update

    hooks = [module.register_forward_hook(remember(name)) for name, module in modules.items()]
    x = torch.randn(1, 3, 32, 32)
    try:
        with torch.no_grad():
            model(x, iterations=4)
            assert calls == {"mt": 1, "mst": 5, "feedback": 4, "predict": 5, "fuse": 1}
            for name in calls:
                calls[name] = 0
            model(x, iterations=4, return_intermediates=True)
            assert calls == {"mt": 1, "mst": 5, "feedback": 4, "predict": 5, "fuse": 5}
    finally:
        for hook in hooks:
            hook.remove()


def test_feedback_exact_update_and_prefix_consistency():
    torch.manual_seed(42)
    model = PRMTMST(mt_channels=8, mst_channels=(16, 24, 32), fusion_channels=8).eval()
    x = torch.randn(1, 3, 32, 48)
    x[:, 2:] = (x[:, 2:] > 0).float()
    x[:, :2] *= x[:, 2:]
    with torch.no_grad():
        prefix = model(x, iterations=2, return_intermediates=True)
        model(torch.randn_like(x), iterations=4)
        long = model(x, iterations=8, return_intermediates=True)
        first = long.steps[0]
        delta = model.feedback(first.mt_features, first.mt_features, first.global_prediction,
                               first.prediction_error, x[:, 2:])
        assert torch.allclose(long.steps[1].mt_features, first.mt_features + delta)
        for a, b in zip(prefix.steps, long.steps):
            assert torch.allclose(a.mt_features, b.mt_features)
            assert torch.allclose(a.global_prediction, b.global_prediction)
            assert torch.allclose(a.reconstruction, b.reconstruction)
        assert not torch.allclose(long.steps[0].mt_features, long.steps[-1].mt_features)


@pytest.mark.parametrize("visible", [0.0, 1.0])
def test_extreme_visibility_and_signed_prediction(visible):
    model = PRMTMST(mt_channels=8, mst_channels=(16, 24, 32), fusion_channels=8)
    x = torch.randn(1, 3, 24, 32)
    x[:, 2:] = visible
    x[:, :2] *= visible
    with torch.no_grad():
        result = model(x, iterations=4, return_intermediates=True)
    assert torch.isfinite(result.prediction).all()
    for step in result.steps:
        assert torch.equal(step.prediction_error, visible * (x[:, :2] - step.global_prediction))
        if visible == 0:
            assert torch.count_nonzero(step.prediction_error) == 0


@pytest.mark.parametrize("shape", [(1, 3, 31, 47), (2, 3, 65, 33)])
def test_pr_non_square_spatial_dimensions(shape):
    model = PRMTMST(mt_channels=8, mst_channels=(16, 24, 32), fusion_channels=8, iterations=2)
    with torch.no_grad():
        result = model(torch.randn(*shape), return_intermediates=True)
    assert result.prediction.shape == (shape[0], 2, *shape[-2:])
    assert all(step.prediction_error.shape == result.prediction.shape for step in result.steps)


@pytest.mark.parametrize("iterations", [-1, 1.5, True])
def test_invalid_iterations(iterations):
    with pytest.raises(ValueError, match="nonnegative integer"):
        PRMTMST(iterations=iterations)
    model = PRMTMST(mt_channels=8, mst_channels=(16, 24, 32), fusion_channels=8)
    with pytest.raises(ValueError, match="nonnegative integer"):
        model(torch.zeros(1, 3, 16, 16), iterations=iterations)


@pytest.mark.parametrize("scale", [0.0, -0.1, 1.1, float("nan")])
def test_invalid_feedback_scale(scale):
    with pytest.raises(ValueError, match="feedback scale"):
        FeedbackUpdate(scale=scale)


def test_pr_cuda_optimizer_and_amp():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config = load_model_config("configs/models.yaml")["pr_mtmst"]
    model = build_model("pr_mtmst", **config).cuda()
    batch = sample_batch()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = {name: next(module.parameters()).detach().clone()
              for name, module in (("mt", model.mt), ("mst", model.mst),
                                   ("decoder", model.decoder), ("feedback", model.feedback))}
    with torch.autocast("cuda", dtype=torch.float16):
        prediction = model(batch["input"].cuda())
        loss = MaskedFlowLoss()(prediction, batch["full_flow"].cuda(),
                                batch["visibility_mask"].cuda())
    assert prediction.shape == (2, 2, 64, 64) and prediction.dtype == torch.float16
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert all(not torch.equal(before[name], next(module.parameters()))
               for name, module in (("mt", model.mt), ("mst", model.mst),
                                    ("decoder", model.decoder), ("feedback", model.feedback)))


def test_parameter_sharing_and_linear_mac_cost():
    model = PRMTMST(mt_channels=8, mst_channels=(16, 24, 32), fusion_channels=8)
    x = torch.randn(1, 3, 16, 16)
    params = count_parameters(model)
    results = []
    for steps in (0, 1, 2, 4, 8):
        model.iterations = steps
        result = profile_model(model, x, warmup=0, repeats=1)
        assert result["parameters"] == params
        results.append(result["conv_linear_macs"])
    unit = results[1] - results[0]
    assert unit > 0
    assert results == [results[0] + unit * steps for steps in (0, 1, 2, 4, 8)]