"""Validate the feedforward MT–MST hierarchy and shared decoder contract."""

import pytest
import torch

from data.dataset import FlowDataset, make_dataloader
from models import build_model, load_model_config
from models.ff_mtmst import FFMTMST, MotionDecoder, MTMSTOutput
from models.mt import MTEncoder
from models.mst import MSTEncoder
from utils.losses import MaskedFlowLoss


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ff_mtmst_forward_backward(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config = load_model_config("configs/models.yaml")["ff_mtmst"]
    model = build_model("ff_mtmst", **config).to(device)
    batch = next(iter(make_dataloader(FlowDataset(num_samples=2, seed=42), batch_size=2)))
    x = batch["input"].to(device)
    target = batch["full_flow"].to(device)
    mask = batch["visibility_mask"].to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    result = model(x, return_intermediates=True)
    assert isinstance(result, MTMSTOutput)
    assert result.prediction.shape == (2, 2, 64, 64)
    assert result.global_prediction.shape == (2, 2, 64, 64)
    assert result.mt_features.shape == (2, 32, 64, 64)
    assert result.mst_features.shape == (2, 128, 8, 8)
    assert all(torch.isfinite(tensor).all() for tensor in (
        result.prediction, result.global_prediction, result.mt_features, result.mst_features))
    with torch.no_grad():
        assert torch.allclose(model(x), result.prediction)

    result.mt_features.retain_grad()
    result.mst_features.retain_grad()
    result.global_prediction.retain_grad()
    loss = MaskedFlowLoss()(result.prediction, target, mask)
    loss.backward()
    assert torch.isfinite(loss)
    for tensor in (result.mt_features, result.mst_features, result.global_prediction):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    before = {name: next(module.parameters()).detach().clone()
              for name, module in (("mt", model.mt), ("mst", model.mst), ("decoder", model.decoder))}
    optimizer.step()
    assert all(not torch.equal(before[name], next(module.parameters()))
               for name, module in (("mt", model.mt), ("mst", model.mst), ("decoder", model.decoder)))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mt_has_strict_local_receptive_field(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    mt = MTEncoder(channels=8).to(device)
    with torch.no_grad():
        for layer in mt.local:
            if isinstance(layer, torch.nn.Conv2d):
                layer.weight.fill_(0.1)
                layer.bias.zero_()
        original = torch.zeros(1, 3, 21, 21, device=device)
        perturbed = original.clone()
        perturbed[0, 0, 10, 10] = 1
        difference = (mt(perturbed) - mt(original)).abs()
    # 两层 3×3 卷积只能影响以扰动像素为中心的 5×5 邻域。
    affected = difference.sum(dim=1)[0] > 1e-6
    expected = torch.zeros_like(affected)
    expected[8:13, 8:13] = True
    assert torch.equal(affected, expected)


def test_mst_multiscale_shapes_and_wide_dependence():
    torch.manual_seed(42)
    mst = MSTEncoder(mt_channels=8, channels=(16, 24, 32))
    features = torch.randn(1, 8, 64, 64, requires_grad=True)
    sizes = []
    hooks = [stage.register_forward_hook(
        lambda module, inputs, output: sizes.append(tuple(output.shape)))
        for stage in mst.stages]
    try:
        global_features = mst(features)
    finally:
        for hook in hooks:
            hook.remove()
    assert sizes == [(1, 16, 32, 32), (1, 24, 16, 16), (1, 32, 8, 8)]
    assert global_features.shape == (1, 32, 8, 8)
    # 粗尺度中央位置对相距很远的 MT 区域均有实际梯度依赖。
    central = global_features[:, :, 4, 4].square().sum()
    gradient = torch.autograd.grad(central, features)[0]
    assert torch.isfinite(gradient).all()
    assert gradient[..., :8, :8].abs().sum() > 0
    assert gradient[..., -8:, -8:].abs().sum() > 0


def test_global_prediction_and_local_fusion():
    torch.manual_seed(42)
    decoder = MotionDecoder(mt_channels=8, mst_channels=16, fusion_channels=8)
    mt = torch.randn(1, 8, 32, 32)
    alternative_mt = torch.zeros_like(mt)
    mst = torch.randn(1, 16, 4, 4)
    global_features, global_prediction = decoder.predict_global(mst, mt.shape[-2:])
    assert global_features.shape == (1, 8, 32, 32)
    assert global_prediction.shape == (1, 2, 32, 32)
    a, prediction_a = decoder(mt, mst, return_global=True)
    b, prediction_b = decoder(alternative_mt, mst, return_global=True)
    assert torch.allclose(prediction_a, global_prediction)
    assert torch.allclose(prediction_a, prediction_b)
    assert torch.allclose(a, decoder.fuse(mt, global_features, global_prediction))
    assert not torch.allclose(a, b)


def test_ff_uses_each_stage_once():
    model = FFMTMST(mt_channels=8, mst_channels=(16, 24, 32), fusion_channels=8)
    calls = dict.fromkeys(("mt", "mst", "decoder"), 0)

    def remember(name):
        def update(*args):
            calls[name] += 1
        return update

    hooks = [getattr(model, name).register_forward_hook(remember(name)) for name in calls]
    try:
        result = model(torch.randn(1, 3, 32, 32), return_intermediates=True)
    finally:
        for hook in hooks:
            hook.remove()
    assert result.prediction.shape == (1, 2, 32, 32)
    assert calls == {"mt": 1, "mst": 1, "decoder": 1}


@pytest.mark.parametrize("shape", [(1, 3, 31, 47), (2, 3, 65, 33), (1, 3, 2, 2)])
def test_ff_arbitrary_spatial_dimensions(shape):
    model = FFMTMST(mt_channels=8, mst_channels=(16, 24, 32), fusion_channels=8)
    with torch.no_grad():
        result = model(torch.randn(*shape), return_intermediates=True)
    assert result.prediction.shape == (shape[0], 2, *shape[-2:])
    assert result.global_prediction.shape == result.prediction.shape


def test_ff_signed_motion_output():
    model = FFMTMST(mt_channels=8, mst_channels=(16, 24, 32), fusion_channels=8)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.decoder.global_head.bias.copy_(torch.tensor([-2., 3.]))
        flow = model(torch.zeros(1, 3, 16, 16))
    assert torch.equal(flow[:, 0], torch.full((1, 16, 16), -2.0))
    assert torch.equal(flow[:, 1], torch.full((1, 16, 16), 3.0))


def test_ff_invalid_inputs_and_config():
    model = FFMTMST()
    with pytest.raises(ValueError, match="Expected input"):
        model(torch.randn(1, 2, 32, 32))
    with pytest.raises(ValueError, match="Unexpected MST input"):
        model.mst(torch.randn(1, 16, 32, 32))
    with pytest.raises(ValueError, match="channel widths"):
        FFMTMST(mt_channels=0)
    with pytest.raises(ValueError, match="channel widths"):
        FFMTMST(mst_channels=(16, 24))
    with pytest.raises(ValueError, match="channel widths"):
        FFMTMST(fusion_channels=1)


def test_ff_cuda_amp():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = FFMTMST().cuda()
    batch = next(iter(make_dataloader(FlowDataset(num_samples=2), batch_size=2)))
    with torch.autocast("cuda", dtype=torch.float16):
        prediction = model(batch["input"].cuda())
        loss = MaskedFlowLoss()(prediction, batch["full_flow"].cuda(),
                                batch["visibility_mask"].cuda())
    assert prediction.shape == (2, 2, 64, 64)
    assert prediction.dtype == torch.float16 and loss.dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters())