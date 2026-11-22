"""Validate both baselines against the shared data and loss contract."""

import pytest
import torch

from data.dataset import FlowDataset, make_dataloader
from models import build_model, load_model_config
from models.convgru import ConvGRUBaseline, ConvGRUCell, RecurrentOutput
from utils.losses import MaskedFlowLoss
from utils.metrics import count_parameters, profile_model


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("name", ["cnn", "convgru"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_baseline_forward_backward_optimizer(name, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config = load_model_config("configs/models.yaml")
    model = build_model(name, **config[name]).to(device)
    loader = make_dataloader(FlowDataset(num_samples=2, seed=42), batch_size=2)
    batch = next(iter(loader))
    x = batch["input"].to(device)
    target = batch["full_flow"].to(device)
    mask = batch["visibility_mask"].to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    prediction = model(x)
    assert prediction.shape == (2, 2, 64, 64)
    assert prediction.device == x.device
    assert torch.isfinite(prediction).all()
    loss = MaskedFlowLoss()(prediction, target, mask)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters())
    assert any(p.grad.abs().sum() > 0 for p in model.parameters())
    before = next(model.parameters()).detach().clone()
    optimizer.step()
    assert not torch.equal(before, next(model.parameters()))


@pytest.mark.parametrize("name", ["cnn", "convgru"])
def test_non_square_and_odd_spatial_sizes(name):
    model = build_model(name)
    x = torch.randn(1, 3, 31, 47)
    with torch.no_grad():
        assert model(x).shape == (1, 2, 31, 47)


@pytest.mark.parametrize("name", ["cnn", "convgru"])
def test_invalid_input_shape(name):
    model = build_model(name)
    with pytest.raises(ValueError, match="Expected input"):
        model(torch.zeros(1, 2, 64, 64))
    with pytest.raises(ValueError, match="Expected input"):
        model(torch.zeros(3, 64, 64))


def test_model_factory_and_configuration():
    config = load_model_config("configs/models.yaml")
    assert build_model("convgru", **config["convgru"]).iterations == 4
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("unrecognized")
    with pytest.raises(ValueError, match="channel widths"):
        build_model("cnn", channels=(8, 16))
    with pytest.raises(ValueError, match="channel widths"):
        build_model("convgru", channels=(8, 0, 16))


def test_convgru_cell_formula_and_zero_state():
    cell = ConvGRUCell(input_channels=2, hidden_channels=3)
    with torch.no_grad():
        for parameter in cell.parameters():
            parameter.zero_()
    encoded = torch.ones(2, 2, 7, 9)
    hidden = torch.full((2, 3, 7, 9), 0.25)
    # 门参数为零时 reset=update=0.5 且 candidate=0，状态应衰减一半。
    assert torch.equal(cell(encoded), torch.zeros_like(hidden))
    assert torch.equal(cell(encoded, hidden), 0.5 * hidden)
    with pytest.raises(ValueError, match="hidden state"):
        cell(encoded, torch.zeros(2, 2, 7, 9))


@pytest.mark.parametrize("iterations", [1, 2, 4, 8])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_convgru_intermediates_and_shared_weights(iterations, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    # 默认架构的隐状态为 96×16×16，所有迭代共用同一个 cell。
    model = ConvGRUBaseline().to(device)
    x = torch.randn(1, 3, 64, 64, device=device)
    count_before = count_parameters(model)
    calls = []
    hook = model.cell.register_forward_hook(lambda *args: calls.append(1))
    with torch.no_grad():
        result = model(x, iterations=iterations, return_intermediates=True)
    hook.remove()
    assert len(calls) == iterations
    assert isinstance(result, RecurrentOutput)
    assert len(result.predictions) == len(result.hidden_states) == iterations
    assert result.prediction is result.predictions[-1]
    assert all(y.shape == (1, 2, 64, 64) for y in result.predictions)
    assert all(h.shape == (1, 96, 16, 16) for h in result.hidden_states)
    assert all(torch.isfinite(h).all() and h.abs().max() <= 1.00001
               for h in result.hidden_states)
    assert torch.allclose(result.prediction, model(x, iterations=iterations))
    assert count_parameters(model) == count_before


def test_convgru_prefix_consistency_and_independent_calls():
    model = ConvGRUBaseline(channels=(8, 16, 24)).eval()
    x = torch.randn(1, 3, 24, 32)
    with torch.no_grad():
        first = model(x, iterations=2, return_intermediates=True)
        model(torch.randn_like(x), iterations=4)
        second = model(x, iterations=8, return_intermediates=True)
    for index in range(2):
        assert torch.allclose(first.predictions[index], second.predictions[index])
        assert torch.allclose(first.hidden_states[index], second.hidden_states[index])
    assert count_parameters(ConvGRUBaseline(iterations=1)) == count_parameters(
        ConvGRUBaseline(iterations=8))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_convgru_gradient_reaches_early_state(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = ConvGRUBaseline(channels=(8, 16, 24), iterations=4).to(device)
    result = model(torch.randn(1, 3, 32, 32, device=device), return_intermediates=True)
    first = result.hidden_states[0]
    first.retain_grad()
    result.prediction.square().mean().backward()
    assert first.grad is not None
    assert torch.isfinite(first.grad).all()
    assert first.grad.abs().sum() > 0


@pytest.mark.parametrize("iterations", [0, -1, 1.5, True])
def test_convgru_rejects_invalid_iterations(iterations):
    with pytest.raises(ValueError, match="positive integer"):
        ConvGRUBaseline(iterations=iterations)
    model = ConvGRUBaseline(channels=(8, 16, 24))
    with pytest.raises(ValueError, match="positive integer"):
        model(torch.zeros(1, 3, 16, 16), iterations=iterations)


@pytest.mark.parametrize("name", ["cnn", "convgru"])
def test_baseline_cuda_amp(name):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = build_model(name).cuda()
    sample = next(iter(make_dataloader(FlowDataset(num_samples=2), batch_size=2)))
    x = sample["input"].cuda()
    target = sample["full_flow"].cuda()
    mask = sample["visibility_mask"].cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        prediction = model(x)
        loss = MaskedFlowLoss()(prediction, target, mask)
    assert prediction.shape == (2, 2, 64, 64)
    assert prediction.dtype == torch.float16
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters())


def test_convgru_macs_increases_with_iterations():
    model = ConvGRUBaseline(channels=(8, 16, 24), iterations=1)
    x = torch.randn(1, 3, 16, 16)
    once = profile_model(model, x, warmup=0, repeats=1)
    model.iterations = 4
    repeated = profile_model(model, x, warmup=0, repeats=1)
    assert repeated["parameters"] == once["parameters"]
    assert repeated["conv_linear_macs"] > once["conv_linear_macs"]