"""Unit and integration tests for the common training pipeline."""

from copy import deepcopy
import math

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from train import parse_args
from training.checkpoint import load_checkpoint
from training.config import apply_overrides, load_training_config, validate_resume_config
from training.engine import create_scheduler, run_epoch, selection_score
from training.trainer import fit, initial_progress, stopped, update_progress
from utils.losses import MaskedFlowLoss


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    yield
    torch.set_num_threads(previous)


def small_config(model="cnn", device="cpu", epochs=2, tensorboard=False):
    config = load_training_config("configs/train.yaml", model)
    config["data"].update(height=16, width=16, samples={"train": 5, "validation": 3, "test": 3})
    config["data"]["occlusion_ratios"].update(train=0.4, validation=0.4)
    options = {
        "cnn": {"channels": [4, 8, 12, 16]},
        "convgru": {"channels": [4, 8, 12], "iterations": 2},
        "ff_mtmst": {"mt_channels": 4, "mst_channels": [8, 12, 16], "fusion_channels": 4},
        "pr_mtmst": {"mt_channels": 4, "mst_channels": [8, 12, 16],
                     "fusion_channels": 4, "iterations": 2, "feedback_scale": 0.25},
    }
    config["model_options"] = options[model]
    config["training"].update(device=device, epochs=epochs, batch_size=2, tensorboard=tensorboard,
                              deterministic=(device == "cpu"))
    return config


def test_shared_yaml_and_cli_overrides():
    args = parse_args(["--model", "convgru", "--epochs", "3", "--batch-size", "4",
                       "--lr", "0.002", "--seed", "123", "--iterations", "8",
                       "--train-samples", "20", "--val-samples", "6",
                       "--occlusion-ratio", "0.5", "--no-amp"])
    config = apply_overrides(load_training_config("configs/train.yaml", args.model), args)
    assert config["model"] == "convgru"
    assert config["model_options"]["iterations"] == 8
    assert config["data"]["samples"]["train"] == 20
    assert config["data"]["samples"]["validation"] == 6
    assert config["data"]["occlusion_ratios"]["train"] == 0.5
    assert config["data"]["seed"] == 42 and config["training"]["seed"] == 123
    assert config["training"]["learning_rate"] == 0.002
    assert config["training"]["epochs"] == 3 and config["training"]["batch_size"] == 4
    assert config["training"]["amp"] is False


def test_resume_rejects_changed_experimental_configuration():
    config = small_config()
    allowed = deepcopy(config)
    allowed["training"].update(epochs=10, device="cuda", num_workers=1)
    validate_resume_config(config, allowed)
    modified = deepcopy(config)
    modified["data"]["seed"] = 123
    with pytest.raises(ValueError, match="Resume configuration"):
        validate_resume_config(config, modified)
    modified = deepcopy(config)
    modified["training"]["learning_rate"] = 0.02
    with pytest.raises(ValueError, match="Resume configuration"):
        validate_resume_config(config, modified)


def test_epoch_loss_aggregation_and_missing_regions():
    class IdentityFlow(torch.nn.Module):
        def forward(self, x):
            return x[:, :2]

    def batch(values, mask):
        flow = torch.tensor(values, dtype=torch.float32).reshape(1, 1, 1, -1)
        target = torch.cat((torch.zeros_like(flow), torch.zeros_like(flow)), dim=1)
        visible = torch.tensor(mask, dtype=torch.float32).reshape(1, 1, 1, -1)
        x = torch.cat((flow, torch.zeros_like(flow), visible), dim=1)
        return {"input": x, "full_flow": target, "visibility_mask": visible}

    model = IdentityFlow()
    criterion = MaskedFlowLoss()
    result = run_epoch(model, [batch([1, 3], [1, 0]),
                               batch([5, 5, 9], [1, 1, 0])], criterion, torch.device("cpu"))
    assert result["visible_loss"] == pytest.approx(11 / 3)
    assert result["occluded_loss"] == pytest.approx(6)
    assert result["loss"] == pytest.approx(11 / 3 + 12)
    assert result["overall_epe"] == pytest.approx(23 / 5)
    assert selection_score(result) == ("occluded_epe", 6.0)
    visible = run_epoch(model, [batch([1, 3], [1, 1])], criterion, torch.device("cpu"))
    assert math.isnan(visible["occluded_epe"])
    assert visible["occluded_loss"] == 0
    assert selection_score(visible) == ("overall_epe", 2.0)
    assert not model.training


def test_scheduler_and_early_stopping():
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([parameter], lr=0.001)
    scheduler = create_scheduler(optimizer, {"kind": "plateau", "patience": 0,
                                             "factor": 0.5, "min_lr": 1e-6})
    scheduler.step(1.0)
    scheduler.step(2.0)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0005)
    progress = initial_progress()
    assert update_progress(progress, 1, "occluded_epe", 5.0, 0.1)
    assert update_progress(progress, 2, "occluded_epe", 4.95, 0.1)
    assert progress["best_epoch"] == 2 and progress["bad_epochs"] == 1
    assert not update_progress(progress, 3, "occluded_epe", 5.1, 0.1)
    assert stopped(progress, 2)
    assert not stopped(progress, 0)


def test_cpu_checkpoint_resume_exact_and_tensorboard(tmp_path):
    config = small_config(tensorboard=True)
    continuous_dir = tmp_path / "continuous"
    split_dir = tmp_path / "split"
    fit(config, continuous_dir)
    prefix = deepcopy(config)
    prefix["training"]["epochs"] = 1
    fit(prefix, split_dir)
    checkpoint = load_checkpoint(split_dir / "checkpoints" / "last.pt")
    assert checkpoint["current"]["progress"]["epoch"] == 1
    fit(config, split_dir, checkpoint)
    a = load_checkpoint(continuous_dir / "checkpoints" / "last.pt")["current"]
    b = load_checkpoint(split_dir / "checkpoints" / "last.pt")["current"]
    assert a["progress"] == b["progress"]
    assert a["history"] == b["history"]
    assert a["scheduler_state"] == b["scheduler_state"]
    for name, tensor in a["model_state"].items():
        assert torch.equal(tensor, b["model_state"][name])
    assert a["optimizer_state"]["param_groups"] == b["optimizer_state"]["param_groups"]
    for key, state in a["optimizer_state"]["state"].items():
        for field, value in state.items():
            other = b["optimizer_state"]["state"][key][field]
            assert torch.equal(value, other) if isinstance(value, torch.Tensor) else value == other
    for name, state in a["loader_rng"].items():
        assert torch.equal(state, b["loader_rng"][name])
    assert torch.equal(a["rng"]["torch"], b["rng"]["torch"])
    best = load_checkpoint(split_dir / "checkpoints" / "best.pt")["current"]
    assert best["progress"]["epoch"] == b["progress"]["best_epoch"]

    events = EventAccumulator(str(split_dir / "tensorboard")).Reload()
    assert [event.step for event in events.Scalars("validation/occluded_epe")] == [1, 2]
    assert [event.step for event in events.Scalars("training/learning_rate")] == [1, 2]
    for name in ("config.yaml", "history.csv", "history.json", "learning_curves.png", "learning_curves.pdf"):
        assert (split_dir / name).stat().st_size > 0


def test_resume_best_into_new_directory(tmp_path):
    config = small_config(epochs=1)
    original = tmp_path / "original"
    fit(config, original)
    best = load_checkpoint(original / "checkpoints" / "best.pt")
    extended = deepcopy(config)
    extended["training"]["epochs"] = 2
    result = fit(extended, tmp_path / "fork", best)
    assert result["epoch"] == 2
    resumed = load_checkpoint(tmp_path / "fork" / "checkpoints" / "last.pt")
    assert len(resumed["current"]["history"]) == 2
    assert resumed["best"]["progress"]["epoch"] == resumed["current"]["progress"]["best_epoch"]


@pytest.mark.parametrize("model", ["cnn", "convgru", "ff_mtmst", "pr_mtmst"])
def test_all_models_cuda_training_and_amp_checkpoint(tmp_path, model):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config = small_config(model=model, device="cuda", epochs=1)
    config["data"]["samples"]["train"] = 8
    run_dir = tmp_path / model
    result = fit(config, run_dir)
    assert result["amp_enabled"] and result["epoch"] == 1
    checkpoint = load_checkpoint(run_dir / "checkpoints" / "last.pt")
    current = checkpoint["current"]
    assert current["scaler_state"] and current["amp_enabled"]
    row = current["history"][0]
    assert math.isfinite(row["validation_occluded_epe"])
    assert row["train_optimizer_steps"] > 0
    assert row["train_optimizer_steps"] + row["train_skipped_steps"] == 4
    assert (run_dir / "checkpoints" / "best.pt").exists()
    assert all(torch.isfinite(value).all() for value in current["model_state"].values())
    if model == "pr_mtmst":
        old_scale = current["scaler_state"]["scale"]
        extended = deepcopy(config)
        extended["training"]["epochs"] = 2
        fit(extended, run_dir, checkpoint)
        resumed = load_checkpoint(run_dir / "checkpoints" / "last.pt")["current"]
        assert resumed["progress"]["epoch"] == 2
        assert resumed["scaler_state"]["scale"] <= old_scale
        assert resumed["history"][0] == row