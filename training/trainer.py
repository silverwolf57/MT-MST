"""Unified, resumable epoch-level trainer for the four research models."""

from copy import deepcopy
import math
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from data.dataset import dataset_from_config, make_dataloader
from models import build_model
from training.checkpoint import (capture_rng, cpu_copy, load_checkpoint, restore_rng,
                                 save_checkpoint, seed_everything)
from training.config import validate_config, validate_resume_config
from training.engine import create_scheduler, run_epoch, selection_score
from training.reporting import log_epoch, plot_history, write_config, write_history
from utils.losses import MaskedFlowLoss


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(name)


def initial_progress():
    return {"epoch": 0, "best_score": math.inf, "best_epoch": 0,
            "monitor": None, "early_reference": math.inf, "bad_epochs": 0}


def update_progress(progress, epoch, monitor, score, min_delta):
    if progress["monitor"] not in (None, monitor):
        raise ValueError("Validation selection metric changed during training")
    progress["monitor"] = monitor
    progress["epoch"] = epoch
    # 最佳权重始终对应实际最低误差；早停阈值独立用于判断有意义的改进。
    improved = score < progress["best_score"]
    if improved:
        progress["best_score"], progress["best_epoch"] = score, epoch
    if score < progress["early_reference"] - min_delta:
        progress["early_reference"], progress["bad_epochs"] = score, 0
    else:
        progress["bad_epochs"] += 1
    return improved


def stopped(progress, patience):
    return patience > 0 and progress["bad_epochs"] >= patience


def make_loaders(config, device):
    settings = config["training"]
    return {
        split: make_dataloader(dataset_from_config(config["data"], split),
                               batch_size=settings["batch_size"],
                               num_workers=settings["num_workers"],
                               seed=settings["seed"] + index,
                               pin_memory=device.type == "cuda")
        for index, split in enumerate(("train", "validation"))
    }


def snapshot(config, model, optimizer, scheduler, scaler, loaders, progress, history, device):
    return {"config": deepcopy(config), "progress": deepcopy(progress),
            "history": deepcopy(history), "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state": scaler.state_dict(), "amp_enabled": scaler.is_enabled(),
            "device": str(device), "rng": capture_rng(device),
            "loader_rng": {name: loader.generator.get_state() for name, loader in loaders.items()}}


def restore(snapshot, model, optimizer, scheduler, scaler, loaders, device):
    model.load_state_dict(snapshot["model_state"])
    optimizer.load_state_dict(snapshot["optimizer_state"])
    if scheduler is not None:
        scheduler.load_state_dict(snapshot["scheduler_state"])
    if scaler.is_enabled() and snapshot["scaler_state"]:
        scaler.load_state_dict(snapshot["scaler_state"])
    for name, loader in loaders.items():
        loader.generator.set_state(snapshot["loader_rng"][name].cpu())
    # 模型、优化器、数据加载器构造均可能消耗随机数，最后再恢复全局随机状态。
    restore_rng(snapshot["rng"], device)


def fit(config, run_dir, checkpoint=None):
    validate_config(config)
    settings = config["training"]
    run_dir = Path(run_dir).resolve()
    last_path = run_dir / "checkpoints" / "last.pt"
    best_path = run_dir / "checkpoints" / "best.pt"
    resumed = checkpoint is not None
    if resumed:
        saved = checkpoint["current"]
        validate_resume_config(saved["config"], config)
        if settings["epochs"] < saved["progress"]["epoch"]:
            raise ValueError("Total epochs cannot be lower than checkpoint epoch")
        if last_path.exists():
            existing = load_checkpoint(last_path)["current"]
            if existing["progress"]["epoch"] > saved["progress"]["epoch"]:
                raise ValueError("Run directory contains a newer checkpoint; choose a new run directory")
            validate_resume_config(existing["config"], saved["config"])
        elif run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError("Resume destination is not an empty or compatible run directory")
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Run directory already contains files: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(settings["device"])
    amp = settings["amp"] and device.type == "cuda"
    seed_everything(settings["seed"], settings["deterministic"])
    model = build_model(config["model"], **config["model_options"]).to(device)
    criterion = MaskedFlowLoss(**config["loss"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    scheduler = create_scheduler(optimizer, settings["scheduler"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loaders = make_loaders(config, device)
    progress, history, best = initial_progress(), [], None

    if resumed:
        progress = deepcopy(saved["progress"])
        history = deepcopy(saved["history"])
        best = checkpoint["best"]
        # last.pt 内含最佳状态快照，换目录续训时也能完整恢复历史最佳模型。
        save_checkpoint(best_path, best, best)
        save_checkpoint(last_path, {**saved, "config": deepcopy(config)}, best)
        write_history(run_dir, history)
    write_config(run_dir, config)
    log_dir = run_dir / "tensorboard"
    had_events = log_dir.exists() and any(log_dir.glob("events.out.tfevents.*"))
    writer = None
    if settings["tensorboard"]:
        writer = SummaryWriter(str(log_dir), purge_step=progress["epoch"] + 1 if resumed and had_events else None)

    try:
        if resumed:
            if writer and not had_events:
                for row in history:
                    log_epoch(writer, row)
            restore(saved, model, optimizer, scheduler, scaler, loaders, device)

        print(f"Run: {run_dir} | model={config['model']} | device={device} | amp={amp}", flush=True)
        patience = settings["early_stopping"]["patience"]
        min_delta = settings["early_stopping"]["min_delta"]
        for epoch in range(progress["epoch"] + 1, settings["epochs"] + 1):
            if stopped(progress, patience):
                break
            lr = optimizer.param_groups[0]["lr"]
            train = run_epoch(model, loaders["train"], criterion, device,
                              optimizer=optimizer, scaler=scaler, amp=amp,
                              gradient_clip=settings["gradient_clip"])
            validation = run_epoch(model, loaders["validation"], criterion, device, amp=amp)
            monitor, score = selection_score(validation)
            improved = update_progress(progress, epoch, monitor, score, min_delta)
            # 调度器使用验证集主指标；保存的是调度之后供下一 epoch 使用的学习率。
            if scheduler is not None:
                scheduler.step(score)
            row = {"epoch": epoch, "learning_rate": lr,
                   "next_learning_rate": optimizer.param_groups[0]["lr"],
                   "selection_metric": monitor, "selection_score": score,
                   **{f"train_{key}": value for key, value in train.items()},
                   **{f"validation_{key}": value for key, value in validation.items()}}
            history.append(row)
            current = snapshot(config, model, optimizer, scheduler, scaler, loaders,
                               progress, history, device)
            if improved:
                best = cpu_copy(current)
            save_checkpoint(last_path, current, best)
            if improved:
                save_checkpoint(best_path, best, best)
            write_history(run_dir, history)
            log_epoch(writer, row)
            print(f"Epoch {epoch}/{settings['epochs']} | train loss={train['loss']:.5f}"
                  f" | validation loss={validation['loss']:.5f} | {monitor}={score:.5f}"
                  f" | lr={lr:.3g} | best epoch={progress['best_epoch']}", flush=True)
        plot_history(run_dir, history)
    finally:
        if writer is not None:
            writer.close()

    return {"run_dir": str(run_dir), "model": config["model"], "device": str(device),
            "amp_enabled": amp, "epoch": progress["epoch"], "best_epoch": progress["best_epoch"],
            "best_score": progress["best_score"], "selection_metric": progress["monitor"],
            "early_stopped": stopped(progress, settings["early_stopping"]["patience"])}