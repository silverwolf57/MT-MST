"""Persist epoch metrics, TensorBoard scalars, and real training curves."""

import csv
import json
import math
import os
from pathlib import Path

import yaml


def atomic_text(path, contents):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(contents, encoding="utf-8")
    os.replace(temporary, path)


def write_config(run_dir, config):
    atomic_text(Path(run_dir) / "config.yaml", yaml.safe_dump(config, sort_keys=False))


def write_history(run_dir, history):
    run_dir = Path(run_dir)
    # JSON 用 null、CSV 用空字段表示不适用的指标，而非将缺失区域 EPE 写作 0。
    rows = [{key: None if isinstance(value, float) and not math.isfinite(value) else value
             for key, value in row.items()} for row in history]
    atomic_text(run_dir / "history.json", json.dumps(rows, indent=2, allow_nan=False))
    if rows:
        path = run_dir / "history.csv"
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as source:
            writer = csv.DictWriter(source, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)


def log_epoch(writer, row):
    if writer is None:
        return
    epoch = row["epoch"]
    for key, value in row.items():
        if key.startswith(("train_", "validation_")) and math.isfinite(value):
            section, metric = key.split("_", 1)
            writer.add_scalar(f"{section}/{metric}", value, epoch)
    writer.add_scalar("training/learning_rate", row["learning_rate"], epoch)
    writer.add_scalar("training/next_learning_rate", row["next_learning_rate"], epoch)
    writer.add_scalar("selection/score", row["selection_score"], epoch)
    writer.flush()


def plot_history(run_dir, history):
    if not history:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for split, label in (("train", "Train"), ("validation", "Validation")):
        for axis, metric in zip(axes, ("loss", "occluded_epe")):
            axis.plot(epochs, [row[f"{split}_{metric}"] for row in history],
                      marker="o", markersize=3, label=label)
    for axis, ylabel in zip(axes, ("Weighted loss", "Occluded EPE (px/frame)")):
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.legend()
        axis.set_xticks(epochs if len(epochs) <= 10 else axis.get_xticks())
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(Path(run_dir) / f"learning_curves.{extension}", dpi=180)
    plt.close(fig)