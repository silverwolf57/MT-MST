"""Load the shared research configuration and apply explicit CLI overrides."""

from copy import deepcopy
import math
from pathlib import Path

import yaml


def read_yaml(path):
    with Path(path).open("r", encoding="utf-8") as source:
        result = yaml.safe_load(source)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a configuration mapping: {path}")
    return result


def load_training_config(path, model_name=None):
    path = Path(path)
    settings = read_yaml(path)
    if "model_options" in settings:
        if model_name is not None and model_name != settings["model"]:
            raise ValueError("Resolved config only contains the selected model")
        return settings
    data = read_yaml(path.parent / settings["data_config"])
    models = read_yaml(path.parent / settings["model_config"])["models"]
    name = model_name or settings["model"]
    if name not in models:
        raise ValueError(f"Model {name} missing from model configuration")
    return {"model": name, "model_options": deepcopy(models[name]),
            "data": deepcopy(data["data"]), "loss": deepcopy(data["loss"]),
            "training": deepcopy(settings["training"])}


def apply_overrides(config, args):
    config = deepcopy(config)
    if args.model is not None and args.model != config["model"]:
        raise ValueError("Requested model does not match the resolved configuration")
    training = config["training"]
    data = config["data"]
    for key in ("device", "epochs", "batch_size", "num_workers", "learning_rate",
                "seed", "amp", "tensorboard", "deterministic"):
        value = getattr(args, key, None)
        if value is not None:
            training[key] = value
    if args.data_seed is not None:
        data["seed"] = args.data_seed
    for split, value in (("train", args.train_samples), ("validation", args.val_samples),
                         ("test", args.test_samples)):
        if value is not None:
            data["samples"][split] = value
    if args.occlusion_ratio is not None:
        for split in ("train", "validation"):
            data["occlusion_ratios"][split] = args.occlusion_ratio
    if args.iterations is not None:
        if config["model"] not in ("convgru", "pr_mtmst"):
            raise ValueError("iterations is only supported by recurrent models")
        config["model_options"]["iterations"] = args.iterations
    validate_config(config)
    return config


def validate_config(config):
    training = config["training"]
    for key in ("epochs", "batch_size"):
        if type(training[key]) is not int or training[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("seed", "num_workers"):
        if type(training[key]) is not int or training[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if training["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    for key in ("amp", "tensorboard", "deterministic"):
        if type(training[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    for key in ("learning_rate", "weight_decay", "gradient_clip"):
        if not math.isfinite(training[key]) or training[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if training["learning_rate"] == 0:
        raise ValueError("learning_rate must be positive")
    scheduler = training["scheduler"]
    if scheduler["kind"] not in ("plateau", "none"):
        raise ValueError("Unknown scheduler kind")
    if scheduler["kind"] == "plateau":
        if not 0 < scheduler["factor"] < 1 or type(scheduler["patience"]) is not int or scheduler["patience"] < 0:
            raise ValueError("Invalid plateau scheduler factor or patience")
        if not 0 <= scheduler["min_lr"] <= training["learning_rate"]:
            raise ValueError("Invalid minimum learning rate")
    stopping = training["early_stopping"]
    if (type(stopping["patience"]) is not int or stopping["patience"] < 0
            or not math.isfinite(stopping["min_delta"]) or stopping["min_delta"] < 0):
        raise ValueError("Invalid early stopping settings")


def validate_resume_config(saved, requested):
    # 续训时保留训练轨迹相关配置；只允许延长总 epoch 与调整运行环境。
    permitted = {"epochs", "device", "num_workers", "tensorboard"}
    a, b = deepcopy(saved), deepcopy(requested)
    for key in permitted:
        a["training"].pop(key)
        b["training"].pop(key)
    if a != b:
        raise ValueError("Resume configuration changes model, data, loss, or training settings")