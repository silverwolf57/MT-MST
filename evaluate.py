"""Evaluate a saved flow-completion model on an explicitly selected split."""

import argparse
import json
import math
from pathlib import Path

from data.dataset import dataset_from_config, make_dataloader
from models import build_model
from training.checkpoint import load_checkpoint
from training.engine import run_epoch
from training.trainer import resolve_device
from utils.losses import MaskedFlowLoss
from utils.metrics import count_parameters


def json_ready(value):
    """Convert unavailable metrics to JSON null without changing finite values."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def evaluate_checkpoint(checkpoint_path, split="test", device="auto", batch_size=None,
                        num_samples=None, occlusion_ratio=None, mask_types=None, amp=False):
    checkpoint = load_checkpoint(checkpoint_path)["current"]
    config = checkpoint["config"]
    device = resolve_device(device)
    model = build_model(config["model"], **config["model_options"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    overrides = {}
    if num_samples is not None:
        overrides["num_samples"] = num_samples
    if occlusion_ratio is not None:
        overrides["occlusion_ratio"] = occlusion_ratio
    if mask_types is not None:
        overrides["mask_types"] = mask_types
    # 仅改变明确指定的测试条件；完整场景仍由 checkpoint 的独立数据种子与 split 决定。
    dataset = dataset_from_config(config["data"], split, **overrides)
    training = config["training"]
    batch_size = training["batch_size"] if batch_size is None else batch_size
    loader = make_dataloader(dataset, batch_size=batch_size, shuffle=False,
                             num_workers=training["num_workers"], pin_memory=device.type == "cuda")
    use_amp = amp and device.type == "cuda"
    metrics = run_epoch(model, loader, MaskedFlowLoss(**config["loss"]), device, amp=use_amp)
    result = {
        "model": config["model"], "model_options": config["model_options"],
        "checkpoint": Path(checkpoint_path).as_posix(),
        "checkpoint_epoch": checkpoint["progress"]["epoch"],
        "split": split, "samples": len(dataset), "data_seed": dataset.seed,
        "occlusion_range": list(dataset.ratio_range), "mask_types": list(dataset.mask_types),
        "device": str(device), "amp": use_amp, "batch_size": batch_size,
        "parameters": count_parameters(model), "metrics": metrics,
    }
    return json_ready(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--occlusion-ratio", type=float)
    parser.add_argument("--mask-types", nargs="+")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    result = evaluate_checkpoint(args.checkpoint, args.split, args.device, args.batch_size,
                                 args.samples, args.occlusion_ratio, args.mask_types, args.amp)
    serialized = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
    print(serialized)
    return result


if __name__ == "__main__":
    main()