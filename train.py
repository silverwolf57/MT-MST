"""Train or resume any supported masked optical flow completion model."""

import argparse
from datetime import datetime
import json
from pathlib import Path

from training.checkpoint import load_checkpoint
from training.config import apply_overrides, load_training_config
from training.trainer import fit


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Training YAML (default: configs/train.yaml)")
    parser.add_argument("--model", choices=("cnn", "convgru", "ff_mtmst", "pr_mtmst"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--learning-rate", "--lr", type=float)
    parser.add_argument("--seed", type=int, help="Training/model and loader seed")
    parser.add_argument("--data-seed", type=int, help="Independent complete-scene seed")
    parser.add_argument("--train-samples", type=int)
    parser.add_argument("--val-samples", type=int)
    parser.add_argument("--test-samples", type=int)
    parser.add_argument("--occlusion-ratio", type=float, help="Fixed training/validation occlusion")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--run-dir", help="Directory for checkpoints, metrics, and TensorBoard")
    parser.add_argument("--resume", help="Last or best training checkpoint")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    checkpoint = load_checkpoint(args.resume) if args.resume else None
    if checkpoint is not None:
        if args.config:
            raise ValueError("Resume uses the resolved config saved in the checkpoint")
        config = checkpoint["current"]["config"]
    else:
        config = load_training_config(args.config or "configs/train.yaml", args.model)
    config = apply_overrides(config, args)

    if args.run_dir:
        run_dir = Path(args.run_dir)
    elif args.resume and Path(args.resume).name == "last.pt" and Path(args.resume).parent.name == "checkpoints":
        run_dir = Path(args.resume).resolve().parent.parent
    else:
        # 默认每次新实验创建独立目录，避免覆盖已存在的研究结果。
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run_dir = Path("runs") / config["model"] / f"seed_{config['training']['seed']}_{stamp}"
    result = fit(config, run_dir, checkpoint)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()