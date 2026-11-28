"""Unified entry point for optical flow completion models."""

from pathlib import Path

import yaml

from models.cnn import CNNBaseline
from models.convgru import ConvGRUBaseline
from models.ff_mtmst import FFMTMST
from models.pr_mtmst import PRMTMST


def build_model(name, **kwargs):
    models = {"cnn": CNNBaseline, "convgru": ConvGRUBaseline,
              "ff_mtmst": FFMTMST, "pr_mtmst": PRMTMST}
    if name not in models:
        raise ValueError(f"Unknown model: {name}")
    return models[name](**kwargs)


def load_model_config(path):
    with Path(path).open("r", encoding="utf-8") as source:
        return yaml.safe_load(source)["models"]