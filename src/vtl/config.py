"""Typed YAML configuration."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    root: str = "data/cat_dog"
    image_size: int = 224
    batch_size: int = 32
    val_split: float = 0.2
    seed: int = 42
    use_class_weight: bool = True


@dataclass
class TrainConfig:
    backbones: list[str] = field(default_factory=lambda: ["vgg16", "resnet50", "mobilenetv3", "efficientnetb0", "convnext_tiny"])
    modes: list[str] = field(default_factory=lambda: ["frozen", "partial", "full"])
    unfreeze_ratio: float = 0.3
    epochs_head: int = 10
    epochs_finetune: int = 10
    lr_head: float = 1e-3
    lr_finetune: float = 1e-5
    dropout: float = 0.3
    label_smoothing: float = 0.1
    output_dir: str = "runs"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(data=DataConfig(**raw.get("data", {})), train=TrainConfig(**raw.get("train", {})))
