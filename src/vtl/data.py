"""Folder-structured dataset loading (root/class_x/*.jpg) with augmentation and class weights."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from vtl.config import DataConfig

AUTOTUNE = tf.data.AUTOTUNE


def build_augmentation() -> keras.Sequential:
    return keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal"),
            keras.layers.RandomRotation(0.1),
            keras.layers.RandomZoom(0.15),
            keras.layers.RandomTranslation(0.1, 0.1),
            keras.layers.RandomContrast(0.2),
        ],
        name="augmentation",
    )


def load_datasets(cfg: DataConfig) -> tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    common = dict(
        directory=cfg.root,
        image_size=(cfg.image_size, cfg.image_size),
        batch_size=cfg.batch_size,
        validation_split=cfg.val_split,
        seed=cfg.seed,
        label_mode="int",
    )
    train = keras.utils.image_dataset_from_directory(subset="training", shuffle=True, **common)
    val = keras.utils.image_dataset_from_directory(subset="validation", shuffle=False, **common)
    class_names = list(train.class_names)
    return train.cache().prefetch(AUTOTUNE), val.cache().prefetch(AUTOTUNE), class_names


def compute_class_weight(root: str | Path, class_names: list[str]) -> dict[int, float]:
    """Inverse-frequency class weights: n_samples / (n_classes * count_c)."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    counts = Counter({i: sum(1 for p in (Path(root) / c).rglob("*") if p.suffix.lower() in exts) for i, c in enumerate(class_names)})
    total, k = sum(counts.values()), len(class_names)
    return {i: float(total / (k * max(1, n))) for i, n in counts.items()}


def class_weight_from_labels(labels: np.ndarray, num_classes: int) -> dict[int, float]:
    counts = np.bincount(labels, minlength=num_classes)
    return {i: float(len(labels) / (num_classes * max(1, c))) for i, c in enumerate(counts)}
