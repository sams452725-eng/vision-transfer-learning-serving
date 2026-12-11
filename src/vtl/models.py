"""Keras Applications backbones + classification head with freeze strategies."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from tensorflow import keras


@dataclass(frozen=True)
class Backbone:
    ctor: Callable[..., keras.Model]
    preprocess: Callable


BACKBONES: dict[str, Backbone] = {
    "vgg16": Backbone(keras.applications.VGG16, keras.applications.vgg16.preprocess_input),
    "resnet50": Backbone(keras.applications.ResNet50, keras.applications.resnet50.preprocess_input),
    "mobilenetv3": Backbone(keras.applications.MobileNetV3Small, keras.applications.mobilenet_v3.preprocess_input),
    "efficientnetb0": Backbone(keras.applications.EfficientNetB0, keras.applications.efficientnet.preprocess_input),
    "convnext_tiny": Backbone(keras.applications.ConvNeXtTiny, keras.applications.convnext.preprocess_input),
}

FREEZE_MODES = ("frozen", "partial", "full")


def apply_freeze(base: keras.Model, mode: str, unfreeze_ratio: float = 0.3) -> None:
    """frozen: backbone fully frozen / partial: top-N% layers trainable / full: all trainable.

    BatchNormalization layers are always kept frozen (inference mode) during fine-tuning,
    otherwise small-batch statistics destroy the pretrained features.
    """
    if mode not in FREEZE_MODES:
        raise ValueError(f"mode must be one of {FREEZE_MODES}")
    if mode == "frozen":
        base.trainable = False
        return
    base.trainable = True
    n = len(base.layers)
    cutoff = int(n * (1 - unfreeze_ratio)) if mode == "partial" else 0
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= cutoff and not isinstance(layer, keras.layers.BatchNormalization)


def build_classifier(
    backbone: str,
    num_classes: int,
    image_size: int = 224,
    dropout: float = 0.3,
    augmentation: keras.layers.Layer | None = None,
    weights: str | None = "imagenet",
) -> tuple[keras.Model, keras.Model]:
    """Return (full_model, base_model). Preprocessing is baked into the graph for serving."""
    spec = BACKBONES[backbone]
    base = spec.ctor(include_top=False, weights=weights, input_shape=(image_size, image_size, 3))
    base.trainable = False

    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")
    x = augmentation(inputs) if augmentation is not None else inputs
    x = keras.layers.Lambda(spec.preprocess, name="preprocess")(x)
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", dtype="float32", name="probs")(x)
    return keras.Model(inputs, outputs, name=f"{backbone}_classifier"), base

