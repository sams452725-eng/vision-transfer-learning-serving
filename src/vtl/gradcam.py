"""Grad-CAM (Selvaraju et al., 2017) for Keras transfer-learning classifiers."""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras


def find_backbone(model: keras.Model) -> keras.Model:
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    raise ValueError("backbone sub-model not found")


def gradcam(model: keras.Model, image: np.ndarray, class_idx: int | None = None) -> tuple[np.ndarray, int]:
    """Compute a Grad-CAM heatmap in [0, 1] for one RGB image (H, W, 3, 0-255)."""
    base = find_backbone(model)
    conv_model = keras.Model(base.inputs, base.outputs)
    head_layers = model.layers[model.layers.index(base) + 1 :]
    preprocess = model.get_layer("preprocess")

    x = preprocess(tf.convert_to_tensor(image[None], tf.float32))
    with tf.GradientTape() as tape:
        fmap = conv_model(x, training=False)
        tape.watch(fmap)
        y = fmap
        for layer in head_layers:
            y = layer(y, training=False)
        if class_idx is None:
            class_idx = int(tf.argmax(y[0]))
        score = y[:, class_idx]
    grads = tape.gradient(score, fmap)  # (1, h, w, c)
    weights = tf.reduce_mean(grads, axis=(1, 2))  # GAP of gradients
    cam = tf.nn.relu(tf.reduce_sum(fmap * weights[:, None, None, :], axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], image.shape[:2]).numpy()[..., 0]
    return cam, class_idx


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--out", default="gradcam.png")
    a = p.parse_args()
    model = keras.models.load_model(a.model, safe_mode=False)
    img = np.array(keras.utils.load_img(a.image, target_size=(a.size, a.size)), dtype=np.float32)
    cam, idx = gradcam(model, img)
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].imshow(img.astype("uint8"))
    ax[1].imshow(img.astype("uint8"))
    ax[1].imshow(cam, cmap="jet", alpha=0.45)
    ax[1].set_title(f"class {idx}")
    for x in ax:
        x.axis("off")
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print("saved ->", a.out)


if __name__ == "__main__":
    main()
