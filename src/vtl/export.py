"""Export a trained Keras classifier to ONNX (tf2onnx) and TFLite."""
from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow import keras


def to_onnx(model: keras.Model, path: Path, opset: int = 17) -> Path:
    import tf2onnx

    spec = (tf.TensorSpec((None, *model.input_shape[1:]), tf.float32, name="image"),)
    tf2onnx.convert.from_keras(model, input_signature=spec, opset=opset, output_path=str(path))
    return path


def to_tflite(model: keras.Model, path: Path, fp16: bool = False) -> Path:
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if fp16:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
    path.write_bytes(conv.convert())
    return path


def strip_augmentation(model: keras.Model) -> keras.Model:
    """Augmentation layers are no-ops at inference but some converters dislike them: rebuild without."""
    inputs = keras.Input(shape=model.input_shape[1:], name="image")
    x = inputs
    for layer in model.layers[1:]:
        if layer.name == "augmentation":
            continue
        x = layer(x, training=False)
    return keras.Model(inputs, x, name=model.name + "_infer")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", default="exported")
    p.add_argument("--fp16", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = strip_augmentation(keras.models.load_model(a.model, safe_mode=False))
    print("ONNX  ->", to_onnx(model, out / "model.onnx"))
    print("TFLite->", to_tflite(model, out / ("model_fp16.tflite" if a.fp16 else "model.tflite"), a.fp16))


if __name__ == "__main__":
    main()
