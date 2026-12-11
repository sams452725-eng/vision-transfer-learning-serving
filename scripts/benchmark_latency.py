"""Latency benchmark: Keras(TF) vs ONNX Runtime vs TFLite on CPU.

Reports mean / p50 / p95 latency (ms) and throughput for a given batch size.
"""
from __future__ import annotations

import argparse
import time
from collections.abc import Callable

import numpy as np


def bench(fn: Callable[[np.ndarray], object], x: np.ndarray, warmup: int = 10, iters: int = 100) -> dict[str, float]:
    for _ in range(warmup):
        fn(x)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(x)
        times.append((time.perf_counter() - t0) * 1000)
    arr = np.array(times)
    return {"mean_ms": arr.mean(), "p50_ms": np.percentile(arr, 50), "p95_ms": np.percentile(arr, 95), "img_per_s": 1000 * len(x) / arr.mean()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--keras", help=".keras model path")
    p.add_argument("--onnx", help=".onnx model path")
    p.add_argument("--tflite", help=".tflite model path")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--iters", type=int, default=100)
    a = p.parse_args()
    x = np.random.uniform(0, 255, (a.batch, a.size, a.size, 3)).astype(np.float32)
    results: dict[str, dict[str, float]] = {}

    if a.keras:
        from tensorflow import keras

        m = keras.models.load_model(a.keras, safe_mode=False)
        results["keras"] = bench(lambda v: m(v, training=False), x, iters=a.iters)
    if a.onnx:
        import onnxruntime as ort

        sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        results["onnxruntime"] = bench(lambda v: sess.run(None, {name: v}), x, iters=a.iters)
    if a.tflite:
        import tensorflow as tf

        it = tf.lite.Interpreter(model_path=a.tflite, num_threads=4)
        inp = it.get_input_details()[0]
        it.resize_tensor_input(inp["index"], x.shape)
        it.allocate_tensors()

        def run(v: np.ndarray) -> None:
            it.set_tensor(inp["index"], v)
            it.invoke()

        results["tflite"] = bench(run, x, iters=a.iters)

    print(f"{'runtime':<12}{'mean':>10}{'p50':>10}{'p95':>10}{'img/s':>10}")
    for k, r in results.items():
        print(f"{k:<12}{r['mean_ms']:>10.2f}{r['p50_ms']:>10.2f}{r['p95_ms']:>10.2f}{r['img_per_s']:>10.1f}")


if __name__ == "__main__":
    main()
