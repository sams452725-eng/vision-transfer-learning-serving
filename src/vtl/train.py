"""Benchmark several backbones x freeze modes and save metrics to a CSV leaderboard.

Two-stage recipe: (1) train only the head with a frozen backbone, (2) unfreeze according to
the mode and fine-tune with a small learning rate.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow import keras

from vtl.config import Config
from vtl.data import build_augmentation, compute_class_weight, load_datasets
from vtl.evaluate import evaluate_model
from vtl.models import apply_freeze, build_classifier


def callbacks(out: Path) -> list[keras.callbacks.Callback]:
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2, min_lr=1e-7),
        keras.callbacks.ModelCheckpoint(str(out / "best.keras"), monitor="val_accuracy", save_best_only=True),
        keras.callbacks.TensorBoard(log_dir=str(out / "tb")),
    ]


def run_one(cfg: Config, backbone: str, mode: str, train_ds, val_ds, class_names: list[str], class_weight) -> dict:
    out = Path(cfg.train.output_dir) / f"{backbone}_{mode}"
    out.mkdir(parents=True, exist_ok=True)
    model, base = build_classifier(backbone, len(class_names), cfg.data.image_size, cfg.train.dropout, build_augmentation())
    loss = keras.losses.SparseCategoricalCrossentropy()
    t0 = time.time()

    # stage 1: head only
    model.compile(keras.optimizers.Adam(cfg.train.lr_head), loss=loss, metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=cfg.train.epochs_head, class_weight=class_weight, callbacks=callbacks(out))

    # stage 2: fine-tune
    if mode != "frozen":
        apply_freeze(base, mode, cfg.train.unfreeze_ratio)
        model.compile(keras.optimizers.Adam(cfg.train.lr_finetune), loss=loss, metrics=["accuracy"])
        model.fit(train_ds, validation_data=val_ds, epochs=cfg.train.epochs_finetune, class_weight=class_weight, callbacks=callbacks(out))

    metrics = evaluate_model(model, val_ds, class_names, out)
    trainable = int(np.sum([np.prod(w.shape) for w in model.trainable_weights]))
    row = {"backbone": backbone, "mode": mode, "params": int(model.count_params()), "trainable_params": trainable,
           "train_time_s": round(time.time() - t0, 1), **metrics}
    model.save(out / "final.keras")
    (out / "metrics.json").write_text(json.dumps(row, indent=2))
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/cat_dog.yaml")
    p.add_argument("--backbones", nargs="*")
    p.add_argument("--modes", nargs="*")
    a = p.parse_args()
    cfg = Config.from_yaml(a.config)
    keras.utils.set_random_seed(cfg.data.seed)

    train_ds, val_ds, class_names = load_datasets(cfg.data)
    class_weight = compute_class_weight(cfg.data.root, class_names) if cfg.data.use_class_weight else None
    print("classes:", class_names, "class_weight:", class_weight)

    rows = []
    for bb in a.backbones or cfg.train.backbones:
        for mode in a.modes or cfg.train.modes:
            rows.append(run_one(cfg, bb, mode, train_ds, val_ds, class_names, class_weight))
            pd.DataFrame(rows).to_csv(Path(cfg.train.output_dir) / "leaderboard.csv", index=False)
    print(pd.DataFrame(rows).sort_values("macro_f1", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
