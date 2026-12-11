"""Cache a folder dataset into .npy arrays (fast reload for repeated experiments)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--out", default="cache")
    a = p.parse_args()
    classes = sorted(d.name for d in Path(a.root).iterdir() if d.is_dir())
    xs, ys = [], []
    for idx, c in enumerate(classes):
        for f in sorted((Path(a.root) / c).glob("*")):
            try:
                xs.append(np.asarray(Image.open(f).convert("RGB").resize((a.size, a.size)), dtype=np.uint8))
                ys.append(idx)
            except OSError:
                print("skip broken image:", f)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "x.npy", np.stack(xs))
    np.save(out / "y.npy", np.array(ys))
    (out / "classes.txt").write_text("\n".join(classes))
    print(f"saved {len(xs)} images, classes={classes}")


if __name__ == "__main__":
    main()
