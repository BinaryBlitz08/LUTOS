"""MNIST loading, pooling and binarization, as NumPy arrays.

Pixels are scaled to [0,1] and binarized at 0.5.  The "full" encoding keeps the
28x28 = 784 bits; the "scaled" encoding 2x2 average-pools to 14x14 = 196 bits
before binarizing (matching the proposal's L3 config).  Images are returned as
uint8 {0,1} bit arrays and labels as int64.

Uses torchvision's MNIST download when available; falls back to the raw IDX
files from the public mirror otherwise.
"""

from __future__ import annotations

import gzip
import os
import struct
import urllib.request

import numpy as np

_CACHE = os.path.join(os.path.dirname(__file__), "..", "data", "mnist")
_MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download_raw():
    os.makedirs(_CACHE, exist_ok=True)
    for fname in _FILES.values():
        dest = os.path.join(_CACHE, fname)
        if not os.path.exists(dest):
            urllib.request.urlretrieve(_MIRROR + fname, dest)


def _read_idx(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, = struct.unpack(">I", f.read(4))
        if magic == 2051:  # images
            n, rows, cols = struct.unpack(">III", f.read(12))
            buf = f.read(n * rows * cols)
            return np.frombuffer(buf, dtype=np.uint8).reshape(n, rows, cols)
        elif magic == 2049:  # labels
            n, = struct.unpack(">I", f.read(4))
            buf = f.read(n)
            return np.frombuffer(buf, dtype=np.uint8)
        raise ValueError(f"bad IDX magic {magic} in {path}")


def _load_raw():
    _download_raw()
    p = lambda k: os.path.join(_CACHE, _FILES[k])
    return (_read_idx(p("train_images")), _read_idx(p("train_labels")),
            _read_idx(p("test_images")), _read_idx(p("test_labels")))


def _pool_and_binarize(images: np.ndarray, scaled: bool) -> np.ndarray:
    """images: (N,28,28) uint8 -> (N, bits) uint8 in {0,1}."""
    x = images.astype(np.float32) / 255.0
    if scaled:
        # 2x2 average pool 28x28 -> 14x14
        x = x.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4))
    x = x.reshape(x.shape[0], -1)
    return (x >= 0.5).astype(np.uint8)


def _thermometer(images: np.ndarray, scaled: bool, thresholds) -> np.ndarray:
    """images -> (N, bits): each pixel becomes len(thresholds) bits (pixel>=t)."""
    x = images.astype(np.float32) / 255.0
    if scaled:
        x = x.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4))
    x = x.reshape(x.shape[0], -1)
    planes = [(x >= t).astype(np.uint8) for t in thresholds]
    return np.concatenate(planes, axis=1)       # [plane0 bits | plane1 bits | ...]


def load_mnist(scaled: bool = True, val_size: int = 5000, seed: int = 0,
               thermometer=None):
    """Return dict with uint8 {0,1} splits and int64 labels.

    Splits: 55k train / 5k val (from the 60k training set) / 10k test.
    `thermometer`: a list of thresholds (e.g. [0.33, 0.66]) to encode each pixel
    as several bits instead of a single 0.5 binarization (boosts accuracy).
    """
    tr_img, tr_lbl, te_img, te_lbl = _load_raw()
    if thermometer:
        tr_bits = _thermometer(tr_img, scaled, thermometer)
        te_bits = _thermometer(te_img, scaled, thermometer)
    else:
        tr_bits = _pool_and_binarize(tr_img, scaled)
        te_bits = _pool_and_binarize(te_img, scaled)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(tr_bits.shape[0])
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    return {
        "x_train": tr_bits[train_idx], "y_train": tr_lbl[train_idx].astype(np.int64),
        "x_val": tr_bits[val_idx], "y_val": tr_lbl[val_idx].astype(np.int64),
        "x_test": te_bits, "y_test": te_lbl.astype(np.int64),
        "num_bits": tr_bits.shape[1],
    }


if __name__ == "__main__":
    for scaled in (True, False):
        d = load_mnist(scaled=scaled)
        tag = "scaled(196)" if scaled else "full(784)"
        print(f"{tag}: train {d['x_train'].shape} val {d['x_val'].shape} "
              f"test {d['x_test'].shape} bits={d['num_bits']} "
              f"mean-on={d['x_train'].mean():.3f}")
