"""Small pickle-free NumPy evaluator for the exported convolution weights."""

import json
import numpy as np
from .audio import ROOT, compact, decode, logmel
from functools import lru_cache


def conv_relu_pool(a, w, b):
    x = np.pad(a, ((0, 0), (1, 1), (1, 1)))
    patches = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(1, 2))
    c = np.einsum("cijxy,ocxy->oij", patches, w, optimize=True) + b[:, None, None]
    c = np.maximum(c, 0)
    h, t = c.shape[1] // 2, c.shape[2] // 2
    return c[:, : 2 * h, : 2 * t].reshape(len(c), h, 2, t, 2).max((2, 4))


def scores(db, p):
    x = ((compact(db) - p["mean"]) / p["scale"])[None]
    for i in range(3):
        x = conv_relu_pool(x, p[f"w{i}"], p[f"b{i}"])
    # AdaptiveAvgPool2d((3,1)): input height is six.
    x = x.reshape(x.shape[0], 3, x.shape[1] // 3, x.shape[2]).mean((2, 3)).ravel()
    z = p["head"] @ x + p["bias"]
    z = np.exp(z - z.max())
    return z / z.sum()


@lru_cache(maxsize=1)
def resources():
    with np.load(ROOT / "assets" / "weights.npz", allow_pickle=False) as f:
        p = dict(f)
    labels = json.loads((ROOT / "assets" / "labels.json").read_text())
    return p, labels


def analyze(blob):
    a, duration = decode(blob)
    p, labels = resources()
    db = logmel(a, p["mel"])
    pr = scores(db, p)
    order = np.argsort(-pr, kind="stable")[:3]
    # Time/frequency raster of the actual log-mel input, bounded to [0,255].
    pixels = np.clip((compact(db) - db.max() + 80) * (255 / 80), 0, 255).astype("uint8")
    return {
        "duration": round(duration, 3),
        "analysis_seconds": min(duration, 5),
        "ranked": [{"label": labels[i], "score": float(pr[i])} for i in order],
        "pixels": pixels.tolist(),
        "window_ms": 32,
        "hop_ms": 16,
    }
