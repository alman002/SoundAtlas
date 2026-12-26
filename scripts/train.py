"""Five-fold, source-group-safe ESC-10 benchmark and offline demo export."""

from __future__ import annotations
import csv, json, os, platform, shutil, statistics, sys, time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import librosa, numpy as np, scipy, sklearn, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from soundatlas.audio import (
    ROOT,
    HZ_BINS,
    RATE,
    NFFT,
    compact,
    decode,
    features,
    logmel,
)
from soundatlas.infer import scores
from scripts.fetch import verify_grouping, REV

SEED, EPOCHS = 41, 30
CACHE = ROOT / ".cache"
ASSETS, REPORTS = ROOT / "assets", ROOT / "reports"


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        prev = 1
        for out in (8, 16, 24):
            blocks.extend(
                [nn.Conv2d(prev, out, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
            )
            prev = out
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(24 * 3, 10)

    def forward(self, x):
        h = self.blocks(x)
        return self.head(nn.functional.adaptive_avg_pool2d(h, (3, 1)).flatten(1))


def fit(x, y, fold):
    torch.manual_seed(SEED + fold)
    mean, scale = float(x.mean()), float(x.std())
    a = torch.tensor((x - mean) / scale).unsqueeze(1)
    t = torch.tensor(y, dtype=torch.long)
    m = Net()
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.008)
    for epoch in range(EPOCHS):
        m.train()
        for idx in torch.randperm(len(a)).split(32):
            xb = a[idx]
            # Time shifts only after splitting: no augmented relative in held-out fold.
            xb = torch.roll(xb, int(torch.randint(-10, 11, ()).item()), dims=-1)
            opt.zero_grad()
            loss = nn.functional.cross_entropy(m(xb), t[idx])
            loss.backward()
            opt.step()
    return m.eval(), np.float32(mean), np.float32(scale)


def benchmark(y, p, labels):
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro")),
        "per_class_f1": dict(zip(labels, f1_score(y, p, average=None).tolist())),
        "confusion_matrix": confusion_matrix(y, p).tolist(),
    }


def export(m, mean, scale, mel):
    p = {
        "mean": mean,
        "scale": scale,
        "mel": mel,
        "head": m.head.weight.detach().numpy(),
        "bias": m.head.bias.detach().numpy(),
    }
    for i in range(3):
        layer = m.blocks[i * 3]
        p[f"w{i}"] = layer.weight.detach().numpy()
        p[f"b{i}"] = layer.bias.detach().numpy()
    return p


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with (CACHE / "esc10.csv").open() as f:
        rows = list(csv.DictReader(f))
    verify_grouping(rows)
    labels = sorted({r["category"] for r in rows})
    (ASSETS / "labels.json").write_text(json.dumps(labels))
    y = np.array([labels.index(r["category"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    mel = librosa.filters.mel(sr=RATE, n_fft=NFFT, n_mels=HZ_BINS)
    dbs = np.stack(
        [
            logmel(decode((CACHE / "audio" / r["filename"]).read_bytes())[0], mel)
            for r in rows
        ]
    )
    x = np.stack([compact(d) for d in dbs])
    feat = np.stack([features(d) for d in dbs])
    pred = np.zeros_like(y)
    base = np.zeros_like(y)
    probabilities = np.zeros((len(y), len(labels)))
    fold_metrics = []
    for fold in range(1, 6):
        tr, te = folds != fold, folds == fold
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))
        model.fit(feat[tr], y[tr])
        base[te] = model.predict(feat[te])
        m, mean, scale = fit(x[tr], y[tr], fold)
        with torch.no_grad():
            pp = m(torch.tensor((x[te] - mean) / scale).unsqueeze(1)).softmax(1).numpy()
        pred[te] = pp.argmax(1)
        probabilities[te] = pp
        fold_metrics.append(
            {
                "fold": fold,
                "test_count": int(te.sum()),
                "cnn_accuracy": float((y[te] == pred[te]).mean()),
                "mfcc_accuracy": float((y[te] == base[te]).mean()),
            }
        )
        print(fold_metrics[-1], flush=True)
        if fold == 5:
            params = export(m, mean, scale, mel)
            for idx, probs in zip(np.where(te)[0], pp):
                np.testing.assert_allclose(scores(dbs[idx], params), probs, atol=1.5e-5)
            np.savez_compressed(ASSETS / "weights.npz", **params)
    # Display held-out fifth-fold recording; demo is deliberately NOT refit on it.
    demo = int(
        next(i for i, r in enumerate(rows) if folds[i] == 5 and r["category"] == "dog")
    )
    wav = CACHE / "audio" / rows[demo]["filename"]
    shutil.copy(wav, ASSETS / "example.wav")
    # A fixed index rule avoids cherry-picking a dramatic misclassification.
    i = int(np.where((folds == 5) & (pred != y))[0][0])
    example = lambda i: {
        "file": rows[i]["filename"],
        "src_file": rows[i]["src_file"],
        "fold": int(folds[i]),
        "truth": labels[y[i]],
        "predicted": labels[pred[i]],
        "top3": [
            [labels[j], round(float(probabilities[i, j]), 5)]
            for j in np.argsort(-probabilities[i])[:3]
        ],
    }
    blob = wav.read_bytes()

    def run_one():
        return scores(logmel(decode(blob)[0], mel), params)

    for _ in range(5):
        run_one()
    timings = []
    for _ in range(50):
        t = time.perf_counter_ns()
        run_one()
        timings.append((time.perf_counter_ns() - t) / 1e6)
    metric = {
        "dataset_revision": REV,
        "protocol": "5-fold grouped out-of-fold; demo trained only on folds 1–4",
        "samples": len(y),
        "classes": labels,
        "seed": SEED,
        "epochs": EPOCHS,
        "folds": fold_metrics,
        "mfcc": benchmark(y, base, labels),
        "cnn": benchmark(y, pred, labels),
        "example": example(demo),
        "error_example": example(i),
        "latency": {
            "unit": "ms",
            "path": "PCM bytes to NumPy CNN probabilities, includes decode/resample/features, excludes HTTP and image raster",
            "batch": 1,
            "warmup": 5,
            "timed": 50,
            "median": statistics.median(timings),
            "p95": float(np.quantile(timings, 0.95)),
            "threads": 1,
            "architecture": platform.machine(),
            "cpu": platform.processor()
            or (
                next(
                    (
                        l.split(":")[1].strip()
                        for l in Path("/proc/cpuinfo").read_text().splitlines()
                        if l.startswith("model name")
                    ),
                    "unknown",
                )
                if Path("/proc/cpuinfo").exists()
                else "unknown"
            ),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
            "librosa": librosa.__version__,
            "sklearn": sklearn.__version__,
        },
        "runtime_parity": "80 held-out fold-5 WAVs; atol=1.5e-5",
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metric, indent=2) + "\n")
    with (REPORTS / "out_of_fold.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("filename", "fold", "source", "truth", "mfcc", "cnn"))
        w.writerows(
            (
                r["filename"],
                folds[j],
                r["src_file"],
                labels[y[j]],
                labels[base[j]],
                labels[pred[j]],
            )
            for j, r in enumerate(rows)
        )
    print(
        json.dumps(
            {
                "mfcc": metric["mfcc"]["macro_f1"],
                "cnn": metric["cnn"]["macro_f1"],
                "example": metric["example"],
                "latency": metric["latency"],
            }
        )
    )


if __name__ == "__main__":
    main()
