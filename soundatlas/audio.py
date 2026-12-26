"""Bounded WAV decoding, fixed-duration resampling, log-mel and MFCC features."""

from __future__ import annotations
import io, math, wave
from pathlib import Path
import numpy as np
from scipy import fft, signal

ROOT = Path(__file__).resolve().parents[1]
RATE, NFFT, HOP, HZ_BINS = 16000, 512, 256, 48
SECONDS, MAX_BYTES = 5, 8 * 1024**2


def decode(blob: bytes):
    """Return mono float32 at 16 kHz (max 5 s), plus original duration."""
    if len(blob) > MAX_BYTES:
        raise ValueError("WAV exceeds 8 MiB.")
    try:
        with wave.open(io.BytesIO(blob), "rb") as f:
            rate, n, ch, w = (
                f.getframerate(),
                f.getnframes(),
                f.getnchannels(),
                f.getsampwidth(),
            )
            if not (8000 <= rate <= 96000 and ch in (1, 2) and w in (1, 2, 3, 4)):
                raise ValueError("Use 8–96 kHz mono/stereo integer PCM WAV.")
            if not 0 < n <= 10 * rate:
                raise ValueError("Choose a non-empty clip up to ten seconds.")
            raw = f.readframes(n)
            if len(raw) != n * ch * w:
                raise ValueError("Truncated WAV data.")
    except (EOFError, wave.Error) as e:
        raise ValueError("Invalid or unsupported PCM WAV.") from e
    if w == 3:
        a = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        a = a[:, 0] | (a[:, 1] << 8) | (a[:, 2] << 16)
        a = (a ^ 8388608) - 8388608
    else:
        a = np.frombuffer(raw, {1: np.uint8, 2: "<i2", 4: "<i4"}[w])
    a = a.astype("float32")
    if w == 1:
        a -= 128
    a = (a / float(2 ** (8 * w - 1))).reshape(-1, ch).mean(1)
    a = a[: SECONDS * rate]
    if np.sqrt(np.mean(a**2)) < 0.0001:
        raise ValueError("Nearly silent first five seconds; no classification.")
    g = math.gcd(RATE, rate)
    a = signal.resample_poly(a, RATE // g, rate // g).astype("float32")
    a = np.pad(a[: RATE * SECONDS], (0, max(0, RATE * SECONDS - len(a))))
    return a, n / rate


def logmel(a, mel):
    w = signal.windows.hann(NFFT, sym=False).astype("float32")
    frames = np.lib.stride_tricks.sliding_window_view(a, NFFT)[::HOP]
    power = np.abs(fft.rfft(frames * w, axis=1)).astype("float32") ** 2
    energy = mel @ power.T
    db = 10 * np.log10(np.maximum(energy, 1e-10))
    return np.maximum(db, db.max() - 80).astype("float32")


def features(db):
    # Time-order-invariant MFCC summary for the baseline.
    c = fft.dct(db, type=2, norm="ortho", axis=0)[:20]
    return np.concatenate(
        [
            c.mean(1),
            c.std(1),
            np.percentile(c, 10, axis=1),
            np.percentile(c, 90, axis=1),
        ]
    ).astype("float32")


def compact(db):
    n = db.shape[1] // 2
    return db[:, : 2 * n].reshape(db.shape[0], n, 2).mean(-1)
