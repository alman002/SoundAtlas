# SoundAtlas

[![Test and package](https://github.com/alman002/SoundAtlas/actions/workflows/ci.yml/badge.svg)](https://github.com/alman002/SoundAtlas/actions/workflows/ci.yml) · [Руководство на русском](docs/LEARNING_RU.md) · [Model card](docs/MODEL_CARD.md) · [Results](reports/metrics.json)

**A small, offline listening lab.** Play a field recording or choose your own short PCM WAV. Compare the log-mel image with the three categories selected by a compact convolutional network. Built for learning how a classifier hears an environment, not for surveillance or safety alerts.

![Working SoundAtlas interface with a held-out recording, actual spectrogram and model readout](docs/dashboard.png)

## Run the demo

Use Python **3.12** on macOS (Apple Silicon) or Linux CPU:

```sh
git clone https://github.com/alman002/SoundAtlas.git
cd SoundAtlas
./run.sh
```

Open **http://127.0.0.1:8792**. The first launch installs pinned NumPy/SciPy wheels into a local environment; subsequent launches need no network, dataset, PyTorch, GPU, key or external service. Change the port with `./run.sh --port 8800`. Use `SOUNDATLAS_PYTHON=/absolute/path/to/python ./run.sh` for a preconfigured Python. Audio stays in memory and is never saved by the app.

Accepts integer PCM WAV, 8/16/24/32-bit, 8–96 kHz, mono/stereo, up to 10 seconds and 8 MiB. Only the first five seconds are analyzed; shorter inputs are padded, and near-silence is rejected. The bundled example has an actual player, not a generated soundtrack.

## What happens to a sound?

```mermaid
flowchart LR
  A[PCM WAV] --> B[Mono / 16 kHz / 5 s]
  B --> C[Hann-window power spectrum]
  C --> D[48 log-mel bands]
  D --> E[Time-pair averaging]
  E --> F[Three small convolutions]
  F --> G[Top 3 scores + spectrogram]
  D --> H[20 MFCCs + pooled statistics]
  H --> I[Scaled logistic regression baseline]
```

The offline [frontend](soundatlas/app.js) calls the loopback-only [server](soundatlas/server.py). The published demo is the model trained on **folds 1–4**; the example comes from **held-out fold 5**. This is distinct from the five independently fitted models behind the combined benchmark.

## Measured benchmark

[ESC-10](https://github.com/karolpiczak/ESC-50) has 400 five-second clips, ten balanced categories. Each official fold contributes 80 withheld predictions. No source recording crosses folds. Fold-local standardization and time-shift augmentation are applied only after splitting. Parameters and 30 epochs are fixed, not selected using the held-out fold.

| Method | Accuracy | Macro F1 |
|---|---:|---:|
| Standardized MFCC summary + logistic regression | 76.75% | 0.766 |
| Log-mel + compact CNN | 75.25% | 0.750 |

| Held-out fold | Clips | MFCC accuracy | CNN accuracy |
|---:|---:|---:|---:|
| 1 | 80 | 75.0% | 73.8% |
| 2 | 80 | 78.8% | 72.5% |
| 3 | 80 | 76.2% | 70.0% |
| 4 | 80 | 82.5% | 77.5% |
| 5 | 80 | 71.2% | 82.5% |

**CPU latency:** 11.01 ms median, 14.21 ms p95 on INTEL(R) XEON(R) PLATINUM 8573C (x86_64), single thread, batch one, five warm-ups and fifty timed runs of the same clip. Includes decode, resampling, features and NumPy model evaluation; excludes HTTP, JSON and plotting. It is not a measured latency claim for a MacBook.

<details><summary>Per-class F1 and confusion counts</summary>

| Category | MFCC F1 | CNN F1 |
|---|---:|---:|
| chainsaw | 0.684 | 0.567 |
| clock_tick | 0.587 | 0.833 |
| crackling_fire | 0.789 | 0.883 |
| crying_baby | 0.974 | 0.900 |
| dog | 0.725 | 0.763 |
| helicopter | 0.684 | 0.560 |
| rain | 0.800 | 0.600 |
| rooster | 0.831 | 0.872 |
| sea_waves | 0.767 | 0.648 |
| sneezing | 0.818 | 0.871 |

The working dashboard renders the ten-by-ten CNN confusion matrix; both raw matrices and class order are in [metrics.json](reports/metrics.json). Recompute figures from [all 400 held-out decisions](reports/out_of_fold.csv).

</details>

### Inspect a mistake

`5-170338-A-41.wav` (official fold 5) is labeled **chainsaw**. The network returned **rain**. Its top three were rain 44.2%, helicopter 27.6%, chainsaw 17.1%. Across all folds **9 of 40** true chainsaw clips landed in that predicted category. This is an observed confusion, not proof of its acoustic cause. Reproduce it by uploading the fetched WAV in the app; the demo uses the same held-out fold-5 weights. For contrast, the bundled sample’s three scores are dog 99.7%, crying_baby 0.1%, rooster 0.1% (truth: dog).

## Reproduce the full experiment

The full ESC-50 archive is approximately **600 MB**. Our [downloader](scripts/fetch.py) checks the pinned repository tree before transferring audio, fetches **only 400 ESC-10 WAVs (176,417,600 bytes / 168.2 MiB)**, verifies length and Git blob ID for each file and caches them. Keep at least 2 GB free for data and CPU dependencies; no additional recordings are bundled. Training weights are randomly initialized and data is public.

```sh
python3.12 -m venv .venv-train
. .venv-train/bin/activate
python -m pip install -r requirements-train.txt
# Linux CPU only:
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
# macOS Apple Silicon: use 'python -m pip install torch==2.8.0' instead.
python -m scripts.fetch
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.train
python -m scripts.document
```

The CPU training script sets deterministic PyTorch kernels and seeds; small changes in library versions or hardware can move scores. The exact environment and split-level results are recorded in [metrics.json](reports/metrics.json). The NumPy implementation was checked against PyTorch over all 80 fold-5 clips (absolute tolerance 0.000015). The matrix product, convolution weights and labels are stored as plain numeric arrays/JSON, never deserialized Python objects.

## Verify

```sh
python3.12 -m venv .venv-check
. .venv-check/bin/activate
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v
```

Push and pull request CI runs tests and boots the demo on Linux, then packages the verified source as a downloadable workflow artifact. An optional hosted macOS check can be launched manually using the workflow's include_macos input; its scheduling depends on runner availability. The 17 tests and a clean-clone demo were independently verified natively on an Apple Silicon MacBook Air M4 (Python 3.12.16); the original hosted macOS job remained queued, so no hosted Apple pass is claimed. To recreate the **real browser screenshot**, install Playwright and Chromium, start in this directory, then run `python -m scripts.screenshot`; set `CHROMIUM_PATH` to an installed Chromium if desired. The script checks upload, invalid input, reset, matrix interaction and narrow viewport behavior.

## Limits and credit

Ten closed-set categories are not the real world. Mixtures, unseen sounds and silent sections can be misleading. Scores are softmax ranks, not calibrated confidence. Original recordings may contain class-dependent preprocessing (e.g. bandlimiting), a caveat reported by the dataset author. Performance on ESC-10 is not evidence of deployment accuracy.

Original code is [MIT](LICENSE). ESC-10 data is CC BY 3.0; the bundled dog recording by Pierre Grandjean has a CC0 original. Full [attribution and source links](docs/ATTRIBUTION.md). No full dataset redistribution.
