"""Regenerate published README and localized learning notes from real metrics."""

import json
from pathlib import Path
from soundatlas.audio import ROOT


def main():
    m = json.loads((ROOT / "reports/metrics.json").read_text())
    e = m["example"]
    f = m["error_example"]
    l = m["latency"]
    b, c = m["mfcc"], m["cnn"]
    classes = m["classes"]
    cols = "\n".join(
        f"| {s} | {b['per_class_f1'][s]:.3f} | {c['per_class_f1'][s]:.3f} |"
        for s in classes
    )
    table = "\n".join(
        f"| {r['fold']} | {r['test_count']} | {r['mfcc_accuracy']:.1%} | {r['cnn_accuracy']:.1%} |"
        for r in m["folds"]
    )
    conf = c["confusion_matrix"][classes.index(f["truth"])][
        classes.index(f["predicted"])
    ]
    rank = lambda ex: ", ".join(f"{k} {v:.1%}" for k, v in ex["top3"])
    (ROOT / "README.md").write_text(f"""# SoundAtlas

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
| Standardized MFCC summary + logistic regression | {b["accuracy"]:.2%} | {b["macro_f1"]:.3f} |
| Log-mel + compact CNN | {c["accuracy"]:.2%} | {c["macro_f1"]:.3f} |

| Held-out fold | Clips | MFCC accuracy | CNN accuracy |
|---:|---:|---:|---:|
{table}

**CPU latency:** {l["median"]:.2f} ms median, {l["p95"]:.2f} ms p95 on {l["cpu"]} ({l["architecture"]}), single thread, batch one, five warm-ups and fifty timed runs of the same clip. Includes decode, resampling, features and NumPy model evaluation; excludes HTTP, JSON and plotting. It is not a measured latency claim for a MacBook.

<details><summary>Per-class F1 and confusion counts</summary>

| Category | MFCC F1 | CNN F1 |
|---|---:|---:|
{cols}

The working dashboard renders the ten-by-ten CNN confusion matrix; both raw matrices and class order are in [metrics.json](reports/metrics.json). Recompute figures from [all 400 held-out decisions](reports/out_of_fold.csv).

</details>

### Inspect a mistake

`{f["file"]}` (official fold {f["fold"]}) is labeled **{f["truth"]}**. The network returned **{f["predicted"]}**. Its top three were {rank(f)}. Across all folds **{conf} of 40** true {f["truth"]} clips landed in that predicted category. This is an observed confusion, not proof of its acoustic cause. Reproduce it by uploading the fetched WAV in the app; the demo uses the same held-out fold-5 weights. For contrast, the bundled sample’s three scores are {rank(e)} (truth: {e["truth"]}).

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
""")
    (ROOT / "docs/MODEL_CARD.md").write_text(f"""# Model card: SoundAtlas compact CNN

**Intended use:** local educational classification of short, dominant environmental events into ten ESC-10 labels. Not an open-world recognizer or an alarm system. The model does not identify people, take actions or make safety decisions.

**Input:** WAV → mono float → 16 kHz → padded/cropped five seconds → 512-sample Hann FFT, 256 hop → 48 Slaney mel bands → log power, 80 dB floor → average adjacent frames. Train-fold-only scalar normalization. Input to the network is 48×155.

**Architecture/training:** three 3×3 convolution/ReLU/2×2 max-pool stages (8, 16, 24 channels), 3×1 adaptive mean pooling, 72→10 linear head. AdamW, learning rate 0.002, weight decay 0.008, batches of 32, 30 epochs, seed 41 plus fold ID. Random small time shifts on training batches only. Baseline: 20 MFCCs summarized with mean, standard deviation and 10th/90th percentiles, fold-local scaling, multinomial logistic regression C=1.

**Training / evaluation:** [pinned ESC-10](https://github.com/karolpiczak/ESC-50/tree/{m["dataset_revision"]}); use five official folds with source IDs kept together (320 training, 80 held out each time). Published weights use folds 1–4; clip {e["file"]} is held out. Combined CNN accuracy {c["accuracy"]:.2%}, macro F1 {c["macro_f1"]:.3f}. Baseline {b["accuracy"]:.2%}, {b["macro_f1"]:.3f}. [Per-class evaluation and CPU timing](../reports/metrics.json).

**Known weaknesses:** 40 clips/class, one benchmark, foreground event assumptions and potential source-specific recording cues. Unseen classes still receive a forced score. No microphone streaming, built-in personal data collection, generative audio or calibrated probability estimates.

**Distribution:** numeric weights (.npz with pickle disabled); MIT original code; retain [ESC-10 credits](ATTRIBUTION.md). No warranties on errors or performance.
""")
    (ROOT / "docs/LEARNING_RU.md").write_text(f"""# Как SoundAtlas «слышит» пять секунд

Запустите `./run.sh`, откройте http://127.0.0.1:8792 и нажмите ▶ у записи **Field sample 05**. Это настоящий фрагмент `{e["file"]}`, помеченный в ESC-10 как **{e["truth"]}**. Он не участвовал в обучении демонстрационной сети.

## Путь одной записи

1. [decode](../soundatlas/audio.py) получает целочисленный WAV. Здесь пять секунд при 44 100 отсчётах/с: всего 220 500 отсчётов. После пересчёта до 16 000 Гц остаётся 80 000. Стерео сначала сводится в моно. Если файл короче пяти секунд, справа добавляются нули. Если первые пять секунд практически бесшумны, приложение не выдаёт догадку.
2. [logmel](../soundatlas/audio.py) берёт окно из 512 отсчётов, то есть 32 мс, и сдвигает его на 256 отсчётов (16 мс). Получается 311 окон. Быстрое преобразование Фурье показывает энергию частот, а мел-фильтры объединяют её в 48 полос. При мощности 10 вместо 1 уровень растёт на 10 дБ: 10·log₁₀(10/1) = 10. Светлые места на экране означают более сильный сигнал относительно максимума записи; низкие полосы внизу.
3. [compact](../soundatlas/audio.py) усредняет два соседних столбца: например, −20 и −30 дБ дают −25 дБ. Сеть получает сетку 48×155. Последний непарный столбец не используется.
4. [scores](../soundatlas/infer.py) применяет нормировку, три свёртки и выходной слой. По этой записи три старших результата: **{rank(e)}**. Метка источника: **{e["truth"]}**. Даже если звук отсутствует среди десяти классов, модель всё равно ранжирует их; большое число не гарантирует правильность.
5. Для сравнения [scripts/train.py](../scripts/train.py) строит ещё один классификатор: он сводит каждый MFCC к четырём числам и подаёт 80 признаков в логистическую регрессию. Эта модель теряет порядок событий. При обучении новых моделей исходные записи разделены по официальным фолдам **до** нормировки и сдвигов по времени.

## Что проверять в отчёте

В [таблице решений](../reports/out_of_fold.csv) 400 строк, по одной на запись, которую в тот момент проверяемая модель не видела. Например, для `{f["file"]}` правильный класс **{f["truth"]}**, сеть выбрала **{f["predicted"]}**. Скачайте датасет командой `python -m scripts.fetch` и откройте этот WAV из `.cache/audio/` в интерфейсе. Это фолд 5, поэтому приложение повторит результат именно проверяемой модели.

Точность отвечает на вопрос «какая доля решений верна?». F1 учитывает и ложные тревоги, и пропуски класса: при 6 верных находках, 2 ложных и 4 пропусках F1 = 12 / (12+2+4) ≈ 0,667. Macro F1 сначала считается отдельно для каждого класса, а затем усредняется. Здесь у MFCC **{b["macro_f1"]:.3f}**, у CNN **{c["macro_f1"]:.3f}**. Фиксируйте и случаи, где более сложная модель не помогает.

## Три упражнения без решений

1. По матрице ошибок найдите пару классов, где путаница в одном направлении чаще, чем в обратном. Выпишите оба числа.
2. Сравните чистый и дополненный тишиной фрагменты одного собственного короткого полевого звука. Какие полосы и позиции в тройке изменились?
3. Отключите случайные сдвиги только в тренировочных батчах, повторите пять фолдов и сравните macro F1 и два самых слабых класса. Почему нельзя выбирать удачную модель по одному тестовому фолду?
""")


if __name__ == "__main__":
    main()
