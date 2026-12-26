# Model card: SoundAtlas compact CNN

**Intended use:** local educational classification of short, dominant environmental events into ten ESC-10 labels. Not an open-world recognizer or an alarm system. The model does not identify people, take actions or make safety decisions.

**Input:** WAV → mono float → 16 kHz → padded/cropped five seconds → 512-sample Hann FFT, 256 hop → 48 Slaney mel bands → log power, 80 dB floor → average adjacent frames. Train-fold-only scalar normalization. Input to the network is 48×155.

**Architecture/training:** three 3×3 convolution/ReLU/2×2 max-pool stages (8, 16, 24 channels), 3×1 adaptive mean pooling, 72→10 linear head. AdamW, learning rate 0.002, weight decay 0.008, batches of 32, 30 epochs, seed 41 plus fold ID. Random small time shifts on training batches only. Baseline: 20 MFCCs summarized with mean, standard deviation and 10th/90th percentiles, fold-local scaling, multinomial logistic regression C=1.

**Training / evaluation:** [pinned ESC-10](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6); use five official folds with source IDs kept together (320 training, 80 held out each time). Published weights use folds 1–4; clip 5-203128-A-0.wav is held out. Combined CNN accuracy 75.25%, macro F1 0.750. Baseline 76.75%, 0.766. [Per-class evaluation and CPU timing](../reports/metrics.json).

**Known weaknesses:** 40 clips/class, one benchmark, foreground event assumptions and potential source-specific recording cues. Unseen classes still receive a forced score. No microphone streaming, built-in personal data collection, generative audio or calibrated probability estimates.

**Distribution:** numeric weights (.npz with pickle disabled); MIT original code; retain [ESC-10 credits](ATTRIBUTION.md). No warranties on errors or performance.
