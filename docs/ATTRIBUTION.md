# Data and recording credits

SoundAtlas uses only the ten classes tagged `esc10=True` in Karol J. Piczak’s [ESC-50 project](https://github.com/karolpiczak/ESC-50). Cite: K. J. Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM Multimedia 2015, [DOI 10.1145/2733373.2806390](https://doi.org/10.1145/2733373.2806390).

The **ESC-10 subset** is distributed under [CC BY 3.0 Unported](https://creativecommons.org/licenses/by/3.0/). This is not the license for the full ESC-50 collection (CC BY-NC). The recording authors and their per-clip terms are listed in the [exact upstream attribution file](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE).

Bundled playable [example](../assets/example.wav): **Toupie1.mp3**, by **Pierre Grandjean**, [Freesound #203128](https://freesound.org/people/Pierre%20Grandjean/sounds/203128/), identified as [CC0](https://creativecommons.org/publicdomain/zero/1.0/) in the upstream attribution file (entry `5-203128-A.ogg`). Piczak extracted the five-second field recording. This project copies the released `5-203128-A-0.wav` unchanged under the local name `example.wav`; the spectrogram is a new visualization. No other audio is redistributed. Re-running training fetches only the 400 individually verified ESC-10 files to an ignored cache.

The original code is MIT; license text does not relicense the recordings. Demo weights and derived evaluation tables are supplied with the above data credit.
