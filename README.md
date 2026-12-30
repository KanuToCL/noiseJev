# noiseJev-16k

Find **what went wrong in a speech recording and when**. Give noiseJev mono 16 kHz audio and it opens and closes timestamped alerts for 12 kinds of faults. It doesn’t transcribe speech or fix the recording.

**[▶ Open the live demo with sound](https://kanutocl.github.io/noiseJev/examples/demo/)** · [Download RC1 weights](https://huggingface.co/kanutoCL/noiseJev-16k/tree/rc1-hub1) · [Results and training data](https://huggingface.co/kanutoCL/noiseJev-16k)

**Overlapping faults (56.5 s video, sound on).** Here the twelve faults play in six overlapping pairs. RC1 caught all 12, 10 within one second, with a median delay of 0.43 s. It raised no false alarms and one wrong-type alert. [Open this view in the browser](https://kanutocl.github.io/noiseJev/examples/demo/matrix.html)

https://github.com/user-attachments/assets/f2237f86-d7bc-4b5c-a386-45c5b903b4dd

[![Dashboard 2 minutes 8 seconds into the replay. Twelve detector lamps, eleven marked detected; the high-pass alert is lit while the spectrogram shows the low frequencies removed.](examples/demo/dashboard.png)](https://kanutocl.github.io/noiseJev/examples/demo/)

The demo injects **all twelve fault types**, one at a time, into 2½ minutes of read speech from a voice that is not in RC1’s fault-detection training data. Each fault is set to the strongest level of RC1’s external test recipe, using our own reimplementation of its generators. As the audio plays, twelve detector lamps wait in standby. Each fault shows up in the live spectrogram and is scored **detected** or **missed** as it passes. On this clip RC1 detected **12 of 12**, 5 within one second, with a median delay of 1.24 s. It raised **no false alarms** on the clean speech between faults. It did open two extra time-stretch alerts during other faults. The same speech with nothing added produced no alerts. The page replays saved predictions on the audio clock; it is not a measurement of live microphone latency or an accuracy estimate. [Original WAV](examples/demo/input.wav) · [Every score and alert](examples/demo/trace.json) · [How to reproduce it](examples/demo/PROVENANCE.md)

## Try it

In a fresh Python 3.11 environment:

```sh
git clone https://github.com/KanuToCL/noiseJev.git
cd noiseJev
python -m pip install .
noisejev examples/demo/input.wav --from-hub
```

The first run downloads the **pinned config and weights** (about 699 MB) from Hugging Face and verifies their checksums. No code is downloaded from the model repo. On the example above, the first two of its 28 alert events are **noise on at 7.68 s** and **noise off at 15.36 s**. For your own recording, substitute an uncompressed **mono, 16 kHz, 16-bit PCM WAV**. Add `--scores` to see all twelve scores, including when no alert opens.

**noiseJev-48K Lite** is the 48 kHz input adapter for noiseJev-16k RC1.
It uses the original weights, not a smaller model. For a mono PCM16 WAV use
`noisejev recording.wav --input-rate 48000 --from-hub --scores`. It filters and
downsamples to 16 kHz before RC1. This is **not** a native 48 kHz model; it cannot
use content above 8 kHz. [Streaming API and generated example](USAGE.md#48-khz-input).

[Python streaming, local files and offline use](USAGE.md) · [Installation options](QUICKSTART.md) · [Runner changes](CHANGELOG.md).

### Watch your own stream

From the clone, run `noisejev-download` and use the local model directory it prints in place of `MODEL_DIR` below:

```sh
python examples/live_monitor.py --model MODEL_DIR --replay examples/demo/input.wav
# Optional: capture a real microphone locally (requires a mono 16 kHz input and PortAudio).
python -m pip install sounddevice
python examples/live_monitor.py --model MODEL_DIR --mic
```

The first command feeds the WAV at playback speed **without playing sound** and runs inference as samples arrive. The second opens the microphone only when you start it. Neither saves nor uploads microphone audio. Ctrl+C stops it.

### Score a folder of recordings

```sh
noisejev-batch recordings/ --from-hub --device cuda:0 --out report
noisejev-batch recordings48/ --input-rate 48000 --from-hub --out report48
```

Choose one rate per run: 16 kHz by default, or 48 kHz classic mono PCM16 WAV
with the flag. Conversion resets for every file. Check `files.csv` for skips
and short files; if none were scored, the command exits nonzero. The report
lists alerts, affected files, alert rates and overlapping faults. [Details](USAGE.md#score-many-files-at-once).

**16 kHz benchmark:** On an RTX 5070, 6.6 hours of test speech (312 files)
took 86 seconds, **277× real time**. All 1,748 alert transitions matched streaming
in that historical run. [Compare alerts within the same runtime](USAGE.md#runtime-and-reproducibility).

For many live sources at once (microphones, channels, test lines), `StreamGroup` runs every stream through one loaded model and scores their hops together: one RTX 5070 kept up with **240 live streams** without a late decision. [Example and capacity table](USAGE.md#monitor-many-streams-from-one-process).

## What it detects

| Unwanted sound | Channel faults | Other changes |
|---|---|---|
| Background noise, music, mains hum, clicks | Clipping, low-pass filtering, high-pass filtering, codec artifacts, packet loss | Reverberation, pitch shift, time stretch |

**Background noise** means added sound under the voice that is neither speech nor music. The training mix had 4,068 noise episodes from four sources:
- 2,655 recorded environmental sounds from [FSD50K](https://zenodo.org/records/4060432), carrying 146 of FSD50K's 200 sound labels. These include household sounds, vehicles and traffic, rain and water, animals, alarms and tools. Wind was in 28 of these episodes.
- 829 babble episodes made by mixing speech.
- 489 generated white, pink or brown noise episodes.
- 95 recorded noises from [MUSAN](https://www.openslr.org/17/).

External checks used band-limited Gaussian noise on McGill speech, room babble (GaMMA) and simulated road noise (Kiel SPID). Wind has not been tested on its own.

RC1 adapts [FunAudioLLM’s Jev-Tiny audio encoder](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) with a GRU and label-specific pooling. Every 480 ms it scores the preceding 2.4 s. Multiple alerts can be open at once. Early decisions are marked as warm-up; silence can trigger a time-stretch alert. Listen to flagged segments before acting on them.

## How well does it work?

On the **570 labeled faults** used to select the checkpoint, RC1 caught **80.4%** and AADD v3.1 caught **74.0%**. On a separate test of **864 digital injections on McGill speech**, RC1 caught **93.4%** and AADD caught **94.4%**. These are not field measurements. The [model card](https://huggingface.co/kanutoCL/noiseJev-16k) gives false-alarm rates, latency, denominators, and results by fault. [AADD](https://github.com/gertelrina/aadd) is an independent detector, not our base model.

![Percentage comparison of six models on the same recordings. noiseJev RC1 identified 80.4% of faults and AADD v3.1 74.0%; within one second, 57.5% and 51.9%. At least one false alarm occurred on 2.4% and 5.7% of clean recordings, respectively. AST, CLAP, NISQA and DNSMOS identified 5–13% of faults.](assets/release-comparison.png)

This is the selection benchmark above, so it favours the checkpoint chosen on it. Detection uses all 570 faults as the denominator, misses included. False alarms count each of the 1,020 clean recordings once if any alert opened after warm-up. AST and CLAP are general-purpose audio models, and NISQA and DNSMOS estimate speech quality. Their weights stayed frozen, and their outputs were mapped to fault labels on development data. [Exact percentages](https://huggingface.co/kanutoCL/noiseJev-16k/blob/rc1-hub1/evaluation/release-comparison.md).

## How fast is it?

These measurements used 16 kHz input. They do not measure the 48 kHz conversion cost.

| Use | One RTX 5070, FP32 | PyTorch GPU memory |
|---|---|---:|
| One live stream (`noisejev`, `Detector`) | 6.8 ms per 0.48 s decision | 0.72 GiB |
| Many live streams in one process (`StreamGroup`) | 240 streams, every decision on time | 2.4 GiB |
| Folders of recordings (`noisejev-batch`) | 277× real time, same alerts as streaming | 1.2 GiB |
| CPU only (12-core Ryzen 9 9900X) | 9× real time streaming, 20× in batch | – |

The weights are 699 MB in FP32. A whole streaming process, CUDA context included, used 0.74–0.95 GiB of GPU memory. Timings vary by about 10% between runs. [Throughput by batch size and live capacity](USAGE.md#score-many-files-at-once).

## What lives where

**GitHub:** installable inference code for live streams, many streams at once and folders of recordings, plus tests and reproducible detection examples. **Hugging Face:** the frozen [RC1 weights and thresholds](https://huggingface.co/kanutoCL/noiseJev-16k/tree/rc1-hub1), [training-data description](https://huggingface.co/kanutoCL/noiseJev-16k/blob/rc1-hub1/evaluation/training-data.md), and evaluation. This is an inference release, not a full training pipeline.

Original noiseJev code: [Apache-2.0](LICENSE). **Weights: [CC BY-NC-SA 4.0](https://huggingface.co/kanutoCL/noiseJev-16k/blob/rc1-hub1/LICENSE)**. The code license does not grant commercial rights to the weights. [Third-party notices](NOTICE) · [Demo audio credit](examples/demo/PROVENANCE.md).
