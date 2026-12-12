# noiseJev quickstart

Local runner for **noiseJev-16k RC1**, a streaming detector for twelve kinds of speech audio fault. The code is this package; the weights and alert policy come from [kanutoCL/noiseJev-16k](https://huggingface.co/kanutoCL/noiseJev-16k/tree/6af51818202c2110e94bd0f424ac155a4f64e7e4) at the pinned revision `6af51818202c2110e94bd0f424ac155a4f64e7e4`.

## Install

Python 3.10 or newer (tested on 3.11), in a fresh virtual environment. For a CPU-only machine, install PyTorch from its CPU index first:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install "noisejev @ git+https://github.com/KanuToCL/noiseJev"
```

## Run on a WAV

```sh
noisejev recording.wav --from-hub
```

The first run downloads only `config.json` and `model.safetensors` (about 699 MB) from the pinned revision into the Hugging Face cache, and checks both against pinned sizes and SHA-256 values before loading. Nothing downloaded is executed. Later runs reuse the cache; add `--offline` to forbid network access.

Input must be an uncompressed **mono, 16 kHz, 16-bit PCM WAV**. Output is one JSON line per alert opening or closing; `--scores` adds all twelve scores for every 0.48 s hop. `--device cuda:0` uses a CUDA build of PyTorch.

## Score a folder

```sh
noisejev-batch recordings/ --from-hub --device cuda:0 --out report
```

Scores every WAV under the folder with the same alert rules as streaming, faster than real time. Writes `summary.md` with fault statistics across files, plus `alerts.csv`, `files.csv` and `summary.json`. See [USAGE.md](USAGE.md#score-many-files-at-once).

## Offline or air-gapped

```sh
noisejev-download                      # prints the verified local directory
noisejev recording.wav --model DIR --verify
```

`--model DIR` accepts any directory with `model.safetensors` and `config.json` (or `noisejev_config.json`), such as a full Hub snapshot. `--verify` checks it against the pinned hashes first.

## Python

```python
from noisejev import Detector, download_model

detector = Detector.from_pretrained(download_model(), device="cpu")
for step in detector.process(samples):  # successive mono 16 kHz PCM16 or [-1, 1] float chunks
    for event in step["events"]:
        print(event["kind"], event["label"], event["end_sample"] / detector.sample_rate)
```

See [USAGE.md](USAGE.md) for the output format, warm-up and policy details. To monitor many live sources from one process with one copy of the weights, use `StreamGroup` ([example](USAGE.md#monitor-many-streams-from-one-process)).

## Licenses

Original noiseJev code: Apache-2.0 (`LICENSE`, `NOTICE`). Weights, downloaded separately: CC BY-NC-SA 4.0 (non-commercial), adapted from FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny. Bundled Jev code and the mel filter bank keep their own terms; see `notices/`. The wheel ships all of these under its `.dist-info/licenses/`.
