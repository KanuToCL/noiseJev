# Run noiseJev-16k RC1 locally

Install the package in a fresh Python 3.10+ virtual environment (see [QUICKSTART.md](QUICKSTART.md); for CPU-only PyTorch, install `torch` from the PyTorch CPU wheel index first):

```sh
python -m pip install "noisejev @ git+https://github.com/KanuToCL/noiseJev"
noisejev recording.wav --from-hub
```

`--from-hub` fetches only `config.json` and `model.safetensors` from [kanutoCL/noiseJev-16k](https://huggingface.co/kanutoCL/noiseJev-16k/tree/6af51818202c2110e94bd0f424ac155a4f64e7e4) at the pinned revision `6af51818202c2110e94bd0f424ac155a4f64e7e4`, verifies their sizes and SHA-256 values against [export_manifest.json](export_manifest.json), and loads them with this package's code. No downloaded code runs. Add `--offline` to use only the local Hugging Face cache, or `--cache-dir DIR` to choose the cache. `noisejev-download` (or `noisejev.download_model()`) fetches and verifies without running inference and prints the directory.

For a local directory instead, use `noisejev recording.wav --model DIR`. It needs `model.safetensors` and `config.json` or `noisejev_config.json` (if both are present they must be identical). Add `--verify` to check the directory against the pinned hashes first. A full Hub snapshot also works this way, with either the installed `noisejev` command or, from inside the snapshot, `python -m pip install -r requirements.txt` and `python -m noisejev recording.wav --model .`.

The CLI accepts an **uncompressed PCM16 WAV, one channel, 16,000 Hz**. It does not silently downmix or resample. Pass `--device cuda:0` to use an available CUDA-enabled PyTorch install; CPU is the default. The first run loads about 699 MB of weights. After installation and downloading the snapshot, inference needs **no network, original parent weights, LM, tokenizer or Hugging Face token**. This is a local Python runner, not a Transformers hosted pipeline.

Default output is one JSON line per alert opening (`kind: "on"`) or closing (`"off"`). An empty output means there were no transitions, not that the recording was verified fault-free. Use `--scores` to see all twelve scores for every complete 0.48 s hop. `time_s` is the end of that hop on the recording clock, not the wall time to compute it or an exact fault onset. Closings also lag: every hop scores the last 2.4 s, so an alert stays open until enough of the fault has left that window. In the [demo](examples/demo/) recordings, alerts closed a median of 1.9 s after the fault ended (range 1.5–2.9 s). `warmup: true` means the detector has not yet received a full 2.4 s window. The last partial hop is not scored; open alerts are not artificially closed at end of file.

**Tested CPU installation:** Python 3.11.9, PyTorch 2.9.1+cpu, NumPy 2.3.5, Transformers 5.3.0, safetensors 0.7.0 and huggingface_hub 1.33.0 on Windows, installed from the built wheel. To reproduce it, install `torch==2.9.1` from the PyTorch CPU wheel index and `numpy==2.3.5` before installing the package.

## Use chunks instead of a WAV

```python
import numpy as np
from noisejev import Detector, download_model

detector = Detector.from_pretrained(download_model(), device="cpu")  # or a local directory
# One input chunk; replace this example silence with samples from a mono 16 kHz stream.
samples = np.zeros(7680, dtype=np.int16)
for step in detector.process(samples):
    for event in step["events"]:
        print(event["kind"], event["label"], event["end_sample"] / detector.sample_rate)
detector.reset()  # before starting an unrelated recording
```

Feed successive 1-D arrays (signed PCM16 or floats in [-1, 1]) to the same detector, in order. Chunk size does not define hop size. Several labels may be open simultaneously; the scores do not sum to one. The provided label-specific open thresholds, 0.8 close ratio, 1 s hold, no autocast, and FP32 precision reproduce the selected operating policy. The loader sets the process-wide PyTorch matmul precision to highest and disables CUDA TF32; use a separate process if your other models require other settings. During warm-up it right-pads available samples with zeros. Keep or filter warm-up events explicitly; later closings can refer to an alert already open during warm-up.

## Tests

```sh
python -m pip install pytest
python -m pytest
NOISEJEV_MODEL_DIR="$(noisejev-download)" python -m pytest tests/test_weights.py
```

The default suite needs no weights or network. The last line also loads the real RC1 weights.
