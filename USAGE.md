# Run noiseJev-16k RC1 locally

Install the package in a fresh Python 3.10+ virtual environment (see [QUICKSTART.md](QUICKSTART.md); for CPU-only PyTorch, install `torch` from the PyTorch CPU wheel index first):

```sh
python -m pip install "noisejev @ git+https://github.com/KanuToCL/noiseJev"
noisejev recording.wav --from-hub
```

`--from-hub` fetches only `config.json` and `model.safetensors` from [kanutoCL/noiseJev-16k](https://huggingface.co/kanutoCL/noiseJev-16k/tree/6af51818202c2110e94bd0f424ac155a4f64e7e4) at the pinned revision `6af51818202c2110e94bd0f424ac155a4f64e7e4`, verifies their sizes and SHA-256 values against [export_manifest.json](export_manifest.json), and loads them with this package's code. No downloaded code runs. Add `--offline` to use only the local Hugging Face cache, or `--cache-dir DIR` to choose the cache. `noisejev-download` (or `noisejev.download_model()`) fetches and verifies without running inference and prints the directory.

For a local directory instead, use `noisejev recording.wav --model DIR`. It needs `model.safetensors` and `config.json` or `noisejev_config.json` (if both are present they must be identical). Add `--verify` to check the directory against the pinned hashes first. A full Hub snapshot also works this way, with either the installed `noisejev` command or, from inside the snapshot, `python -m pip install -r requirements.txt` and `python -m noisejev recording.wav --model .`.

The single-file CLI accepts an **uncompressed PCM16 WAV, one channel, 16,000 Hz** by default. [48 kHz input](#48-khz-input) requires an explicit option. It does not silently downmix or resample. Pass `--device cuda:0` to use an available CUDA-enabled PyTorch install; CPU is the default. The first run loads about 699 MB of weights. After installation and downloading the snapshot, inference needs **no network, original parent weights, LM, tokenizer or Hugging Face token**. This is a local Python runner, not a Transformers hosted pipeline.

Default output is one JSON line per alert opening (`kind: "on"`) or closing (`"off"`). An empty output means there were no transitions, not that the recording was verified fault-free. Use `--scores` to see all twelve scores for every complete 0.48 s hop. `time_s` is the end of that hop on the recording clock, not the wall time to compute it or an exact fault onset. Closings also lag: every hop scores the last 2.4 s, so an alert stays open until enough of the fault has left that window. In the [demo](examples/demo/) recordings, alerts closed a median of 1.9 s after the fault ended (range 1.5–2.9 s). `warmup: true` means the detector has not yet received a full 2.4 s window. The last partial hop is not scored; open alerts are not artificially closed at end of file.

**Tested CPU installation:** Python 3.11.9, PyTorch 2.9.1+cpu, NumPy 2.3.5, Transformers 5.3.0, safetensors 0.7.0 and huggingface_hub 1.33.0 on Windows, installed from the built wheel. To reproduce it, install `torch==2.9.1` from the PyTorch CPU wheel index and `numpy==2.3.5` before installing the package.

## 48 kHz input

**noiseJev-48K Lite** is an input adapter, not a new or compressed model.
Use the **GitHub package** (`0.2.0rc2`), not the Python code inside the Hub
snapshot. Work outside that snapshot so its `noisejev` folder cannot shadow
your installation. Supply a **48,000 Hz mono PCM16 WAV**; the header must
match the flag. Use classic RIFF/WAVE PCM (format tag 1), not float, RF64,
or WAVE_FORMAT_EXTENSIBLE. Python 3.11's `wave` module rejects extensible
headers. Export classic PCM16 for portability. Choose one model source:

```sh
noisejev recording.wav --input-rate 48000 --from-hub --scores
noisejev recording.wav --input-rate 48000 --model DIR --verify --scores
```

For streaming, create one `Stream48k` per continuous source. It shares the
loaded weights, not the original detector's history or active alerts. Feed
one-dimensional little-endian signed int16 NumPy arrays in order. Raw arrays
have no rate metadata: the caller must supply 48 kHz samples.

```python
import numpy as np
from noisejev import Detector, Stream48k, download_model

detector = Detector.from_pretrained(download_model())
stream = Stream48k(detector)
for chunk in np.array_split(np.zeros(23040, dtype="<i2"), 7):  # replace with your chunks
    for row in stream.process(chunk):
        print(row["end_sample"] / detector.sample_rate, len(row["scores"]))  # 0.48 12
stream.reset()  # only before a new recording or after a discontinuity
```

The adapter low-passes then takes every third sample. The 301-tap causal
filter passes through 7 kHz, rolls off to 8 kHz and suppresses higher
frequencies. **RC1 still analyzes 16 kHz audio**. There is no new high-band
detector, calibration or performance claim. The filter delays the signal
by 150 input samples (3.125 ms). That is not inference time or fault-to-alert
latency. Decisions still use a 2.4 s window and a 0.48 s hop.

All `end_sample` values count **16 kHz** samples, including alert times.
Divide by 16,000, not 48,000. No timestamps are shifted back. Output index
`k` uses input through index `3*k` (zero-based), so `N` cumulative input
samples produce `ceil(N/3)` output samples. A 7,680-sample decision can
therefore arrive after 23,038 inputs, then every 23,040. Empty chunks do
not flush. At EOF, stop feeding data: the last filter delay is not fully
represented; no tail, missing hop samples or alert closures are fabricated.

**Reproduce without a recording** from the source directory, with the package
installed. This creates a new file (never overwrites), with a seeded noise
burst between quiet sections. No speech or third-party audio is used.

```sh
python examples/input48.py --wav fixture48.wav --check-batch
noisejev fixture48.wav --input-rate 48000 --from-hub --scores
noisejev-batch fixture48.wav --input-rate 48000 --batch-size 1 --from-hub --out fixture-report
```

The script prints six rows, each with twelve scores and an events list.
`--check-batch` also verifies exact agreement with a batch-size-one replay.
The CLI prints the same six steps (0.48–2.88 s) and any events separately.
For local use pass `--model DIR` to the script and replace `--from-hub` with
`--model DIR --verify` in the CLI. This checks integration, not accuracy.
**Expected false alert:** on the CPU reference run, RC1 opened `time_stretch`
at 0.48 s during the initial silence. This is a warm-up false positive, not
an injected fault. The original 16 kHz runner does the same on the converted
signal. `Detector.process`, `StreamGroup` and the microphone example still
take 16 kHz input.

## Score many files at once

```sh
noisejev-batch recordings/ --from-hub --device cuda:0 --out report
noisejev-batch recordings48/ --input-rate 48000 --from-hub --out report48
```

Choose one command per input rate. The default is 16 kHz. The explicit flag
requires 48 kHz mono classic PCM16 WAVs. Files at a different rate are
skipped, not silently resampled. Input may be files or folders (recursive).
Use `--model DIR --verify` instead of `--from-hub` for local weights.

```python
from noisejev import Detector, download_model
from noisejev.batch import score_files

detector = Detector.from_pretrained(download_model())
for result in score_files(detector, ["fixture48.wav"], batch_size=1, input_rate=48000):
    print(result.status, result.duration_s, len(result.end_samples))  # ok 3.0 6
```

Each file gets fresh filter, window and alert state. Windows can share a
network call across files (`--batch-size`, default 64). Conversion reads at
most 65,536 frames per block; memory for per-hop scores and reports still
grows with the job. `input_frames` and `input_rate` describe the source.
`samples`, `end_samples` and alerts are on the **16 kHz** clock.

**Check coverage first.** `summary.json` has `status: "ok"` when all files
were scored. `partial` warns on stderr but exits 0: inspect `files.csv`.
Files with no complete detector hop are marked `too_short`. If every
file is skipped or too short, a diagnostic report says `no_scored_files`
and the command exits 1. Missing arguments, paths or an empty folder exit
2 before scoring. A skipped file is never counted as a clean one.

`audio_s` is total valid input duration, including short recordings.
`scored_audio_s` counts only files with decisions, including each such
file's final partial hop. Alert rates and flagged-time percentages use
this second duration; file percentages use `scored_files`. Throughput uses
ingested duration and `wall_s` includes reads, any conversion and scoring,
but not model load or report writing. The 3.125 ms signal delay is **not**
a per-block time cost to add to the job.

The report folder holds:

- `summary.md`: for each fault, files flagged, alerts, alerts per hour, flagged time, share of the audio and median alert length; faults flagged at the same time; the files with the most flagged time; skipped files.
- `summary.json`: the same numbers, plus the model, device, batch size and alert policy.
- `alerts.csv`: one row per alert, with file, fault, start and end on the recording clock, duration and peak score. It also marks alerts that opened during warm-up or were still open at the end of the file.
- `files.csv`: one row per file, with status, duration, alert count, faults flagged, and flagged seconds overall and for each fault.

**16 kHz reference measurements only.** On an RTX 5070, 6.6 hours of speech in 312 files took 86 s (277× real time, FP32, batch 64, reading the WAVs included), against 350 s (68×) for streaming. These numbers do not include 48 kHz conversion.

### Runtime and reproducibility

Use the package pin `transformers==5.3.0`. Changing Transformers versions
can change how the encoder interprets its positional settings, and therefore
its scores and alerts, even with identical weights and 16 kHz audio.
Record the runtime, device and batch size when comparing results. The 1,748
alert transitions below describe the historical run, not an expected count
across environments.

**Batch precision.** With `--batch-size 1` the scores matched `noisejev` exactly on the same runtime. Larger batches use other matrix kernels and moved scores by up to 1.5e-4 on those 312 files, where all 1,748 alert openings and closings matched streaming exactly. A score that close to a cutoff could still flip an alert, so use `--batch-size 1` when exact reproduction matters.

**Throughput.** Measured on 1.0 h of speech in 48 files, reading the WAVs included, FP32, on an RTX 5070 (12 GB) and a Ryzen 9 9900X (12 threads), with PyTorch 2.12 (CUDA 12.8 build):

| Mode | Real-time factor | ms per 0.48 s decision | PyTorch GPU memory |
|---|---:|---:|---:|
| `noisejev`, streaming one file after another | 71× | 6.8 | 0.72 GiB |
| `noisejev-batch --batch-size 1` | 65× | 7.4 | 0.72 GiB |
| `noisejev-batch --batch-size 16` | 260× | 1.9 | 0.80 GiB |
| `noisejev-batch` (default batch of 64) | 248× | 1.9 | 1.2 GiB |
| `noisejev-batch --batch-size 256` | 261× | 1.8 | 2.5 GiB |
| Four `noisejev` processes in parallel | 85× in total | | |
| CPU, streaming | 8.8× | 55 | |
| CPU, `noisejev-batch` | 20× | 23 | |

The GPU is the bottleneck: per decision the network takes about 1.7 ms, the CPU frontend 0.16 ms. Beyond a batch of about 16, larger batches only use more memory, and parallel processes share the same GPU rather than adding to it. Timings vary by about 10% between runs.

**Reading the numbers.** Times are on the alert clock. An alert opens at the end of the first hop whose score reaches the cutoff. It closes once the score has stayed below 0.8 × cutoff for the 1 s hold. Flagged spans therefore start late and end late, and durations run long, so counts and which files are affected are more reliable than durations. A file with no alerts is not proof that it is fault-free.

Try it on the two demo recordings:

```sh
noisejev-batch examples/demo --from-hub --out demo-report
```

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

## Monitor many streams from one process

```python
from noisejev import Detector, StreamGroup, download_model

detector = Detector.from_pretrained(download_model(), device="cuda:0")
group = StreamGroup(detector)  # one copy of the weights for every stream
# Each call: the newest samples from each source, under any key. A new key starts a stream.
out = group.process({"line-1": chunk1, "line-2": chunk2})
for key, rows in out.items():
    for row in rows:
        for event in row["events"]:
            print(key, event["kind"], event["label"], event["end_sample"] / detector.sample_rate)
group.reset("line-1")  # after an input gap on that source
```

Each key is an independent stream with the same windows, warm-up and alert rules as its own `Detector`. All hops completed in one call are scored together, up to `batch_size` windows (default 256) per network call. With `batch_size=1` the output equals separate detectors exactly. Every chunk is validated before any stream advances.

**Live capacity on one RTX 5070.** In a paced test every stream received a new 0.48 s hop of speech every 0.48 s, for 40 hops per row. A hop is late when scoring all streams takes longer than the 0.48 s until the next one arrives.

| Streams | Setup | Time to score one hop for all streams, median / 95th percentile | Late hops | PyTorch GPU memory |
|---:|---|---:|---:|---:|
| 32 | separate `Detector`s in one loop | 209 / 230 ms | 0 of 40 | 0.72 GiB |
| 48 | separate `Detector`s | 334 / 375 ms | 1 | 0.72 GiB |
| 64 | separate `Detector`s | 478 / 554 ms | 18 | 0.72 GiB |
| 64 | `StreamGroup` | 111 / 114 ms | 0 | 1.2 GiB |
| 128 | `StreamGroup` | 232 / 242 ms | 0 | 1.6 GiB |
| 192 | `StreamGroup` | 360 / 371 ms | 0 | 2.1 GiB |
| 240 | `StreamGroup` | 446 / 454 ms | 0 | 2.4 GiB |
| 256 | `StreamGroup` | 475 / 488 ms | 7 | 2.5 GiB |

The streams in a group wait for one shared call, so that time is added to every decision's latency: 58 ms with 32 streams, about 0.37 s with 192. Leave headroom for other GPU work; about 200 streams keeps the 95th percentile under 80% of a hop. The GPU was also driving the desktop during the test.

## Tests

```sh
python -m pip install pytest
python -m pytest
NOISEJEV_MODEL_DIR="$(noisejev-download)" python -m pytest tests/test_weights.py
```

The default suite needs no weights or network. The last line also loads the real RC1 weights.
