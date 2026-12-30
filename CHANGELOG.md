# Runner release notes

## 0.2.0rc2 — noiseJev-48K Lite · 48 kHz input adapter for noiseJev-16k RC1

- Opt in with `noisejev recording.wav --input-rate 48000 --from-hub` for
  uncompressed mono PCM16 WAVs, or use `Stream48k(detector)` for continuous
  mono PCM16LE arrays. [Usage and synthetic example](USAGE.md#48-khz-input).
- The adapter filters and downsamples 3:1. Content above 8 kHz is not
  available to RC1. The filter adds 3.125 ms of signal delay, not a measured
  decision time. Timestamps remain on the 16 kHz detector clock. No EOF padding.
- Offline batch: `noisejev-batch folder/ --input-rate 48000 --from-hub`
  or `score_files(..., input_rate=48000)`. Bounded conversion blocks, fresh
  state per file. Use classic mono PCM16 WAV. Both CLIs check the declared
  rate, bits, alignment and data length. The default remains 16 kHz.
- Mixed batches warn about skipped or too-short files. Zero scored files
  produce a diagnostic report and exit 1. Alert rates and percentages now
  exclude too-short audio at both rates; total input duration remains available.
- Stream groups and the microphone example remain 16 kHz only.
- **Runner only**: no new checkpoint, dependencies, labels or thresholds.
  The pinned Hub data and the Hub snapshot's 16 kHz runner are unchanged.
  The published RC1 benchmarks are not new adapter measurements.
- For reproducible comparisons, keep the pinned Transformers version.
  [Why runtime versions matter](USAGE.md#runtime-and-reproducibility).

Original code: [Apache-2.0](LICENSE). Separately downloaded weights:
[CC BY-NC-SA 4.0](https://huggingface.co/kanutoCL/noiseJev-16k/blob/rc1-hub1/LICENSE).
[Third-party terms and credits](NOTICE) are unchanged.
