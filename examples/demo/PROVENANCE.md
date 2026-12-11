# What you're hearing

## Sources and terms

| Part | Source | Terms |
|---|---|---|
| Speech | VCTK speaker **p225** (mic1), utterances `p225_001`–`p225_026`: the “Please call Stella” elicitation paragraph and the Rainbow Passage, then two short sentences. Yamagishi, Veaux & MacDonald, *CSTR VCTK Corpus: English Multi-speaker Corpus for CSTR Voice Cloning Toolkit (version 0.92)*, University of Edinburgh CSTR, 2019, [doi:10.7488/ds/2645](https://doi.org/10.7488/ds/2645) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Music (one fault) | “George Street Shuffle” by Kevin MacLeod ([incompetech.com](https://incompetech.com)), 6 s from 0:30, as distributed in [MUSAN](https://www.openslr.org/17/) (`music/rfm/music-rfm-0049.wav`) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| Room (one fault) | [RIRS_NOISES](https://www.openslr.org/28/) simulated response `simulated_rirs/largeroom/Room002/Room002-00001.wav` (RT60 about 1.5 s) | Apache 2.0 |

This is real read speech, not cloned or synthesized. **VCTK is not among the sources of RC1’s fault-detection fine-tune** (LibriSpeech and Russian LibriSpeech). Data used to pretrain the Jev-Tiny encoder is not covered by that statement. The music track and the room are tagged **test** in the noiseJev source pools, so neither was used in RC1’s fine-tuning. The VCTK studio recordings are clean but not perfectly silent. The utterances are joined with 200 ms of digital silence; no fault is claimed outside the injected intervals.

## The recipe

The 48 kHz FLACs were polyphase-resampled to 16 kHz and concatenated. One global gain brought the active speech to an RMS of 0.05; the result was cut to 151.0 s. Twelve 6-second episodes start at 7 s + 12 s × *k*, each with a seeded offset in [0, 0.48) s so onsets don’t align with the detector’s hop. Each episode is blended in with 20 ms raised-cosine edges. **Outside the episodes, every PCM sample is identical to the unaltered speech.** No episode needed the recipe’s overflow gain.

Levels follow the **strong** column of the [McGill 12-fault recipe](https://huggingface.co/kanutoCL/noiseJev-16k/blob/rc1-hub1/evaluation/mcgill12/INPUT-RECIPE.md) behind RC1’s external test. They were fixed in `faults.py` before the detector was run, and nothing was re-run to change an outcome. The generators are our reimplementation, not that evaluation’s code. Pitch and time use librosa, reverb uses our own convolution, and the music and room come from the test split rather than the train-tagged pools that evaluation used. The order keeps commonly confused types apart: noise and music, low-pass and codec, pitch and time stretch, clicks and packet loss.

| # | Injected at | Fault | What was done |
|---|---|---|---|
| 1 | 7.15 s | Background noise | 100–7000 Hz band-limited Gaussian noise, 0 dB relative to the active speech |
| 2 | 19.13 s | Mains hum | 50 Hz plus 5 harmonics (1/k amplitudes), −16 dB relative to the active speech |
| 3 | 31.41 s | Low-pass | 6th-order causal Butterworth, 1400 Hz |
| 4 | 43.42 s | Clicks | 16 per second, one per stratum, Hann-shaped, 8–39 samples, 0.6–1.0 × local peak |
| 5 | 55.03 s | Pitch shift | −7 semitones (librosa 0.11 phase vocoder + resampling) |
| 6 | 67.24 s | Background music | Jazz crop above, 0 dB relative to the active speech |
| 7 | 79.06 s | Clipping | Hard clip at the 75th percentile of the episode’s absolute samples (no make-up gain) |
| 8 | 91.05 s | Codec | MP3 through libsndfile 1.2.2, constant mode, compression level 0.985 (about 8 kbps); 1105-sample codec delay removed by cross-correlation |
| 9 | 103.43 s | Packet loss | 26% of the 20 ms frames (78 of 300) set to zero |
| 10 | 115.44 s | Reverberation | Convolution with the room above, 85% wet, wet level matched to dry |
| 11 | 127.01 s | High-pass | 6th-order causal Butterworth, 950 Hz |
| 12 | 139.31 s | Time stretch | Slowed to 0.70× with pitch preserved (librosa); about 1.8 s of speech is skipped at the exit seam |

## What RC1 emitted

| Fault | Alert opened | Delay |
|---|---|---|
| Background noise | 7.68 s | +0.53 s |
| Mains hum | 21.60 s | +2.47 s |
| Low-pass | 34.56 s | +3.15 s |
| Clicks | 43.68 s | +0.26 s |
| Pitch shift | 58.56 s | +3.53 s |
| Background music | 67.68 s | +0.44 s |
| Clipping | 81.12 s | +2.06 s |
| Codec | 92.64 s | +1.59 s |
| Packet loss | 103.68 s | +0.25 s |
| Reverberation | 116.16 s | +0.72 s |
| High-pass | 128.16 s | +1.15 s |
| Time stretch | 140.64 s | +1.33 s |

**Extra alerts:** time stretch opened at 57.12 s during the pitch shift, and again at 69.60 s during the music. There were **no openings on clean speech** and none in warm-up. A **clean control**, the same 151 s with nothing injected, produced **no alerts**. Matching follows the published rule: a same-type opening at or after the onset whose 2.4 s evidence window overlaps the episode, with 0.1 s tolerance. Times are hop endpoints on the recording’s clock, not microphone-to-alert latency. [trace.json](trace.json) records all 314 completed 7,680-sample hops, all 12 scores per hop, and every transition.

## The pairs clip (matrix view)

[`pairs/`](pairs/) holds a condensed 56.5 s clip for [matrix.html](matrix.html) and the demo video. It uses the same voice, music, room, fault levels and injectors, but places the twelve faults as six overlapping pairs. Each fault lasts 5 s. The second fault of each pair starts about 2.5 s into the first, so the two overlap by 2.2–2.5 s. Slots start 8.5 s apart, which leaves 0.6–1.4 s of clean speech between pairs. The pairs were chosen so that neither fault masks the other; 0 dB noise, for example, would bury hum or clicks. Within each pair, the first fault is the one that happens earlier in a real signal chain: the room before the codec, processing before transmission loss. Where the two overlap, the second fault is applied to audio that already carries the first. Outside the faults, every sample equals the clean speech, and no fault needed its level reduced.

RC1 was trained on overlapping faults: in its training streams, about 31% of fault time had two or more faults at once. The published accuracy figures, however, come from one fault at a time. This clip shows one overlapping run, not an accuracy estimate.

| Pair | Fault | Injected | Alert opened | Delay |
|---|---|---|---|---|
| 1 | Background noise | 3.15–8.15 s | 3.84 s | +0.69 s |
| 1 | High-pass | 5.63–10.63 s | 5.76 s | +0.13 s |
| 2 | Mains hum | 11.91–16.91 s | 13.44 s | +1.53 s |
| 2 | Low-pass | 14.42–19.42 s | 15.36 s | +0.94 s |
| 3 | Pitch shift | 20.03–25.03 s | 20.16 s | +0.13 s |
| 3 | Clicks | 22.74–27.74 s | 23.04 s | +0.30 s |
| 4 | Background music | 28.56–33.56 s | 28.80 s | +0.24 s |
| 4 | Clipping | 31.05–36.05 s | 34.08 s | +3.04 s |
| 5 | Reverberation | 37.43–42.43 s | 37.92 s | +0.49 s |
| 5 | Codec | 39.94–44.94 s | 40.32 s | +0.38 s |
| 6 | Time stretch | 45.51–50.51 s | 46.08 s | +0.57 s |
| 6 | Packet loss | 48.31–53.31 s | 48.48 s | +0.17 s |

All 12 faults were detected before they ended: 10 within 1 s, median delay 0.43 s. In every pair both alerts were open at the same time, for 1.9–4.8 s. Five of the six second faults were caught while both faults were playing. Clipping under 0 dB music was caught 0.5 s after the music stopped.

One extra alert opened: time stretch at 21.12 s, the confusion also seen in the long clip. Its 2.4 s window covered the end of the low-pass and the start of the pitch shift. Because the clean gaps are shorter than RC1's 2.4 s window, no window in this clip sees only clean speech, so it cannot test false alarms. The clean control can: the same 56.5 s of speech with nothing injected produced no alerts.

Delays on a single clip depend on placement. An earlier version of this clip used the same pairs with longer gaps (10 s between slots). Run on the same PyTorch build, it gave pitch shift +4.25 s instead of +0.13 s, and a median of 0.56 s instead of 0.43 s. Only the spacing changed between the two versions.

`pairs/input.wav` has 903,680 samples and SHA-256 `e64fab15e861403a4aaebd137048ab1ff3a92b60e7b975bc62eb9740cbaba5b5`. Rebuild it by adding `--layout pairs` to the command below, which writes to `pairs/`.

## Reproduce

You need the three sources above on disk and the RC1 snapshot. From this folder, with the repository root on `PYTHONPATH`:

```sh
python -m pip install numpy==2.3.5 scipy==1.17.1 soundfile==0.14.0 librosa==0.11.0
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python recipe.py --vctk /path/to/VCTK-Corpus-0.92/wav48_silence_trimmed \
    --musan /path/to/musan --rirs /path/to/RIRS_NOISES \
    --model /path/to/rc1-snapshot
```

Without `--model`, only `input.wav` is written. With it, the script also writes `trace.json` and `data.js` and prints the outcomes. We used Python 3.11.9, NumPy 2.3.5, SciPy 1.17.1, soundfile 0.14.0 (libsndfile 1.2.2), librosa 0.11.0 and PyTorch 2.9.1+cpu, the build RC1’s release was verified with; with it, every alert in both traces, with its time and score, matches the published runner exactly. Each trace’s `runtime` field records the build, and its `sources` field lists the SHA-256 of every input file.

Other PyTorch builds can move an alert by one or more 0.48 s hops when a score sits close to its threshold. An earlier version of these traces, made with a PyTorch 2.12 preview build, detected the same 12 faults with the same extra alerts. However, 4 of the long clip’s 28 transitions and 6 of the pairs clip’s 26 fell on different hops. The largest shift was in the pairs clip, where the preview build opened the clipping alert 2.4 s earlier.

**Verification:** [RC1 model snapshot](https://huggingface.co/kanutoCL/noiseJev-16k/tree/6af51818202c2110e94bd0f424ac155a4f64e7e4), original FP32 weights and locked policy; `recipe.py` refuses other weights or thresholds.

| File | SHA-256 |
|---|---|
| [input.wav](input.wav) (2,416,000 samples, 151.0 s) | `7d0b7fd48c27229cb7debca64235e30816ca02c78f06c71ef6b35621c61404ee` |
| MUSAN `music-rfm-0049.wav` | `2580dc95bae7e05810d7519e0493a6fc3dfec5ac057eb2fbaae35d198a8da705` |
| RIRS_NOISES `Room002-00001.wav` | `c82988d9e25e9035310f8d5e0c3cc00b10893e10b60830c317ec277c19c5a4c7` |
