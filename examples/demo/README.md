# Watch noiseJev call twelve faults

Open [the dashboard](index.html) after cloning; it runs offline from `file://`, with no server or network. One 151-second recording contains each of RC1’s twelve fault types, injected one at a time with clean speech in between. Press play:

- **Twelve lamps** wait in standby. A lamp lights while RC1 has that alert open. Its bar shows the live score on a log-odds scale, and its tick marks RC1’s alert threshold.
- **Spectrogram and spectrum** are computed in the browser from the audio you hear, so each fault is visible too: hum lines at 50/100/150 Hz, the cut above 1.4 kHz, dropped packets, and so on.
- **Scoring** happens as each fault passes. A fault is *detected* when the same-type alert opens after the fault starts and while it is still inside RC1’s 2.4 s view. Otherwise it is *missed*. Alerts on clean speech are *false alarms*, and alerts of another type during a fault are counted as *extra*.

Click a lamp or the timeline to jump; `index.html#t=67` opens at 1:07.

**Result on this clip:**

| Measure | Value |
|---|---|
| Detected | 12 of 12, all before the fault ended |
| Within 1 s | 5 |
| Median delay | 1.24 s after injection |
| False alarms on clean speech | 0 |
| Extra alerts | 2 time-stretch alerts, during the pitch shift and the music |
| Clean control (same speech, nothing added) | 0 alerts in 151 s |

**Matrix view.** [matrix.html](matrix.html) is a plain, condensed version. A spectrogram sits on top and a row for each fault type runs beneath it, on one time axis, with a line moving through both. As the line passes, markers appear: a green ▲ for detected (with its delay), a red ● for missed, an orange ■ for wrong type or false alarm, and a gray ◆ for any other flag. A line runs from each alert marker for as long as RC1 keeps that alert open, and a short cap marks where it closed. It plays a 56.5 s clip in which the twelve faults overlap in six staggered pairs. RC1 caught all 12, with a median delay of 0.43 s. Both alerts of every pair were open at the same time, and there was one wrong-type alert. [PROVENANCE.md](PROVENANCE.md#the-pairs-clip-matrix-view) has the details.

One recording is a demonstration, not an accuracy estimate. See the [model card](https://huggingface.co/kanutoCL/noiseJev-16k) for the 864-injection external test (93.4% caught), where reverberation was the weakest type.

## What is real

The lamps, scores and alerts are the saved decisions of the frozen RC1 model on [input.wav](input.wav), recorded in [trace.json](trace.json). The weights and thresholds are pinned and unchanged, and every 480 ms hop is included. Nothing in the browser runs the model; the page replays the trace on the audio clock. Fault levels were fixed before the detector ran. [PROVENANCE.md](PROVENANCE.md) gives the recipe, sources, licences and hashes.

## Files

| File | Role |
|---|---|
| `index.html`, `dashboard.css`, `js/` | The page. Classic scripts only, so it works from `file://` |
| `data.js` | Generated: `trace.json` plus the WAV as base64, so the page needs no `fetch` |
| `input.wav` | The exact 16 kHz PCM16 input |
| `trace.json` | Injections, scored outcomes, clean control, every hop’s 12 scores and every alert transition |
| `matrix.html`, `matrix.css`, `js/views-matrix.js`, `js/matrix-app.js` | The plain matrix view of the pairs clip |
| `noisejev-rc1-matrix.mp4` | 56.5 s video of the matrix view with the clip’s audio (1920×1080, 30 fps, H.264/AAC, 3.8 MB), rendered frame by frame from `matrix.html?capture` |
| `pairs/` | The 56.5 s overlapping-pairs clip: `input.wav`, `trace.json`, `data.js` |
| `recipe.py`, `faults.py`, `scoring.py` | Rebuild the audio, replay RC1, score it and regenerate `data.js` (`--layout pairs` for `pairs/`) |
| `dashboard.png` | Still of the page at 2:08, used in the repository README |
