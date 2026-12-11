"""Rebuild a twelve-fault demo WAV, replay the frozen RC1 detector, and export the page data.

Two layouts: `single` (one fault at a time, 151 s; the dashboard) and `pairs` (six slots of two
staggered, overlapping faults, 56.5 s; the matrix view and video).
Sections: constants and schedule · source loading · build_audio · run_detector · export.
"""
import argparse
import base64
import hashlib
import json
import wave
from pathlib import Path

import numpy as np

from faults import INJECTORS, SR, STRONG, active_rms, blend
from scoring import score

MODEL = "kanutoCL/noiseJev-16k"
REV = "6af51818202c2110e94bd0f424ac155a4f64e7e4"
WEIGHTS_HASH = "483cf230eb172a5ca25bab5fd45fdc0a9e1bdb01af2eedafdbe1ef6152f6ce55"
POLICY_HASH = "8dddd41fa9f2a38ee30c9d6d40667b08795e388cd6909c3495cc92e103b6a717"

SPEAKER = "p225"                       # VCTK 0.92, mic1, silence-trimmed FLAC
MUSIC = "music/rfm/music-rfm-0049.wav"  # MUSAN, test split: "George Street Shuffle", Kevin MacLeod
MUSIC_CROP_S = 30.0
RIR = "simulated_rirs/largeroom/Room002/Room002-00001.wav"  # RIRS_NOISES: first test-split large room
SEED = 20261211
GAP_S = 0.2           # silence between utterances
SPEECH_RMS = 0.05     # active-speech level after one global gain
LEAD_S, EPISODE_S, PERIOD_S, TAIL_S = 7.0, 6.0, 12.0, 6.0
# Commonly confused pairs (noise/music, lowpass/codec, pitch/stretch, clicks/packet loss) are never adjacent.
ORDER = ["noise", "hum", "lowpass", "clicks", "pitch_shift", "music",
         "clipping", "codec", "packet_loss", "reverb", "highpass", "time_stretch"]

# Pairs layout: the second fault starts PAIR_STAGGER_S into the first, so each slot shows one onset
# alone and then both faults together. Pairs avoid masking (e.g. 0 dB noise would bury hum or clicks),
# and within a pair the first fault is the one that happens earlier in a real signal chain
# (room before codec, processing before transmission loss).
PAIRS = [("noise", "highpass"), ("hum", "lowpass"), ("pitch_shift", "clicks"),
         ("music", "clipping"), ("reverb", "codec"), ("time_stretch", "packet_loss")]
PAIR_LEAD_S, PAIR_EPISODE_S, PAIR_STAGGER_S, PAIR_PERIOD_S, PAIR_TAIL_S = 3.0, 5.0, 2.5, 8.5, 3.0


def sha256_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def schedule(layout="single"):
    """(label, start_sample, end_sample) in start order, and the clip length in samples."""
    rng = np.random.default_rng(SEED)
    slots = []
    if layout == "single":
        for k, label in enumerate(ORDER):
            start = LEAD_S + k * PERIOD_S + rng.uniform(0, 0.48)  # onset phase not aligned to the hop
            slots.append((label, round(start * SR), round((start + EPISODE_S) * SR)))
        return slots, round((LEAD_S + (len(ORDER) - 1) * PERIOD_S + EPISODE_S + TAIL_S) * SR)
    for k, pair in enumerate(PAIRS):
        for j, label in enumerate(pair):
            start = PAIR_LEAD_S + k * PAIR_PERIOD_S + j * PAIR_STAGGER_S + rng.uniform(0, 0.48)
            slots.append((label, round(start * SR), round((start + PAIR_EPISODE_S) * SR)))
    last = PAIR_LEAD_S + (len(PAIRS) - 1) * PAIR_PERIOD_S + PAIR_STAGGER_S + 0.48 + PAIR_EPISODE_S
    return slots, round((last + PAIR_TAIL_S) * SR)


def load_speech(vctk_dir, n_samples):
    import soundfile as sf
    from scipy.signal import resample_poly

    files = sorted(Path(vctk_dir, SPEAKER).glob(f"{SPEAKER}_*_mic1.flac"))
    parts, used, total = [], [], 0
    for f in files:
        x, rate = sf.read(f, dtype="float64")
        if rate != 48_000 or x.ndim != 1:
            raise ValueError(f"Unexpected VCTK format in {f}")
        x = resample_poly(x, 1, 3)
        parts += [x, np.zeros(round(GAP_S * SR))]
        used.append({"file": f.name, "sha256": sha256_file(f)})
        total += len(x) + round(GAP_S * SR)
        if total >= n_samples:
            break
    speech = np.concatenate(parts)[:n_samples]
    speech[-320:] *= np.linspace(1, 0, 320)
    return speech * (SPEECH_RMS / active_rms(speech)), used


def load_wav16(path):
    import soundfile as sf

    x, rate = sf.read(path, dtype="float64")
    if rate != SR or x.ndim != 1:
        raise ValueError(f"Expected 16 kHz mono: {path}")
    return x


def build_audio(clean, musan_dir, rirs_dir, layout="single"):
    slots, n = schedule(layout)
    signal = clean.copy()
    donors = {"music": load_wav16(Path(musan_dir, MUSIC))[round(MUSIC_CROP_S * SR):],
              "reverb": load_wav16(Path(rirs_dir, RIR))}
    injections = []
    for k, (label, a, b) in enumerate(slots):
        params = json.loads(json.dumps(STRONG[label]))
        rng = np.random.default_rng([SEED, k])
        extra = (donors[label],) if label in donors else ()
        # Overlapping faults stack: each acts on what is already there. The single layout keeps
        # clean speech as the base so its published clip rebuilds bit for bit.
        base = clean if layout == "single" else signal.copy()
        faulted = INJECTORS[label](base, a, b, rng, params, *extra)
        gain = 1.0
        blend(signal, base, faulted, a, b)
        while np.max(np.abs(signal[a:b])) > 0.99:  # recipe: one scalar on the difference only
            gain *= 0.97
            blend(signal, base, base[a:b] + gain * (faulted - base[a:b]), a, b)
        if gain < 0.65:
            raise ValueError(f"{label}: needed difference gain {gain:.2f} < 0.65")
        injections.append(dict(label=label, start_sample=a, end_sample=b, level="strong",
                               difference_gain=round(gain, 4), **params))
    assert len(signal) == n and np.abs(signal).max() < 1
    return np.rint(signal * 32767).astype("<i2"), injections


def write_wave(path, pcm):
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, SR, 0, "NONE", "not compressed"))
        w.writeframes(pcm.tobytes())


def load_detector(model_dir):
    import torch
    from noisejev import Detector

    if sha256_file(model_dir / "model.safetensors") != WEIGHTS_HASH:
        raise ValueError("Expected the published RC1 weights")
    cfg = model_dir / "noisejev_config.json"
    if not cfg.is_file():
        cfg = model_dir / "config.json"
    if sha256_file(cfg) != POLICY_HASH:
        raise ValueError("Expected RC1's original operating policy")
    torch.set_num_threads(8)
    return Detector.from_pretrained(model_dir, device="cpu")


def run_detector(det, pcm):
    det.reset()
    events, hops = [], []
    for i in range(0, len(pcm), det.hop):
        for row in det.process(pcm[i:i + det.hop]):
            n = row["end_sample"]
            hops.append({"end_sample": n, "scores": row["scores"]})
            events.extend(dict(e, warmup=n < det.window) for e in row["events"])
    return events, hops


def export_page_data(trace, wav_path, out):
    """data.js lets the page run from file:// (no fetch); the WAV bytes are embedded once."""
    payload = dict(trace, wav_base64=base64.b64encode(wav_path.read_bytes()).decode("ascii"))
    out.write_text("window.NOISEJEV_DEMO = " + json.dumps(payload, separators=(",", ":")) + ";\n",
                   encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vctk", type=Path, required=True, help="VCTK 0.92 wav48_silence_trimmed directory")
    parser.add_argument("--musan", type=Path, required=True, help="MUSAN root (contains music/)")
    parser.add_argument("--rirs", type=Path, required=True, help="RIRS_NOISES root (contains simulated_rirs/)")
    parser.add_argument("--model", type=Path, help="Complete local RC1 snapshot; enables trace export")
    parser.add_argument("--layout", choices=("single", "pairs"), default="single")
    parser.add_argument("--out", type=Path, help="Default: this folder (single) or pairs/ (pairs)")
    args = parser.parse_args()
    if args.out is None:
        args.out = Path(__file__).parent / ("" if args.layout == "single" else "pairs")
    _, n = schedule(args.layout)
    clean, speech_files = load_speech(args.vctk, n)
    pcm, injections = build_audio(clean, args.musan, args.rirs, args.layout)
    args.out.mkdir(parents=True, exist_ok=True)
    wav_path = args.out / "input.wav"
    write_wave(wav_path, pcm)
    print(f"wrote {wav_path} ({len(pcm) / SR:.2f} s, sha256 {sha256_file(wav_path)})")
    if args.model is None:
        return
    import torch
    det = load_detector(args.model)
    clean_pcm = np.rint(clean * 32767).astype("<i2")
    clean_events, _ = run_detector(det, clean_pcm)
    events, hops = run_detector(det, pcm)
    outcomes = score(injections, events, SR, det.window)
    sources = dict(
        speech=dict(corpus="VCTK 0.92", speaker=SPEAKER, mic="mic1", files=speech_files),
        music=dict(corpus="MUSAN", file=MUSIC, crop_start_s=MUSIC_CROP_S,
                   sha256=sha256_file(Path(args.musan, MUSIC))),
        rir=dict(corpus="RIRS_NOISES", file=RIR, sha256=sha256_file(Path(args.rirs, RIR))),
    )
    trace = dict(
        schema="noisejev.demo.v2", model=MODEL, revision=REV, device="cpu",
        # Alert times can move by a hop between PyTorch builds; record the one that made this trace.
        runtime=dict(torch=torch.__version__, numpy=np.__version__, threads=torch.get_num_threads()),
        audio_sha256=sha256_file(wav_path), sample_rate=SR, n_samples=len(pcm),
        hop_samples=det.hop, window_samples=det.window, labels=list(det.labels),
        thresholds=det.policy.thresholds, off_ratio=det.policy.off_ratio,
        hold_samples=det.policy.hold_samples, seed=SEED, layout=args.layout, sources=sources,
        injections=injections, outcomes=outcomes,
        clean_control=dict(seconds=len(clean_pcm) / SR,
                           openings=[e for e in clean_events if e["kind"] == "on"]),
        events=events, hops=hops)
    (args.out / "trace.json").write_text(json.dumps(trace, indent=1) + "\n", encoding="utf-8")
    export_page_data(trace, wav_path, args.out / "data.js")
    print(json.dumps(outcomes["summary"]))
    for ep in outcomes["episodes"]:
        delay = "" if ep["delay_s"] is None else f"+{ep['delay_s']:.2f} s"
        print(f"{ep['label']:13s} {ep['start_s']:7.2f}-{ep['end_s']:7.2f}  {ep['outcome']:8s} {delay}")
    for x in outcomes["extra"]:
        print(f"extra {x['kind']:11s} {x['label']:13s} at {x['time_s']:7.2f} during {x['during']}")
    print("clean control openings:", trace["clean_control"]["openings"])


if __name__ == "__main__":
    main()
