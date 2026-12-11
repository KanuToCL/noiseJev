"""Digital fault injectors for the demo, following the McGill 12-fault recipe at its strong level.

Every injector returns the faulted version of clean[a:b]; the caller blends it in with
20 ms raised-cosine edges. Levels are relative to the *active* speech inside the episode.
"""
import io

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR = 16_000
EDGE = 320  # 20 ms

# McGill "strong" column. Severity is fixed before any detector run; see PROVENANCE.md.
STRONG = {
    "noise": {"snr_db": 0.0, "band_hz": [100, 7000]},
    "music": {"snr_db": 0.0},
    "reverb": {"wet": 0.85},
    "clipping": {"percentile": 75},
    "lowpass": {"cutoff_hz": 1400, "order": 6},
    "highpass": {"cutoff_hz": 950, "order": 6},
    "codec": {"format": "MP3", "compression_level": 0.985, "bitrate_mode": "CONSTANT"},
    "packet_loss": {"frame_ms": 20, "fraction": 0.26},
    "hum": {"f0_hz": 50, "harmonics": 6, "level_db": -16.0},
    "clicks": {"per_second": 16, "length_samples": [8, 39]},
    "pitch_shift": {"semitones": -7},
    "time_stretch": {"rate": 0.70},
}


def active_rms(x, frame=320, floor_db=-35.0):
    """RMS over 20 ms frames within floor_db of the loudest frame (a simple speech-activity gate)."""
    n = len(x) // frame * frame
    power = np.mean(x[:n].reshape(-1, frame) ** 2, axis=1)
    keep = power >= power.max() * 10 ** (floor_db / 10)
    return float(np.sqrt(power[keep].mean()))


def _scale_to(additive, reference_rms, db):
    return additive * (reference_rms * 10 ** (db / 20) / np.sqrt(np.mean(additive ** 2)))


def noise(clean, a, b, rng, p):
    sos = butter(4, p["band_hz"], btype="bandpass", fs=SR, output="sos")
    additive = sosfilt(sos, rng.standard_normal(b - a + SR))[SR:]
    return clean[a:b] + _scale_to(additive, active_rms(clean[a:b]), -p["snr_db"])


def music(clean, a, b, rng, p, donor):
    crop = donor[: b - a].astype(np.float64)
    return clean[a:b] + _scale_to(crop, active_rms(clean[a:b]), -p["snr_db"])


def reverb(clean, a, b, rng, p, rir):
    h = rir / np.max(np.abs(rir))
    start = max(0, a - len(h))  # include speech history so the tail entering the window is real
    wet = fftconvolve(clean[start:b], h)[a - start:b - start]
    wet *= np.sqrt(np.mean(clean[a:b] ** 2) / np.mean(wet ** 2))
    return (1 - p["wet"]) * clean[a:b] + p["wet"] * wet


def clipping(clean, a, b, rng, p):
    level = np.percentile(np.abs(clean[a:b]), p["percentile"])
    return np.clip(clean[a:b], -level, level)


def _butter(clean, a, b, p, kind):
    sos = butter(p["order"], p["cutoff_hz"], btype=kind, fs=SR, output="sos")
    return sosfilt(sos, clean[:b])[a:b]  # causal, with real history


def lowpass(clean, a, b, rng, p):
    return _butter(clean, a, b, p, "lowpass")


def highpass(clean, a, b, rng, p):
    return _butter(clean, a, b, p, "highpass")


def codec(clean, a, b, rng, p):
    """Encode a padded excerpt as MP3 with libsndfile, decode, and undo the codec delay."""
    import soundfile as sf

    pad = SR
    lo, hi = max(0, a - pad), min(len(clean), b + pad)
    excerpt = clean[lo:hi]
    buf = io.BytesIO()
    sf.write(buf, excerpt, SR, format="MP3", compression_level=p["compression_level"],
             bitrate_mode=p["bitrate_mode"])
    decoded = sf.read(io.BytesIO(buf.getvalue()), dtype="float64")[0]
    seg = excerpt[pad:pad + 4 * SR]
    shifts = [d for d in range(-4000, 4000) if pad + d + len(seg) <= len(decoded)]
    delay = max(shifts, key=lambda d: np.dot(seg, decoded[pad + d:pad + d + len(seg)]))
    p["measured_delay_samples"] = delay
    p["approx_kbps"] = round(len(buf.getvalue()) * 8 / (len(excerpt) / SR) / 1000, 1)
    aligned = decoded[a - lo + delay:a - lo + delay + (b - a)]
    if len(aligned) != b - a:
        raise ValueError("MP3 decode shorter than the episode")
    return aligned


def packet_loss(clean, a, b, rng, p):
    out = clean[a:b].copy()
    frame = SR * p["frame_ms"] // 1000
    count = (b - a) // frame
    lost = rng.choice(count, size=round(count * p["fraction"]), replace=False)
    for k in lost:
        out[k * frame:(k + 1) * frame] = 0
    p["lost_frames"] = int(len(lost))
    return out


def hum(clean, a, b, rng, p):
    t = np.arange(b - a) / SR
    tone = sum(np.sin(2 * np.pi * p["f0_hz"] * k * t) / k for k in range(1, p["harmonics"] + 1))
    return clean[a:b] + _scale_to(tone, active_rms(clean[a:b]), p["level_db"])


def clicks(clean, a, b, rng, p):
    out = clean[a:b].copy()
    peak = np.max(np.abs(out))
    stratum = SR // p["per_second"]
    lo, hi = p["length_samples"]
    for s in range(0, b - a - stratum + 1, stratum):
        n = int(rng.integers(lo, hi + 1))
        at = s + int(rng.integers(0, stratum - n))
        out[at:at + n] += rng.choice((-1, 1)) * rng.uniform(0.6, 1.0) * peak * np.hanning(n)
    p["count"] = (b - a) // stratum
    return out


def pitch_shift(clean, a, b, rng, p):
    import librosa

    pad = SR // 2
    lo, hi = max(0, a - pad), min(len(clean), b + pad)
    shifted = librosa.effects.pitch_shift(clean[lo:hi], sr=SR, n_steps=p["semitones"])
    return shifted[a - lo:b - lo]


def time_stretch(clean, a, b, rng, p):
    """Fixed-length insertion: play the next (rate x length) of speech stretched to fill the episode."""
    import librosa

    source = clean[a:a + int(np.ceil((b - a) * p["rate"])) + SR // 2]
    stretched = librosa.effects.time_stretch(source, rate=p["rate"])
    if len(stretched) < b - a:
        raise ValueError("Stretched excerpt shorter than the episode")
    return stretched[:b - a]


INJECTORS = {
    "noise": noise, "music": music, "reverb": reverb, "clipping": clipping,
    "lowpass": lowpass, "highpass": highpass, "codec": codec, "packet_loss": packet_loss,
    "hum": hum, "clicks": clicks, "pitch_shift": pitch_shift, "time_stretch": time_stretch,
}


def blend(signal, clean, faulted, a, b):
    """Replace clean[a:b] with the faulted excerpt using 20 ms raised-cosine transitions."""
    w = np.ones(b - a)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(EDGE) / (EDGE - 1))
    w[:EDGE], w[-EDGE:] = ramp, ramp[::-1]
    signal[a:b] = clean[a:b] * (1 - w) + faulted * w
