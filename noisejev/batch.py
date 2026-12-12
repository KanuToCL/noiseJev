"""Score many recordings faster than real time, with the decisions of the streaming runner.

Each file is scored as if streamed through `Detector.process` from a reset state: one decision per
complete 0.48 s hop over the newest 2.4 s (right-padded with zeros during warm-up); the last
partial hop is not scored. Windows are built lazily and consecutive files share network batches.
Each file's scores are then replayed through its own copy of the alert policy, in order.

With `batch_size=1` the scores are identical to `Detector.process`. Larger batches use other
matrix kernels, which moved scores by up to 1.5e-4 on a 312-file CUDA test; an alert changes only
if a score sits that close to a cutoff (none did there).
"""
from collections import deque
import copy
from dataclasses import dataclass, field
from pathlib import Path
import wave

import numpy as np
import torch

from .detector import _waveform


@dataclass
class FileResult:
    """One recording. `status` is "ok", "too_short" (under one hop) or why it was skipped."""
    path: Path
    status: str
    samples: int = 0
    end_samples: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    scores: np.ndarray = field(default_factory=lambda: np.empty((0, 0), np.float32))
    events: list = field(default_factory=list)


def find_wavs(inputs):
    """Files as given, plus every .wav under each folder (recursive), sorted and de-duplicated."""
    found = []
    for item in map(Path, inputs):
        if item.is_dir():
            found += sorted(p for p in item.rglob("*") if p.is_file() and p.suffix.lower() == ".wav")
        else:
            found.append(item)
    return list(dict.fromkeys(found))


def read_pcm16(path):
    """Samples of an uncompressed 16 kHz mono PCM16 WAV; ValueError with the reason otherwise."""
    try:
        with wave.open(str(path), "rb") as wav:
            fmt = (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype())
            if fmt != (16000, 1, 2, "NONE"):
                raise ValueError(f"not 16 kHz mono PCM16 ({fmt[0]} Hz, {fmt[1]} ch, {8 * fmt[2]}-bit)")
            return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    except (OSError, EOFError, wave.Error) as error:
        raise ValueError(f"unreadable WAV: {error}") from error


class _Job:
    def __init__(self, result, wave_f, hop):
        self.result, self.wave = result, wave_f
        self.n = len(wave_f) // hop
        self.scores = None
        self.filled = 0


def _window(wave_f, end, size):
    segment = wave_f[max(0, end - size):end]
    return segment if len(segment) == size else np.pad(segment, (0, size - len(segment)))


@torch.inference_mode()
def _score(detector, windows):
    with torch.autocast(device_type="cpu", enabled=False), torch.autocast(
            device_type=detector.device.type, enabled=False):
        mel = detector.frontend(np.stack(windows)).to(detector.device)
        return torch.sigmoid(detector.network(mel)).cpu().numpy()


def _replay(detector, job):
    result = job.result
    if job.scores is None:  # skipped file
        return result
    policy = copy.copy(detector.policy)
    policy.reset()
    result.end_samples = np.arange(1, job.n + 1, dtype=np.int64) * detector.hop
    result.scores = job.scores
    for end, row in zip(result.end_samples, job.scores):
        result.events += policy.update(dict(zip(detector.labels, row.tolist())), int(end))
    job.wave = None
    return result


def score_files(detector, paths, batch_size=64):
    """Yield a FileResult per path, in order. The detector's own stream state is not touched."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    jobs, windows, owners = deque(), [], []

    def run():
        for (job, k), row in zip(owners, _score(detector, windows)):
            job.scores[k] = row
            job.filled += 1
        windows.clear()
        owners.clear()

    def finished():
        while jobs and jobs[0].filled == jobs[0].n:
            yield _replay(detector, jobs.popleft())

    for path in paths:
        try:
            pcm = read_pcm16(path)
        except ValueError as error:
            jobs.append(_Job(FileResult(Path(path), str(error)), np.empty(0, np.float32), detector.hop))
            yield from finished()
            continue
        job = _Job(FileResult(Path(path), "ok", len(pcm)), _waveform(pcm), detector.hop)
        job.scores = np.empty((job.n, len(detector.labels)), np.float32)
        if job.n == 0:
            job.result.status = "too_short"
        jobs.append(job)
        for k in range(job.n):
            windows.append(_window(job.wave, (k + 1) * detector.hop, detector.window))
            owners.append((job, k))
            if len(windows) == batch_size:
                run()
                yield from finished()
        yield from finished()
    if windows:
        run()
    yield from finished()
