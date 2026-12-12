"""Score many recordings faster than real time, with the decisions of the streaming runner.

Each file is scored as if streamed through `Detector.process` from a reset state: one decision per
complete 0.48 s hop over the newest 2.4 s (right-padded with zeros during warm-up); the last
partial hop is not scored. Each file gets its own stream (`Detector.new_stream`), so its windows come
from the same code as streaming; they are built lazily and consecutive files share network batches.
Each file's scores are then replayed through that stream's alert policy, in order.

With `batch_size=1` the scores are identical to `Detector.process`. Larger batches use other
matrix kernels, which moved scores by up to 1.5e-4 on a 312-file CUDA test; an alert changes only
if a score sits that close to a cutoff (none did there).
"""
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import wave

import numpy as np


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
    def __init__(self, result, stream=None, pcm=None):
        self.result, self.stream = result, stream
        self.n = 0 if pcm is None else len(pcm) // stream.hop
        self.hops = None if pcm is None else stream._advance(pcm)
        self.scores = None if pcm is None else np.empty((self.n, len(stream.labels)), np.float32)
        self.filled = 0


def _replay(job):
    result = job.result
    if job.scores is None:  # skipped file
        return result
    stream = job.stream
    result.end_samples = np.arange(1, job.n + 1, dtype=np.int64) * stream.hop
    result.scores = job.scores
    for end, row in zip(result.end_samples, job.scores):
        result.events += stream.policy.update(dict(zip(stream.labels, row.tolist())), int(end))
    job.stream = job.hops = None
    return result


def score_files(detector, paths, batch_size=64):
    """Yield a FileResult per path, in order. The detector's own stream state is not touched."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    jobs, windows, owners = deque(), [], []

    def run():
        for (job, k), row in zip(owners, detector.score_windows(windows)):
            job.scores[k] = row
            job.filled += 1
        windows.clear()
        owners.clear()

    def finished():
        while jobs and jobs[0].filled == jobs[0].n:
            yield _replay(jobs.popleft())

    for path in paths:
        try:
            pcm = read_pcm16(path)
        except ValueError as error:
            jobs.append(_Job(FileResult(Path(path), str(error))))
            yield from finished()
            continue
        job = _Job(FileResult(Path(path), "ok", len(pcm)), detector.new_stream(), pcm)
        if job.n == 0:
            job.result.status = "too_short"
        jobs.append(job)
        for k, (_, window) in enumerate(job.hops):
            windows.append(window)
            owners.append((job, k))
            if len(windows) == batch_size:
                run()
                yield from finished()
        yield from finished()
    if windows:
        run()
    yield from finished()
