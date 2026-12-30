"""Score many recordings faster than real time, with the decisions of the streaming runner.

Each file is scored as if streamed through `Detector.process` from a reset state: one decision per
complete 0.48 s hop over the newest 2.4 s (right-padded with zeros during warm-up); the last
partial hop is not scored. Each file gets its own stream (`Detector.new_stream`), so its windows come
from the same code as streaming; they are built lazily and consecutive files share network batches.
Each file's scores are then replayed through that stream's alert policy, in order.

With `batch_size=1` the scores are identical to `Detector.process`. Larger batches use other
matrix kernels, which moved scores by up to 1.5e-4 on a 312-file 16 kHz CUDA test; an alert changes only
if a score sits that close to a cutoff (none did there).
"""
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._wav import WavError, open_pcm16
from .adapter import Decimator48, FACTOR, INPUT_HZ

_BLOCK_FRAMES = 65536


@dataclass
class FileResult:
    """One recording. Samples and end_samples use 16 kHz; duration uses original frames."""
    path: Path
    status: str
    samples: int = 0
    end_samples: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    scores: np.ndarray = field(default_factory=lambda: np.empty((0, 0), np.float32))
    events: list = field(default_factory=list)
    input_rate: int = 16000
    input_frames: int | None = None

    @property
    def duration_s(self):
        return (self.samples if self.input_frames is None else self.input_frames) / self.input_rate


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
    with open_pcm16(path, 16000) as wav:
        return next(wav.blocks(max(1, wav.frames)), np.empty(0, "<i2"))


class _Job:
    def __init__(self, result, stream=None):
        self.result, self.stream = result, stream
        self.n = 0 if stream is None else result.samples // stream.hop
        self.scores = None if stream is None else np.empty((self.n, len(stream.labels)), np.float32)
        self.filled = 0

    def windows(self, wav):
        # A fresh phase, FIR history and detector per file. Never filter a full recording at once.
        converter = Decimator48() if self.result.input_rate == INPUT_HZ else None
        for block in wav.blocks(_BLOCK_FRAMES):
            pcm = converter.process(block) if converter else block
            for _, window in self.stream._advance(pcm):
                yield window


def _replay(job):
    result = job.result
    if job.scores is None:  # skipped file
        return result
    stream = job.stream
    result.end_samples = np.arange(1, job.n + 1, dtype=np.int64) * stream.hop
    result.scores = job.scores
    for end, row in zip(result.end_samples, job.scores):
        result.events += stream.policy.update(dict(zip(stream.labels, row.tolist())), int(end))
    job.stream = None
    return result


def score_files(detector, paths, batch_size=64, *, input_rate=16000):
    """Yield a FileResult per path. Only input_rate=48000 enables causal conversion.

    All files must match the requested rate. The supplied detector's state is untouched.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if input_rate not in (16000, INPUT_HZ) or detector.sample_rate != 16000:
        raise ValueError("input_rate must be 16000 or 48000 with a 16 kHz detector")
    factor = FACTOR if input_rate == INPUT_HZ else 1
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
        job = None
        try:
            with open_pcm16(path, input_rate) as wav:
                samples = (wav.frames + factor - 1) // factor
                status = "ok" if samples >= detector.hop else "too_short"
                result = FileResult(Path(path), status, samples, input_rate=input_rate, input_frames=wav.frames)
                if status == "too_short":
                    # Size and physical data extent are already verified. Do not retain
                    # a stream/tail behind a partially filled batch or run a useless FIR.
                    result.scores = np.empty((0, len(detector.labels)), np.float32)
                    job = _Job(result)
                else:
                    job = _Job(result, detector.new_stream())
                    for k, window in enumerate(job.windows(wav)):
                        windows.append(window)
                        owners.append((job, k))
                        if len(windows) == batch_size:
                            run()
                            yield from finished()
        except WavError as error:
            # A read may fail after some batches. Drop this file, not pending neighbours.
            while owners and owners[-1][0] is job:
                owners.pop()
                windows.pop()
            job = _Job(FileResult(Path(path), str(error), input_rate=input_rate))
        jobs.append(job)
        yield from finished()
    if windows:
        run()
    yield from finished()
