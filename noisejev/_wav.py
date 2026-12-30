"""Strict mono PCM16 WAV input shared by single-file and batch inference."""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import struct
from typing import BinaryIO
import wave

import numpy as np


class WavError(ValueError):
    """An input problem, distinct from an error raised by the detector."""


@dataclass
class PcmReader:
    file: BinaryIO
    frames: int

    def blocks(self, size):
        """Read the data chunk once, ignoring later metadata and never padding."""
        remaining = self.frames
        while remaining:
            count = min(remaining, size)
            try:
                raw = self.file.read(2 * count)
            except OSError as exc:
                raise WavError(f"unreadable WAV: {exc}") from exc
            if len(raw) != count * 2:
                raise WavError("Truncated WAV data")
            remaining -= count
            yield np.frombuffer(raw, dtype="<i2")


def _format(file, size, input_rate):
    if size < 16:
        raise WavError("unreadable WAV: short fmt chunk")
    tag, channels, hz, byte_rate, alignment, bits = struct.unpack("<HHIIHH", file.read(16))
    if (hz, channels, bits) != (input_rate, 1, 16):
        raise WavError(f"not {input_rate // 1000} kHz mono PCM16 ({hz} Hz, {channels} ch, {bits}-bit)")
    if tag == 0xfffe and input_rate == 16000:
        # Keep legacy 16 kHz extensible PCM only where the host wave module accepts it.
        pos = file.tell()
        file.seek(0)
        with wave.open(file, "rb"):
            pass
        file.seek(pos)
    elif tag != 1:
        raise WavError("expected classic PCM WAV (format tag 1)")
    if alignment != 2 or byte_rate != hz * 2:
        raise WavError("inconsistent PCM16 frame alignment or byte rate")


def _locate(file, input_rate):
    # wave.getsampwidth() rounds 12 bits up to two bytes; getnframes() floors
    # odd data sizes. Inspect the declared bits and bytes before accepting audio.
    limit = file.seek(0, 2)
    file.seek(0)
    riff, size, kind = struct.unpack("<4sI4s", file.read(12))
    if riff != b"RIFF" or kind != b"WAVE":
        raise WavError("unreadable WAV: expected RIFF/WAVE")
    limit = min(limit, size + 8)
    have_format = False
    while file.tell() + 8 <= limit:
        name, size = struct.unpack("<4sI", file.read(8))
        end = file.tell() + size
        if end > limit:
            raise WavError("Truncated WAV chunk")
        if name == b"data":
            if not have_format:
                raise WavError("unreadable WAV: missing fmt before data")
            if size % 2:
                raise WavError("Truncated PCM16 sample: odd data size")
            return PcmReader(file, size // 2)
        if name == b"fmt ":
            _format(file, size, input_rate)
            have_format = True
        file.seek(end + size % 2)  # RIFF chunks are word-aligned, including unknown metadata.
    raise WavError("unreadable WAV: missing data chunk")


@contextmanager
def open_pcm16(path, input_rate):
    try:
        file = Path(path).open("rb")
    except OSError as exc:
        raise WavError(f"unreadable WAV: {exc}") from exc
    with file:
        try:
            reader = _locate(file, input_rate)
        except (OSError, EOFError, struct.error, wave.Error) as exc:
            raise WavError(f"unreadable WAV: {exc}") from exc
        yield reader
