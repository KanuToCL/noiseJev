"""Strict WAV declarations; do not silently round invalid bit depths or byte counts."""
import struct

import numpy as np
import pytest

from noisejev import __main__ as cli
from noisejev.batch import read_pcm16, score_files
from test_batch import write_wav


@pytest.mark.parametrize("rate", [16000, 48000])
@pytest.mark.parametrize("field", ["bits", "odd", "truncated", "alignment", "byte_rate", "float"])
def test_bad_header_rejected_before_stream_load_and_reported_per_file(
        tmp_path, make_detector, monkeypatch, field, rate):
    path = write_wav(tmp_path / "malformed.wav", np.zeros(23040), rate)
    data = bytearray(path.read_bytes())
    if field == "bits":
        struct.pack_into("<H", data, 34, 12)
    elif field == "odd":
        struct.pack_into("<I", data, 40, 46079)  # physical last byte looks like RIFF padding
    elif field == "truncated":
        del data[-2:]
    elif field == "alignment":
        struct.pack_into("<H", data, 32, 1)
    elif field == "byte_rate":
        struct.pack_into("<I", data, 28, rate)
    else:
        struct.pack_into("<H", data, 20, 3)
    path.write_bytes(data)
    monkeypatch.setattr(cli, "load_detector", lambda *args: pytest.fail("loaded model for bad header"))
    with pytest.raises(SystemExit) as exc:
        cli.main([str(path), "--input-rate", str(rate)])
    assert exc.value.code == 2
    result = next(score_files(make_detector(), [path], input_rate=rate))
    assert result.status not in ("ok", "too_short") and not result.events and result.samples == 0


def test_extensible_48k_is_explicitly_out_of_scope(tmp_path, make_detector):
    path = write_wav(tmp_path / "extended.wav", np.zeros(23040), 48000)
    data = bytearray(path.read_bytes())
    struct.pack_into("<IH", data, 16, 40, 0xfffe)
    data[36:36] = struct.pack("<HHI", 22, 16, 4) + bytes.fromhex("0100000000001000800000aa00389b71")
    struct.pack_into("<I", data, 4, len(data) - 8)
    path.write_bytes(data)
    assert "classic PCM" in next(score_files(make_detector(), [path], input_rate=48000)).status


@pytest.mark.parametrize("rate", [16000, 48000])
def test_padded_metadata_before_and_after_audio(tmp_path, make_detector, rate):
    pcm = np.arange(23040, dtype="<i2")
    path = write_wav(tmp_path / "metadata.wav", pcm, rate)
    data = bytearray(path.read_bytes())
    data[12:12] = b"JUNK" + struct.pack("<I", 3) + b"xyz\0"
    data.extend(b"LIST" + struct.pack("<I", 4) + b"INFO")
    struct.pack_into("<I", data, 4, len(data) - 8)
    path.write_bytes(data)
    result = next(score_files(make_detector(), [path], input_rate=rate))
    assert result.status == "ok" and result.input_frames == 23040
    if rate == 16000:
        np.testing.assert_array_equal(read_pcm16(path), pcm)
