"""Causal filter, rate, input contract and independent detector state."""
import numpy as np
import pytest

from noisejev import Stream48k
from noisejev.adapter import Decimator48


def test_arbitrary_partitions_preserve_phase_and_pcm():
    x = np.random.default_rng(48016).integers(-32768, 32768, 48001, dtype=np.int16).astype("<i2")
    decimator = Decimator48()
    pieces, total = [], 0
    for part in np.split(x, [0, 1, 2, 4, 17, 319, 320, 320, 481, 4097, 47122]):
        pieces.append(decimator.process(part))
        total += len(part)
        assert sum(map(len, pieces)) == (total + 2) // 3
    result = np.concatenate(pieces)
    assert result.dtype == np.dtype("<i2")
    np.testing.assert_array_equal(result, Decimator48().process(x))


def test_impulse_timing_and_reset():
    x = np.zeros(960, dtype="<i2")
    x[0] = 30000
    decimator = Decimator48()
    y = decimator.process(x)
    assert np.argmax(np.abs(y)) == 50
    assert Stream48k.delay_s == 50 / 16000 == 150 / 48000
    assert not y[101:].any()  # a causal 301-tap filter, sampled every third input
    decimator.process(np.full(311, 1000, dtype="<i2"))
    decimator.reset()
    np.testing.assert_array_equal(y, decimator.process(x))


@pytest.mark.parametrize("value", [-32768, 32767])
def test_dc_and_saturation_do_not_wrap(value):
    y = Decimator48().process(np.full(960, value, dtype="<i2"))
    np.testing.assert_array_equal(y[110:], value)
    assert np.all(np.sign(y[50:]) == np.sign(value))


@pytest.mark.parametrize("hz", [100, 1000, 6750, 7000, 8000, 8300, 12000, 17500, 23000])
def test_steady_state_gain_and_alias_rejection(hz):
    t = np.arange(9600) / 48000
    x = np.rint(24000 * np.cos(2 * np.pi * hz * t)).astype("<i2")
    y = Decimator48().process(x)[-1600:].astype(float)
    rms = np.sqrt(np.mean(y ** 2))
    if hz <= 7000:
        # Last 0.1 s contains integer cycles; allow 0.01 dB for PCM rounding.
        assert abs(20 * np.log10(rms / (24000 / np.sqrt(2)))) < 0.01
    else:
        assert rms < 1.7  # about 80 dB below input RMS, including PCM quantization


@pytest.mark.parametrize("bad", [
    [], b"\0\0", np.zeros((3, 2), "<i2"), np.zeros(2, np.float32), np.zeros(2, ">i2"),
    np.zeros(2, "<u2"), np.zeros(2, "<i4"), np.zeros(0, np.float64),
])
def test_invalid_input_does_not_consume_samples(make_detector, bad):
    stream = Stream48k(make_detector())
    x = np.ones(23038, dtype="<i2")
    assert stream.process(x[:1]) == []
    with pytest.raises(ValueError, match="little-endian int16"):
        stream.process(bad)
    assert stream.process(x[1:]) == Stream48k(make_detector()).process(x)


def test_wrong_detector_rate(make_detector):
    detector = make_detector()
    detector.sample_rate = 44100
    with pytest.raises(ValueError, match="16 kHz"):
        Stream48k(detector)


def test_first_hop_boundary_no_eof_padding(make_detector):
    stream = Stream48k(make_detector())
    assert stream.input_rate == 48000 and stream.input_hop == 23040
    # Output 7679 uses input 23037 (zero-based). The next two inputs emit nothing.
    x = np.zeros(stream.input_hop, dtype="<i2")
    assert stream.process(x[:23037]) == []
    assert stream.process(x[:0]) == []
    assert stream.process(x[23037:23038])[0]["end_sample"] == 7680
    assert stream.process(x[23038:]) == []


def test_reset_isolation_and_decision_parity(make_detector, rc1_config):
    rc1_config["policy"]["thresholds"] = dict.fromkeys(rc1_config["labels"], 0.0)
    detector = make_detector(rc1_config)
    x = np.random.default_rng(48).integers(-8000, 8000, 115201, dtype=np.int16).astype("<i2")
    expected = detector.process(Decimator48().process(x))
    a, b = Stream48k(detector), Stream48k(detector)
    first = a.process(x[:23041])
    assert len(first[0]["events"]) == 12
    assert b.process(x) == expected
    assert first + a.process(x[23041:]) == expected
    a.reset()
    assert a.process(x) == expected
    assert detector.process(np.zeros(detector.hop, np.int16))[0]["end_sample"] == 6 * detector.hop
