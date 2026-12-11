import numpy as np
import pytest

HOP, WINDOW = 7680, 38400  # 0.48 s and 2.4 s at 16 kHz


@pytest.fixture
def signal():
    rng = np.random.default_rng(1)
    return (rng.standard_normal(HOP * 7 + 1234) * 3000).clip(-32768, 32767).astype(np.int16)


def _replay(detector, signal, sizes):
    rows, start = [], 0
    for size in sizes:
        rows += detector.process(signal[start:start + size])
        start += size
    rows += detector.process(signal[start:])
    return rows


def test_chunk_boundaries_do_not_change_decisions(make_detector, signal):
    whole = make_detector().process(signal)
    irregular = _replay(make_detector(), signal, [1, 999, HOP, 3 * HOP - 1, 2])
    assert [r["end_sample"] for r in whole] == [HOP * k for k in range(1, 8)]
    assert irregular == whole


def test_partial_hop_is_kept_until_complete(make_detector, signal):
    detector = make_detector()
    assert detector.process(signal[:HOP - 1]) == []
    assert [r["end_sample"] for r in detector.process(signal[HOP - 1:HOP])] == [HOP]


def test_warmup_right_pads_real_samples_with_zeros(make_detector, signal):
    detector = make_detector()
    first = detector.process(signal[:HOP])[0]["scores"]
    padded = np.pad(signal[:HOP], (0, WINDOW - HOP))
    assert first == detector.score_window(padded)


def test_full_window_uses_newest_samples(make_detector, signal):
    detector = make_detector()
    rows = detector.process(signal[:HOP * 6])
    assert rows[-1]["scores"] == detector.score_window(signal[HOP:HOP * 6])


def test_reset_restarts_clock_and_history(make_detector, signal):
    detector = make_detector()
    first = detector.process(signal[:HOP * 2])
    detector.reset()
    assert detector.process(signal[:HOP * 2]) == first


def test_pcm16_and_normalized_float_inputs_agree(make_detector, signal):
    as_float = signal[:HOP].astype(np.float32) / 32768.0
    assert make_detector().process(signal[:HOP]) == make_detector().process(as_float)


@pytest.mark.parametrize("bad, error", [
    (np.zeros((HOP, 2), np.int16), ValueError),
    (np.zeros(HOP, np.int32), TypeError),
    (np.full(HOP, 1.5, np.float32), ValueError),
    (np.full(HOP, np.nan, np.float32), ValueError),
])
def test_invalid_samples_are_rejected(make_detector, bad, error):
    with pytest.raises(error):
        make_detector().process(bad)


def test_score_window_requires_exact_window(make_detector):
    with pytest.raises(ValueError, match="38400"):
        make_detector().score_window(np.zeros(WINDOW - 1, np.int16))
