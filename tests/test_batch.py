import wave

import numpy as np
import pytest

from noisejev.batch import find_wavs, read_pcm16, score_files

HOP, WINDOW = 7680, 38400


def write_wav(path, samples, rate=16000, channels=1):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(np.asarray(samples, "<i2").tobytes())
    return path


def bursty(seed, seconds):
    """Quiet speech-band noise with loud bursts, so the stand-in network opens and closes alerts."""
    rng = np.random.default_rng(seed)
    n = int(seconds * 16000)
    level = np.repeat(rng.choice([300.0, 9000.0], size=n // 16000 + 1, p=[0.6, 0.4]), 16000)[:n]
    return np.clip(rng.standard_normal(n) * level, -32768, 32767).astype(np.int16)


def transitions(events):
    return [(e["kind"], e["label"], e["end_sample"]) for e in events]


def streamed(detector, pcm):
    detector.reset()
    rows = detector.process(pcm)
    detector.reset()
    return rows


@pytest.fixture
def recordings(tmp_path):
    return [write_wav(tmp_path / f"r{k}.wav", bursty(k, s)) for k, s in enumerate((9.3, 1.1, 14.0))]


def test_stacked_frontend_matches_separate_windows_exactly(packaged_frontend):
    rng = np.random.default_rng(1)
    windows = (rng.standard_normal((5, WINDOW)) * 0.1).astype(np.float32)
    windows[2, WINDOW // 3:] = 0  # warm-up style zero padding
    separate = np.concatenate([packaged_frontend(w).numpy() for w in windows])
    assert np.array_equal(packaged_frontend(windows).numpy(), separate)


def test_batch_size_one_reproduces_streaming_exactly(make_detector, recordings):
    detector = make_detector()
    results = list(score_files(detector, recordings, batch_size=1))
    assert sum(len(r.events) for r in results) > 0
    for result, path in zip(results, recordings):
        rows = streamed(detector, read_pcm16(path))
        assert result.status == "ok"
        assert result.end_samples.tolist() == [r["end_sample"] for r in rows]
        assert result.scores.tolist() == [[r["scores"][l] for l in detector.labels] for r in rows]
        assert result.events == [e for r in rows for e in r["events"]]


@pytest.mark.parametrize("batch_size", [7, 64])
def test_larger_batches_cross_files_and_keep_streaming_alerts(make_detector, recordings, batch_size):
    detector = make_detector()
    for result, path in zip(score_files(detector, recordings, batch_size), recordings):
        rows = streamed(detector, read_pcm16(path))
        expected = np.array([[r["scores"][l] for l in detector.labels] for r in rows], np.float32)
        np.testing.assert_allclose(result.scores, expected, rtol=0, atol=1e-6)
        events = [e for r in rows for e in r["events"]]
        assert transitions(result.events) == transitions(events)
        np.testing.assert_allclose([e["score"] for e in result.events], [e["score"] for e in events],
                                   rtol=0, atol=2e-6)


def test_warmup_windows_are_right_padded_like_the_stream(make_detector, tmp_path):
    detector = make_detector()
    path = write_wav(tmp_path / "short.wav", bursty(3, 2 * HOP / 16000 + 0.01))
    result = next(score_files(detector, [path], batch_size=4))
    first = detector.network.calls[0]
    assert result.end_samples.tolist() == [HOP, 2 * HOP] and first.shape[0] == 2
    pcm = read_pcm16(path).astype(np.float32) / 32768
    expected = detector.frontend(np.pad(pcm[:HOP], (0, WINDOW - HOP))).numpy()
    assert np.array_equal(first[:1].numpy(), expected)


def test_short_unreadable_and_wrong_format_files_are_reported_in_order(make_detector, tmp_path, recordings):
    detector = make_detector()
    short = write_wav(tmp_path / "short.wav", np.zeros(HOP - 1))
    stereo = write_wav(tmp_path / "stereo.wav", np.zeros(2 * HOP), channels=2)
    rate = write_wav(tmp_path / "cd.wav", np.zeros(HOP), rate=44100)
    junk = tmp_path / "junk.wav"
    junk.write_bytes(b"not a wav")
    paths = [short, recordings[0], stereo, junk, rate, recordings[2]]
    results = list(score_files(detector, paths, batch_size=5))
    assert [r.path for r in results] == paths
    assert [r.status for r in results][:2] == ["too_short", "ok"] and results[5].status == "ok"
    assert "16 kHz mono" in results[2].status and "2 ch" in results[2].status
    assert results[3].status.startswith("unreadable WAV")
    assert "44100 Hz" in results[4].status
    assert results[0].samples == HOP - 1 and len(results[0].end_samples) == 0 and results[0].events == []


def test_streaming_state_is_untouched(make_detector, recordings):
    detector = make_detector()
    detector.process(bursty(9, 1.0))
    state = (detector._end, detector._tail.copy(), detector._history.copy(), dict(detector.policy.active))
    list(score_files(detector, recordings, batch_size=8))
    assert detector._end == state[0] and np.array_equal(detector._tail, state[1])
    assert np.array_equal(detector._history, state[2]) and detector.policy.active == state[3]


def test_find_wavs_recurses_sorts_and_deduplicates(tmp_path):
    (tmp_path / "b").mkdir()
    (tmp_path / "a.WAV").write_bytes(b"")
    (tmp_path / "b" / "c.wav").write_bytes(b"")
    (tmp_path / "b" / "notes.txt").write_bytes(b"")
    found = find_wavs([tmp_path, tmp_path / "a.WAV"])
    assert found == [tmp_path / "a.WAV", tmp_path / "b" / "c.wav"]


def test_batch_size_must_be_positive(make_detector, recordings):
    with pytest.raises(ValueError):
        next(score_files(make_detector(), recordings, batch_size=0))
