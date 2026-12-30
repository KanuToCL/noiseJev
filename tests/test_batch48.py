"""Opt-in file conversion, windows and batch report semantics."""
import csv
import json

import numpy as np
import pytest

from noisejev import Stream48k, batch_cli
from noisejev._wav import PcmReader, WavError
from noisejev.adapter import Decimator48
from noisejev.batch import score_files
from test_batch import transitions, write_wav


def recording(path, frames, seed=48):
    pcm = np.random.default_rng(seed).integers(-8000, 8000, frames, dtype=np.int16).astype("<i2")
    return write_wav(path, pcm, rate=48000), pcm


@pytest.mark.parametrize("size", [1, 4, 64])
def test_files_match_converted_controls_and_reset_independently(tmp_path, make_detector, size):
    detector = make_detector()
    detector.process(np.zeros(detector.hop, dtype="<i2"))
    a, x = recording(tmp_path / "a.wav", 155657)
    b, y = recording(tmp_path / "b.wav", 78323, 81)
    controls = [write_wav(tmp_path / f"converted{i}.wav", Decimator48().process(pcm))
                for i, pcm in enumerate((x, y, x))]
    actual = list(score_files(detector, [a, b, a], size, input_rate=48000))
    expected = list(score_files(detector, controls, size))
    assert [r.path for r in actual] == [a, b, a]
    for got, ref, pcm in zip(actual, expected, (x, y, x)):
        assert got.input_frames == len(pcm) and got.input_rate == 48000
        assert got.duration_s == len(pcm) / 48000
        assert got.status == ref.status == "ok" and got.samples == ref.samples
        np.testing.assert_array_equal(got.end_samples, ref.end_samples)
        np.testing.assert_array_equal(got.scores, ref.scores)
        assert got.events == ref.events
        if size == 1:
            rows = Stream48k(detector).process(pcm)
            assert got.scores.tolist() == [[row["scores"][k] for k in detector.labels] for row in rows]
            assert got.events == [event for row in rows for event in row["events"]]
    assert detector.process(np.zeros(detector.hop, dtype="<i2"))[0]["end_sample"] == 2 * detector.hop


def test_conversion_has_bounded_input_blocks(monkeypatch, tmp_path, make_detector):
    sizes = []
    original = Decimator48.process

    def track(self, block):
        sizes.append(len(block))
        return original(self, block)

    monkeypatch.setattr(Decimator48, "process", track)
    path, _ = recording(tmp_path / "long.wav", 196609)
    item = next(score_files(make_detector(), [path], input_rate=48000))
    assert item.status == "ok" and sum(sizes) == 196609
    assert len(sizes) >= 4 and max(sizes) <= 65536


@pytest.mark.parametrize("frames, hops", [(0, 0), (23037, 0), (23038, 1), (23040, 1), (46077, 1), (46078, 2)])
def test_hops_follow_stream_phase_and_eof(tmp_path, make_detector, frames, hops):
    path, _ = recording(tmp_path / "edge.wav", frames)
    item = next(score_files(make_detector(), [path], input_rate=48000))
    assert item.status == ("ok" if hops else "too_short")
    assert item.samples == (frames + 2) // 3
    assert item.end_samples.tolist() == [7680 * (i + 1) for i in range(hops)]
    assert item.duration_s == frames / 48000


def test_mid_file_failure_discards_only_its_own_windows(monkeypatch, tmp_path, make_detector):
    a, _ = recording(tmp_path / "a.wav", 23040)
    bad, _ = recording(tmp_path / "bad.wav", 170002)
    original = PcmReader.blocks

    def failing(self, size):
        for index, chunk in enumerate(original(self, size)):
            if self.frames == 170002 and index == 2:
                raise WavError("simulated media error")
            yield chunk

    monkeypatch.setattr(PcmReader, "blocks", failing)
    first, failed, last = score_files(make_detector(), [a, bad, a], 4, input_rate=48000)
    assert first.status == last.status == "ok"
    assert failed.status == "simulated media error" and not failed.events and not failed.scores.size
    np.testing.assert_allclose(first.scores, last.scores, rtol=0, atol=1e-6)
    assert transitions(first.events) == transitions(last.events)


def test_no_implicit_conversion_or_other_input_rate(tmp_path, make_detector):
    path, _ = recording(tmp_path / "a.wav", 23040)
    assert "not 16 kHz" in next(score_files(make_detector(), [path])).status
    with pytest.raises(ValueError, match="input_rate"):
        next(score_files(make_detector(), [path], input_rate=44100))


@pytest.mark.parametrize("rate", [16000, 48000])
def test_short_files_behind_partial_batch_need_no_stream_or_fir(tmp_path, make_detector, monkeypatch, rate):
    detector = make_detector()
    stream_factory = detector.new_stream
    process = Decimator48.process
    calls = []

    def new_stream():
        calls.append("stream")
        return stream_factory()

    def convert(self, block):
        calls.append("fir")
        return process(self, block)

    monkeypatch.setattr(detector, "new_stream", new_stream)
    monkeypatch.setattr(Decimator48, "process", convert)
    hop = 7680 * (rate // 16000)
    valid = write_wav(tmp_path / "ok.wav", np.ones(hop), rate)
    short = write_wav(tmp_path / "short.wav", np.ones(hop - 3), rate)
    paths = [valid] + [short] * 100 + [valid]
    results = list(score_files(detector, paths, batch_size=2, input_rate=rate))
    assert calls.count("stream") == 2 and calls.count("fir") == (2 if rate == 48000 else 0)
    assert [r.path for r in results] == paths
    assert [r.status for r in results] == ["ok"] + ["too_short"] * 100 + ["ok"]
    assert all(r.scores.shape == (0, 12) and r.input_frames == hop - 3 for r in results[1:-1])
    assert len(detector.network.calls) == 1


def test_partial_report_durations_and_counts(tmp_path, monkeypatch, make_detector, capsys):
    data = tmp_path / "data"
    data.mkdir()
    recording(data / "a.wav", 48000)
    recording(data / "b.wav", 239)  # 4.979 ms: rounding ceil(N/3)/16000 instead would give 0.01 s
    write_wav(data / "c.wav", np.zeros(48000))
    (data / "bad.wav").write_bytes(b"bad")
    out = tmp_path / "report"
    monkeypatch.setattr(batch_cli, "load_detector", lambda *args: make_detector())
    batch_cli.main([str(data), "--input-rate", "48000", "--out", str(out)])
    assert "2 skipped, 1 too short" in capsys.readouterr().err
    summary = json.loads((out / "summary.json").read_bytes())
    assert summary["status"] == "partial" and summary["scored_files"] == 1
    assert summary["files"] == 4 and summary["audio_s"] == 1.0
    assert summary["files_with_alerts"] + summary["files_without_alerts"] == 1
    assert summary["settings"]["input_rate"] == 48000 and summary["settings"]["detector_rate"] == 16000
    with (out / "files.csv").open(encoding="utf-8") as file:
        by_name = {r["file"]: r for r in csv.DictReader(file)}
    assert by_name["a.wav"]["duration_s"] == "1.00" and by_name["a.wav"]["decisions"] == "2"
    assert by_name["b.wav"]["duration_s"] == "0.00"
    assert "Partial result" in (out / "summary.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("frames, rate", [(1000, 48000), (48000, 16000)])
def test_zero_scored_is_not_a_clean_result(tmp_path, monkeypatch, make_detector, capsys, frames, rate):
    path = write_wav(tmp_path / "a.wav", np.zeros(frames), rate)
    monkeypatch.setattr(batch_cli, "load_detector", lambda *args: make_detector())
    with pytest.raises(SystemExit) as exc:
        batch_cli.main([str(path), "--input-rate", "48000", "--out", str(tmp_path)])
    assert exc.value.code == 1
    output = capsys.readouterr()
    assert "No files scored" in output.err and not output.out
    summary = json.loads((tmp_path / "summary.json").read_bytes())
    assert summary["status"] == "no_scored_files" and summary["files_without_alerts"] == 0
    assert summary["x_real_time"] is None and summary["per_label"]["noise"]["alerts_per_hour"] is None
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "No files scored" in md and "None%" not in md and "had none" not in md
