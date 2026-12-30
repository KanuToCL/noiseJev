import json
import wave

import numpy as np
import pytest

from noisejev import __main__ as cli
from noisejev import hub


def _write_wav(path, samples, rate=16000, channels=1):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(np.asarray(samples, "<i2").tobytes())
    return path


@pytest.fixture
def no_model(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("model source touched")
    monkeypatch.setattr(cli.Detector, "from_pretrained", fail)
    monkeypatch.setattr(hub, "download", fail)
    monkeypatch.setattr(hub, "verify_snapshot", fail)


@pytest.mark.parametrize("rate, channels", [(44100, 1), (16000, 2)])
def test_unsupported_wav_is_rejected_before_any_download(tmp_path, no_model, rate, channels):
    wav = _write_wav(tmp_path / "in.wav", np.zeros(1600 * channels), rate, channels)
    with pytest.raises(SystemExit):
        cli.main([str(wav), "--from-hub"])


def test_offline_requires_from_hub(tmp_path, no_model):
    wav = _write_wav(tmp_path / "in.wav", np.zeros(1600))
    with pytest.raises(SystemExit):
        cli.main([str(wav), "--offline"])


def test_model_and_from_hub_are_exclusive(tmp_path, no_model):
    wav = _write_wav(tmp_path / "in.wav", np.zeros(1600))
    with pytest.raises(SystemExit):
        cli.main([str(wav), "--model", str(tmp_path), "--from-hub"])


def test_from_hub_loads_verified_snapshot_and_prints_json(tmp_path, monkeypatch, make_detector, capsys):
    seen = {}
    monkeypatch.setattr(hub, "download", lambda cache_dir, offline: seen.update(
        download=(cache_dir, offline)) or tmp_path)
    monkeypatch.setattr(cli.Detector, "from_pretrained",
                        lambda directory, device: seen.update(load=(directory, device)) or make_detector())
    wav = _write_wav(tmp_path / "in.wav", np.zeros(7680 * 2 + 5))
    cli.main([str(wav), "--from-hub", "--cache-dir", "c", "--offline", "--scores"])
    assert seen == {"download": ("c", True), "load": (tmp_path, "cpu")}
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    steps = [r for r in rows if r.get("type") == "step"]
    assert [s["end_sample"] for s in steps] == [7680, 15360]
    assert all(s["warmup"] and len(s["scores"]) == 12 for s in steps)


def test_verify_rejects_tampered_local_model_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.Detector, "from_pretrained", lambda *a: pytest.fail("loaded unverified model"))
    (tmp_path / "config.json").write_bytes(b"{}")
    (tmp_path / "model.safetensors").write_bytes(b"not the RC1 weights")
    wav = _write_wav(tmp_path / "in.wav", np.zeros(1600))
    with pytest.raises(hub.IntegrityError):
        cli.main([str(wav), "--model", str(tmp_path), "--verify"])


@pytest.mark.parametrize("rate, channels, options", [
    (48000, 1, []), (16000, 1, ["--input-rate", "48000"]),
    (48000, 2, ["--input-rate", "48000"]), (44100, 1, ["--input-rate", "44100"]),
])
def test_rate_requires_matching_mono_wav(tmp_path, no_model, rate, channels, options):
    wav = _write_wav(tmp_path / "in.wav", np.zeros(48 * channels), rate, channels)
    with pytest.raises(SystemExit) as exc:
        cli.main([str(wav), "--from-hub", *options])
    assert exc.value.code == 2


@pytest.mark.parametrize("width", [1, 3, 4])
def test_48k_requires_pcm16(tmp_path, no_model, width):
    wav = tmp_path / "in.wav"
    with wave.open(str(wav), "wb") as out:
        out.setparams((1, width, 48000, 0, "NONE", "not compressed"))
        out.writeframes(bytes(48 * width))
    with pytest.raises(SystemExit):
        cli.main([str(wav), "--from-hub", "--input-rate", "48000"])


@pytest.mark.parametrize("removed", [1, 2])
def test_truncated_48k_wav_fails(tmp_path, monkeypatch, make_detector, capsys, removed):
    wav = _write_wav(tmp_path / "short.wav", np.zeros(960), 48000)
    wav.write_bytes(wav.read_bytes()[:-removed])
    monkeypatch.setattr(cli, "load_detector", lambda *args: make_detector())
    with pytest.raises(SystemExit) as exc:
        cli.main([str(wav), "--input-rate", "48000"])
    assert exc.value.code == 2
    assert "Truncated" in capsys.readouterr().err


def test_48k_clock_warmup_and_no_synthetic_close(tmp_path, monkeypatch, make_detector, rc1_config, capsys):
    rc1_config["policy"]["thresholds"] = dict.fromkeys(rc1_config["labels"], 0.0)
    monkeypatch.setattr(cli, "load_detector", lambda *args: make_detector(rc1_config))
    wav = _write_wav(tmp_path / "in.wav", np.zeros(6 * 23040 - 3), 48000)
    cli.main([str(wav), "--input-rate", "48000", "--scores"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    steps = [r for r in rows if r["type"] == "step"]
    alerts = [r for r in rows if r["type"] == "alert"]
    assert [r["end_sample"] for r in steps] == [7680, 15360, 23040, 30720, 38400]
    assert [r["time_s"] for r in steps] == [0.48, 0.96, 1.44, 1.92, 2.4]
    assert [r["warmup"] for r in steps] == [True] * 4 + [False]
    assert len(alerts) == 12
    assert all(r["kind"] == "on" and r["time_s"] == 0.48 and r["warmup"] for r in alerts)
