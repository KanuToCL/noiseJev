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
