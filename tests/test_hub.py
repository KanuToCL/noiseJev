import hashlib
import json
from pathlib import Path

import pytest

from noisejev import hub

MANIFEST = Path(__file__).resolve().parents[1] / "export_manifest.json"


def _pin(monkeypatch, files):
    """Pin small temp payloads in place of the real 699 MB release files."""
    monkeypatch.setattr(hub, "PINNED_FILES", {
        name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in files.items()})


@pytest.fixture
def payloads():
    return {"config.json": b'{"schema": "noisejev.rc1.v1"}', "model.safetensors": b"\x00" * 64}


def test_pins_match_export_manifest():
    if not MANIFEST.is_file():
        pytest.skip("export_manifest.json is only in the source checkout")
    files = json.loads(MANIFEST.read_text(encoding="utf-8"))["export_files"]
    # The Hub's config.json is a byte alias of the manifest's noisejev_config.json.
    expected = {"config.json": files["noisejev_config.json"], "model.safetensors": files["model.safetensors"]}
    assert {k: (v["bytes"], v["sha256"]) for k, v in expected.items()} == hub.PINNED_FILES


def test_revision_is_a_full_commit_sha():
    assert len(hub.REVISION) == 40 and int(hub.REVISION, 16) >= 0


def test_verify_file_accepts_pinned_bytes(tmp_path, monkeypatch, payloads):
    _pin(monkeypatch, payloads)
    path = tmp_path / "model.safetensors"
    path.write_bytes(payloads["model.safetensors"])
    hub.verify_file(path, "model.safetensors")


def test_verify_file_rejects_wrong_size(tmp_path, monkeypatch, payloads):
    _pin(monkeypatch, payloads)
    path = tmp_path / "model.safetensors"
    path.write_bytes(payloads["model.safetensors"] + b"\x00")
    with pytest.raises(hub.IntegrityError, match="bytes"):
        hub.verify_file(path, "model.safetensors")


def test_verify_file_rejects_wrong_hash_of_same_size(tmp_path, monkeypatch, payloads):
    _pin(monkeypatch, payloads)
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"\x01" * len(payloads["model.safetensors"]))
    with pytest.raises(hub.IntegrityError, match="SHA-256"):
        hub.verify_file(path, "model.safetensors")


def test_verify_snapshot_checks_both_config_names(tmp_path, monkeypatch, payloads):
    _pin(monkeypatch, payloads)
    for name, data in payloads.items():
        (tmp_path / name).write_bytes(data)
    (tmp_path / "noisejev_config.json").write_bytes(payloads["config.json"])
    hub.verify_snapshot(tmp_path)
    (tmp_path / "noisejev_config.json").write_bytes(b"{}")
    with pytest.raises(hub.IntegrityError):
        hub.verify_snapshot(tmp_path)


def test_verify_snapshot_requires_a_config(tmp_path, monkeypatch, payloads):
    _pin(monkeypatch, payloads)
    (tmp_path / "model.safetensors").write_bytes(payloads["model.safetensors"])
    with pytest.raises(FileNotFoundError):
        hub.verify_snapshot(tmp_path)


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """Replace hf_hub_download with a recorder that serves files from a fake snapshot."""
    import huggingface_hub

    snapshot = tmp_path / "snapshots" / hub.REVISION
    snapshot.mkdir(parents=True)
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        return str(snapshot / kwargs["filename"])

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    return snapshot, calls


def test_download_fetches_only_pinned_data_files(fake_hub, monkeypatch, payloads):
    snapshot, calls = fake_hub
    _pin(monkeypatch, payloads)
    for name, data in payloads.items():
        (snapshot / name).write_bytes(data)
    assert hub.download(cache_dir="cache", local_files_only=True) == snapshot
    assert calls == [{"repo_id": hub.REPO_ID, "filename": name, "revision": hub.REVISION,
                      "cache_dir": "cache", "local_files_only": True} for name in payloads]


def test_download_rejects_tampered_weights(fake_hub, monkeypatch, payloads):
    snapshot, _ = fake_hub
    _pin(monkeypatch, payloads)
    (snapshot / "config.json").write_bytes(payloads["config.json"])
    (snapshot / "model.safetensors").write_bytes(b"\xff" * len(payloads["model.safetensors"]))
    with pytest.raises(hub.IntegrityError, match="model.safetensors"):
        hub.download()


def test_download_rejects_tampered_config_before_fetching_weights(fake_hub, monkeypatch, payloads):
    snapshot, calls = fake_hub
    _pin(monkeypatch, payloads)
    (snapshot / "config.json").write_bytes(b'{"schema": "tampered"}')
    with pytest.raises(hub.IntegrityError, match="config.json"):
        hub.download()
    assert [c["filename"] for c in calls] == ["config.json"]


def test_download_cli_prints_directory(fake_hub, monkeypatch, payloads, capsys):
    snapshot, calls = fake_hub
    _pin(monkeypatch, payloads)
    for name, data in payloads.items():
        (snapshot / name).write_bytes(data)
    hub.main(["--offline"])
    assert capsys.readouterr().out.strip() == str(snapshot)
    assert all(c["local_files_only"] for c in calls)
