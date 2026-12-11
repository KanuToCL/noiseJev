import hashlib
from importlib import resources
import json

import pytest

from noisejev.detector import _read_config

# Recorded in notices/jev-runtime/README.md for the unmodified Jev-Tiny asset.
MEL_FILTERS_SHA256 = "7450ae70723a5ef9d341e3cee628c7cb0177f36ce42c44b7ed2bf3325f0f6d4c"


def test_packaged_mel_filters_are_the_pinned_asset():
    data = (resources.files("noisejev._upstream") / "mel_filters.npz").read_bytes()
    assert hashlib.sha256(data).hexdigest() == MEL_FILTERS_SHA256


def test_packaged_frontend_maps_one_window_to_240_mel_frames(packaged_frontend):
    import numpy as np

    # 38,400 samples / 160 hop = 240 frames after dropping the final STFT frame; 128 bins.
    mel = packaged_frontend(np.zeros(38400, np.float32))
    assert tuple(mel.shape) == (1, 240, 128)


def test_config_json_alone_is_accepted(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"release": "RC1"}), encoding="utf-8")
    assert _read_config(tmp_path) == {"release": "RC1"}


def test_identical_config_aliases_are_accepted(tmp_path):
    text = json.dumps({"release": "RC1"})
    for name in ("config.json", "noisejev_config.json"):
        (tmp_path / name).write_text(text, encoding="utf-8")
    assert _read_config(tmp_path) == {"release": "RC1"}


def test_differing_config_aliases_are_rejected(tmp_path):
    (tmp_path / "config.json").write_text('{"release": "RC1"}', encoding="utf-8")
    (tmp_path / "noisejev_config.json").write_text('{"release": "RC2"}', encoding="utf-8")
    with pytest.raises(ValueError, match="differ"):
        _read_config(tmp_path)


def test_missing_config_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        _read_config(tmp_path)
