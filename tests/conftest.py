from importlib import resources

import pytest
import torch

from noisejev import Detector
from noisejev.frontend import Frontend

LABELS = ("noise", "music", "reverb", "clipping", "lowpass", "highpass", "codec",
          "packet_loss", "hum", "clicks", "pitch_shift", "time_stretch")


@pytest.fixture
def rc1_config():
    """Fields the streaming Detector reads, with the RC1 window, hop and policy shape."""
    return {"labels": list(LABELS), "sample_rate": 16000, "window_s": 2.4, "hop_s": 0.48,
            "policy": {"thresholds": dict.fromkeys(LABELS, 0.6), "off_ratio": 0.8, "hold_s": 1.0}}


class MelProbe:
    """Stand-in network: deterministic logits from the mel input, so scores track the audio."""
    def __init__(self, n_labels=len(LABELS)):
        generator = torch.Generator().manual_seed(0)
        self.weight = torch.randn(128, n_labels, generator=generator)
        self.calls = []

    def __call__(self, mel):
        self.calls.append(mel.clone())
        return mel.mean(1) @ self.weight


@pytest.fixture
def packaged_frontend():
    with resources.as_file(resources.files("noisejev._upstream") / "mel_filters.npz") as path:
        return Frontend(path)


@pytest.fixture
def make_detector(rc1_config, packaged_frontend):
    def make(config=None):
        return Detector(config or rc1_config, MelProbe(), packaged_frontend, torch.device("cpu"))
    return make
