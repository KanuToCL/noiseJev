"""Local-only RC1 loader and streaming interface; no remote code or model downloads."""
import copy
from importlib import resources
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .alerts import AlertState
from .frontend import Frontend
from .network import Network


def _waveform(values):
    samples = np.asarray(values)
    if samples.ndim != 1:
        raise ValueError("Expected mono samples as a one-dimensional array")
    if samples.dtype.kind == "i" and samples.dtype.itemsize == 2:
        return samples.astype(np.float32) / 32768.0
    if samples.dtype.kind != "f":
        raise TypeError("Pass normalized floating-point samples or signed PCM16")
    samples = samples.astype(np.float32, copy=False)
    if not np.isfinite(samples).all() or np.any(np.abs(samples) > 1):
        raise ValueError("Floating-point samples must be finite and normalized to [-1, 1]")
    return samples


def _read_config(root):
    """config.json is a byte-identical alias of noisejev_config.json on the Hub."""
    texts = [p.read_bytes() for p in (root / "noisejev_config.json", root / "config.json") if p.is_file()]
    if not texts:
        raise FileNotFoundError(f"No noisejev_config.json or config.json in {root}")
    if len(set(texts)) != 1:
        raise ValueError("noisejev_config.json and config.json differ; use one RC1 snapshot")
    return json.loads(texts[0].decode("utf-8"))


class Detector:
    """One model and one stream. Call reset() between files or microphone sessions."""
    @classmethod
    def from_pretrained(cls, directory, device="cpu"):
        """Read a local RC1 snapshot containing weights and the locked policy config."""
        root = Path(directory)
        config = _read_config(root)
        if (config["sample_rate"], config["window_s"], config["hop_s"]) != (16000, 2.4, 0.48):
            raise ValueError("This runner expects the noiseJev-16k RC1 window and hop")
        if config["model_options"] != {"label_pooling": {"spans": [3, 15]}}:
            raise ValueError("This runner supports only the RC1 label-pooling architecture")
        if torch.get_default_dtype() != torch.float32:
            raise RuntimeError("RC1 requires the default torch.float32 dtype")
        if torch.device(device).type not in ("cpu", "cuda"):
            raise ValueError("Use 'cpu' or a CUDA device")
        # Process-wide CUDA precision settings used by the calibration reference.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        net = Network(config)
        weights = load_file(str(root / "model.safetensors"), device="cpu")
        if any(t.dtype != torch.float32 for t in weights.values()):
            raise ValueError("RC1 expects original float32 tensors")
        net.load_state_dict(weights, strict=True, assign=True)
        with resources.as_file(resources.files("noisejev._upstream") / "mel_filters.npz") as filters:
            frontend = Frontend(filters)
        return cls(config, net.to(device).eval(), frontend, torch.device(device))

    def __init__(self, config, network, frontend, device):
        self.labels = tuple(config["labels"])
        self.sample_rate = config["sample_rate"]
        self.window = round(self.sample_rate * config["window_s"])
        self.hop = round(self.sample_rate * config["hop_s"])
        self.network, self.frontend, self.device = network, frontend, device
        policy = config["policy"]
        self.policy = AlertState(self.labels, policy["thresholds"], policy["off_ratio"],
                                 policy["hold_s"], self.sample_rate)
        self.reset()

    def new_stream(self):
        """Another stream on the same loaded model, with its own audio history and alert state."""
        other = copy.copy(self)
        other.policy = copy.copy(self.policy)
        other.reset()
        return other

    def reset(self):
        """Clear audio history, fractional hop, sample clock and active alerts."""
        self.policy.reset()
        self._end = 0
        self._tail = np.empty(0, np.float32)
        self._history = np.empty(0, np.float32)

    @torch.inference_mode()
    def score_window(self, pcm):
        """Score one full 38,400-sample window; does not change stream state."""
        wave = _waveform(pcm)
        if len(wave) != self.window:
            raise ValueError(f"Expected {self.window} samples, got {len(wave)}")
        with torch.autocast(device_type="cpu", enabled=False), torch.autocast(
                device_type=self.device.type, enabled=False):
            mel = self.frontend(wave).to(self.device)
            scores = torch.sigmoid(self.network(mel))[0].cpu().tolist()
        return dict(zip(self.labels, scores, strict=True))

    @torch.inference_mode()
    def score_windows(self, windows):
        """Score full windows, shape (n, 38,400), in one network call; does not change stream state.

        Returns an (n, labels) float32 array. With one window the scores equal score_window's; larger
        stacks use other matrix kernels and can differ in the last digits.
        """
        stack = np.stack(windows)
        if stack.ndim != 2 or stack.shape[1] != self.window:
            raise ValueError(f"Expected windows of {self.window} samples")
        stack = _waveform(stack.reshape(-1)).reshape(stack.shape)
        with torch.autocast(device_type="cpu", enabled=False), torch.autocast(
                device_type=self.device.type, enabled=False):
            mel = self.frontend(stack).to(self.device)
            return torch.sigmoid(self.network(mel)).cpu().numpy()

    def _advance(self, pcm):
        """Consume samples; yield (end_sample, window) for each completed hop, keeping a partial hop."""
        data = np.concatenate((self._tail, _waveform(pcm)))
        full = len(data) // self.hop * self.hop
        self._tail = data[full:].copy()
        for start in range(0, full, self.hop):
            self._history = np.concatenate((self._history, data[start:start + self.hop]))[-self.window:]
            # During start-up, place real samples FIRST and fill the rest with zeros.
            self._end += self.hop
            yield self._end, np.pad(self._history, (0, self.window - len(self._history)))

    def process(self, pcm):
        """Return one decision per elapsed full hop; keep a partial hop for the next call."""
        rows = []
        for end, window in self._advance(pcm):
            scores = self.score_window(window)
            rows.append({"end_sample": end, "scores": scores, "events": self.policy.update(scores, end)})
        return rows
