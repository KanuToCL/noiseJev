"""Per-window specialization of the pinned SDK FunASR/Whisper frontend.

The reference runs this transform on CPU before copying mel frames to the model. It takes one
window (samples,) or a stack of windows (batch, samples); each window keeps its own 80 dB floor,
so a stacked call returns exactly the frames of separate calls.
Adapted for noiseJev from Qwen-Audio-Jev's WhisperFrontend; see notices/jev-runtime.
"""
import numpy as np
import torch


class Frontend:
    def __init__(self, filters_path):
        with np.load(filters_path, allow_pickle=False) as data:
            self.filters = torch.from_numpy(data["mel_128"])
        if self.filters.dtype != torch.float32 or self.filters.shape != (128, 201):
            raise ValueError("Invalid Jev 128-bin mel filter bank")
        self.window = torch.hann_window(400, dtype=torch.float32, device="cpu")

    def __call__(self, pcm):
        wave = torch.from_numpy(np.ascontiguousarray(pcm))
        if wave.ndim == 1:
            wave = wave[None, :]
        fft = torch.stft(wave, 400, 160, window=self.window, return_complex=True)
        mel = self.filters @ (fft[..., :-1].abs() ** 2)
        logs = mel.clamp(min=1e-10).log10()
        logs = torch.maximum(logs, logs.reshape(len(wave), -1).max(dim=-1)[0][:, None, None] - 8.0)
        return ((logs + 4.0) / 4.0).transpose(1, 2).contiguous()
