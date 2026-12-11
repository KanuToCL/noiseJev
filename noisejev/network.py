"""Inference network for the label-pooling RC1 (no text model)."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from ._upstream.audio_jev import JevAudioAdaptor, JevTinyAudioEncoder


class LabelPooling(nn.Module):
    def __init__(self, width, n_labels, spans):
        super().__init__()
        self.spans = tuple(spans)
        self.score = nn.Linear(width, n_labels)
        self.weight = nn.Parameter(torch.zeros(n_labels, 2 * len(self.spans)))
        self.bias = nn.Parameter(torch.zeros(n_labels))

    def forward(self, inputs):
        scores = self.score(inputs)
        flat = scores.transpose(1, 2)
        n = torch.arange(1, scores.shape[1] + 1, dtype=scores.dtype, device=scores.device)
        features = []
        for span in self.spans:
            counts = n.clamp(max=span)[None, :, None]
            values = F.pad(flat, (span - 1, 0)).unfold(-1, span, 1)
            logs = F.pad(flat, (span - 1, 0), value=-math.inf).unfold(-1, span, 1)
            features.extend((values.sum(-1).transpose(1, 2) / counts,
                             torch.logsumexp(logs, -1).transpose(1, 2) - counts.log()))
        return (torch.stack(features, -1) * self.weight).sum(-1) + self.bias


class Readout(nn.Module):
    def __init__(self, width, n_labels, config):
        super().__init__()
        hidden = config["readout_hidden"]
        self.newest = config["decision_newest_tokens"]
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("std", torch.ones(width))
        self.inner = nn.Module()
        self.inner.reduce = nn.Linear(width, hidden)
        self.inner.gru = nn.GRU(hidden, hidden, batch_first=True)
        # Trained archive includes this earlier final-token head. RC1 uses each instead.
        self.inner.out = nn.Linear(hidden, n_labels)
        self.each = nn.Linear(hidden, n_labels)
        self.pooling = LabelPooling(width, n_labels, config["model_options"]["label_pooling"]["spans"])

    def forward(self, tokens):
        inputs = (tokens - self.mean) / self.std
        states, _ = self.inner.gru(torch.relu(self.inner.reduce(inputs)))
        logits = self.each(states) + self.pooling(inputs)
        return logits[:, -self.newest:].amax(1)


class Network(nn.Module):
    def __init__(self, config):
        super().__init__()
        audio, width = config["audio_config"], config["hidden_size"]
        self.encoder = JevTinyAudioEncoder(audio)
        self.adaptor = JevAudioAdaptor(audio, width)
        self.readout = Readout(width, len(config["labels"]), config)

    def forward(self, mel):
        lengths = torch.full((len(mel),), mel.shape[1], device=mel.device)
        encoded, lengths = self.encoder(mel, lengths)
        tokens, _ = self.adaptor(encoded, lengths)
        return self.readout(tokens)
