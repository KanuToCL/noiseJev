"""Many live streams on one loaded model: each call scores every stream's new hops together.

Each stream behaves like its own `Detector`, with the same windows, warm-up, alert policy and reset
rules; only the network call is shared. Use it to monitor several microphones, channels or lines
from one process and one copy of the weights. With `batch_size=1` the scores equal separate
detectors exactly; larger batches use other matrix kernels and can differ in the last digits.
"""
from .detector import _waveform


class StreamGroup:
    def __init__(self, detector, batch_size=256):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.detector, self.batch_size = detector, batch_size
        self._streams = {}

    def keys(self):
        return list(self._streams)

    def reset(self, key):
        """Restart one stream, for example after an input gap; its clock starts again at zero."""
        self._streams[key].reset()

    def remove(self, key):
        del self._streams[key]

    def process(self, chunks):
        """Feed {key: samples}; a new key starts a stream. Returns {key: rows} as `Detector.process` does.

        Every chunk is validated before any stream advances, so a bad chunk changes nothing.
        """
        samples = {key: _waveform(pcm) for key, pcm in chunks.items()}
        pending = []
        for key, wave in samples.items():
            stream = self._streams.get(key)
            if stream is None:
                stream = self._streams[key] = self.detector.new_stream()
            pending += [(key, end, window) for end, window in stream._advance(wave)]
        out = {key: [] for key in chunks}
        labels = self.detector.labels
        for start in range(0, len(pending), self.batch_size):
            part = pending[start:start + self.batch_size]
            for (key, end, _), row in zip(part, self.detector.score_windows([w for _, _, w in part])):
                scores = dict(zip(labels, row.tolist()))
                out[key].append({"end_sample": end, "scores": scores,
                                 "events": self._streams[key].policy.update(scores, end)})
        return out
