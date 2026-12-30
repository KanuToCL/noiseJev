"""Opt-in causal PCM16 input for the unchanged 16 kHz detector."""
import numpy as np

from .detector import Detector

INPUT_HZ = 48_000
FACTOR = 3
DELAY_SAMPLES = 150


class Decimator48:
    """301-tap, unity-DC FIR; passband to 7 kHz, stopband from 8 kHz.

    Start with zero history. Output k uses input through index 3*k inclusive.
    No extra samples are generated at EOF.
    """

    def __init__(self) -> None:
        n = np.arange(-DELAY_SAMPLES, DELAY_SAMPLES + 1)
        h = np.sinc(2 * 7500 / INPUT_HZ * n) * np.kaiser(len(n), 8.6)
        self._h = h / h.sum()
        self.reset()

    def reset(self) -> None:
        self._history = np.zeros(len(self._h) - 1, dtype=np.float64)
        self._phase = 0

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Return mono PCM16LE at 16 kHz, retaining filter history and phase."""
        if not isinstance(samples, np.ndarray) or samples.ndim != 1 or samples.dtype != np.dtype("<i2"):
            raise ValueError("expected a one-dimensional array of little-endian int16 samples")
        if not len(samples):
            return np.empty(0, dtype="<i2")
        combined = np.concatenate((self._history, samples))
        filtered = np.convolve(combined, self._h, mode="valid")
        result = filtered[self._phase::FACTOR]
        self._phase = (self._phase - len(samples)) % FACTOR
        self._history[:] = combined[-len(self._history):]
        return np.clip(np.rint(result), -32768, 32767).astype("<i2")


class Stream48k:
    """A separate mono 48 kHz PCM16LE stream sharing a Detector's weights.

    Use one instance per continuous source. All end_sample fields remain on
    the detector's 16 kHz clock, with no compensation for filter delay.
    """

    input_rate = INPUT_HZ
    delay_s = DELAY_SAMPLES / INPUT_HZ

    def __init__(self, detector: Detector) -> None:
        if detector.sample_rate * FACTOR != INPUT_HZ:
            raise ValueError("Stream48k requires a 16 kHz detector")
        self._detector = detector.new_stream()
        self._decimator = Decimator48()
        self.input_hop = detector.hop * FACTOR

    def reset(self) -> None:
        """Discard the FIR state, partial hop, audio history, clock and open alerts."""
        self._decimator.reset()
        self._detector.reset()

    def process(self, samples: np.ndarray) -> list[dict]:
        """Accept any number of samples; return Detector rows for complete hops."""
        pcm = self._decimator.process(samples)
        return self._detector.process(pcm) if pcm.size else []
