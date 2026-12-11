"""Model-independent check of the stream display after capture discontinuities."""
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
from pathlib import Path

import numpy as np
import pytest


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "live_monitor.py"


def load_example():
    if not EXAMPLE.exists():
        pytest.skip("Optional repository example not present in this distribution")
    spec = spec_from_file_location("live_monitor_example", EXAMPLE)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FixtureDetector:
    sample_rate, window = 16000, 38400

    def __init__(self):
        self.end = 0

    def reset(self):
        self.end = 0

    def process(self, samples):
        self.end += len(samples)
        events = [{"kind": "on", "label": "hum"}] if samples[0] else []
        return [{"end_sample": self.end, "events": events}]


def test_input_gap_clears_display_and_restarts_sample_clock():
    zeros = np.zeros(7680, dtype=np.int16)
    source = [(zeros+1, False), (zeros, False), (zeros, True)]
    out = StringIO()
    load_example().monitor(FixtureDetector(), source, out)
    lines = out.getvalue().splitlines()
    assert lines[0].strip() == "0.48 s (warm-up) | hum"
    assert lines[1].strip() == "0.96 s (warm-up) | hum"
    assert "Input gap" in lines[2]
    assert lines[3].strip() == "0.48 s (warm-up) | No open alerts"
