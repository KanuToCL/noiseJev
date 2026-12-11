"""Real-weight checks; set NOISEJEV_MODEL_DIR to a directory from `noisejev-download`."""
import os

import numpy as np
import pytest

from noisejev import Detector, hub

MODEL_DIR = os.environ.get("NOISEJEV_MODEL_DIR")
pytestmark = pytest.mark.skipif(not MODEL_DIR, reason="NOISEJEV_MODEL_DIR is not set")


@pytest.fixture(scope="module")
def detector():
    hub.verify_snapshot(MODEL_DIR)
    return Detector.from_pretrained(MODEL_DIR, "cpu")


def test_rc1_snapshot_scores_twelve_labels_in_unit_interval(detector):
    rng = np.random.default_rng(0)
    pcm = (rng.standard_normal(detector.window) * 2000).astype(np.int16)
    scores = detector.score_window(pcm)
    assert list(scores) == list(detector.labels) and len(scores) == 12
    assert all(0.0 <= s <= 1.0 for s in scores.values())


def test_rc1_chunking_matches_whole_stream(detector):
    rng = np.random.default_rng(2)
    pcm = (rng.standard_normal(detector.hop * 3 + 100) * 2000).astype(np.int16)
    detector.reset()
    whole = detector.process(pcm)
    detector.reset()
    parts = detector.process(pcm[:5000]) + detector.process(pcm[5000:])
    assert parts == whole
