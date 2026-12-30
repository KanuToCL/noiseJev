"""Real-weight checks; set NOISEJEV_MODEL_DIR to a directory from `noisejev-download`."""
import os
from pathlib import Path

import numpy as np
import pytest

from noisejev import Detector, Stream48k, StreamGroup, hub
from noisejev.adapter import Decimator48
from noisejev.batch import read_pcm16, score_files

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


def test_rc1_48k_matches_explicit_conversion_and_reset(detector):
    x = np.random.default_rng(480).integers(-3000, 3001, 144000, dtype=np.int16).astype("<i2")
    expected = detector.new_stream().process(Decimator48().process(x))
    stream = Stream48k(detector)
    actual = [row for i in range(0, len(x), 1001) for row in stream.process(x[i:i + 1001])]
    assert len(actual) == 6 and actual == expected
    stream.reset()
    assert stream.process(x) == expected


def test_rc1_batch_matches_streaming_on_the_demo_recording(detector):
    path = Path(__file__).parents[1] / "examples" / "demo" / "pairs" / "input.wav"
    if not path.is_file() and (path.parents[3] / "PKG-INFO").is_file():
        pytest.skip("Optional demo audio is only included in the repository checkout")
    detector.reset()
    rows = detector.process(read_pcm16(path))
    detector.reset()
    events = [e for r in rows for e in r["events"]]
    exact = next(score_files(detector, [path], batch_size=1))
    assert exact.scores.tolist() == [[r["scores"][label] for label in detector.labels] for r in rows]
    assert exact.events == events and len(events) > 10
    batched = next(score_files(detector, [path], batch_size=32))

    def key(e):
        return e["kind"], e["label"], e["end_sample"]

    assert [key(e) for e in batched.events] == [key(e) for e in events]
    assert np.abs(batched.scores - exact.scores).max() < 1e-4


def test_rc1_stream_group_matches_separate_detectors(detector):
    rng = np.random.default_rng(3)
    audio = {k: (rng.standard_normal(detector.hop * 3 + 500) * 1500).astype(np.int16) for k in "ab"}
    expected = {}
    for key, pcm in audio.items():
        stream = detector.new_stream()
        expected[key] = stream.process(pcm[:9000]) + stream.process(pcm[9000:])
    group = StreamGroup(detector, batch_size=1)
    first = group.process({k: pcm[:9000] for k, pcm in audio.items()})
    second = group.process({k: pcm[9000:] for k, pcm in audio.items()})
    assert {k: first[k] + second[k] for k in audio} == expected
