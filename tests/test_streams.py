import numpy as np
import pytest

from noisejev import StreamGroup
from test_batch import bursty, transitions

HOP, WINDOW = 7680, 38400


def feeds(seed=0):
    """Three streams with irregular chunk sizes; 'c' joins late and 'b' sometimes sends nothing."""
    rng = np.random.default_rng(seed)
    audio = {key: bursty(k + 10, 12.0) for k, key in enumerate("abc")}
    cursor = dict.fromkeys(audio, 0)
    rounds = []
    for r in range(40):
        chunk = {}
        for key, pcm in audio.items():
            if key == "c" and r < 8:
                continue
            size = 0 if key == "b" and r % 5 == 0 else int(rng.integers(1000, 12000))
            chunk[key] = pcm[cursor[key]:cursor[key] + size]
            cursor[key] += size
        rounds.append(chunk)
    return rounds


def separate(make_detector, rounds):
    detectors, out = {}, {}
    for chunk in rounds:
        for key, pcm in chunk.items():
            out.setdefault(key, []).extend(detectors.setdefault(key, make_detector()).process(pcm))
    return out


def grouped(make_detector, rounds, batch_size):
    group, out = StreamGroup(make_detector(), batch_size), {}
    for chunk in rounds:
        for key, rows in group.process(chunk).items():
            out.setdefault(key, []).extend(rows)
    return group, out


def test_batch_size_one_matches_separate_detectors_exactly(make_detector):
    rounds = feeds()
    expected = separate(make_detector, rounds)
    _, got = grouped(make_detector, rounds, 1)
    assert got == expected
    assert sum(len(r["events"]) for rows in got.values() for r in rows) > 0


def test_larger_batches_keep_the_same_alerts(make_detector):
    rounds = feeds(1)
    expected = separate(make_detector, rounds)
    _, got = grouped(make_detector, rounds, 64)
    for key, rows in expected.items():
        assert [r["end_sample"] for r in got[key]] == [r["end_sample"] for r in rows]
        a = np.array([list(r["scores"].values()) for r in got[key]])
        b = np.array([list(r["scores"].values()) for r in rows])
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)
        events = lambda rs: [e for r in rs for e in r["events"]]
        assert transitions(events(got[key])) == transitions(events(rows))


def test_streams_share_one_network_call_per_batch(make_detector):
    group = StreamGroup(make_detector(), batch_size=4)
    group.process({k: np.zeros(HOP * 2, np.int16) for k in "abc"})
    assert [len(m) for m in group.detector.network.calls] == [4, 2]


def test_reset_and_remove_restart_one_stream(make_detector):
    group = StreamGroup(make_detector(), batch_size=8)
    out = group.process({"a": bursty(1, 3.0), "b": bursty(2, 3.0)})
    assert [r["end_sample"] for r in out["a"]] == [HOP * k for k in range(1, 7)]
    group.reset("a")
    out = group.process({"a": bursty(3, 0.5), "b": bursty(4, 0.5)})
    assert [r["end_sample"] for r in out["a"]] == [HOP] and out["b"][0]["end_sample"] == 7 * HOP
    group.remove("b")
    assert group.keys() == ["a"]


def test_a_bad_chunk_changes_no_stream(make_detector):
    group = StreamGroup(make_detector())
    group.process({"a": bursty(1, 1.0)})
    with pytest.raises(ValueError):
        group.process({"a": bursty(2, 1.0), "b": np.zeros((2, 100), np.int16)})
    assert group.keys() == ["a"]
    assert group.process({"a": np.zeros(HOP, np.int16)})["a"][0]["end_sample"] == 3 * HOP


def test_score_windows_matches_score_window_for_one_window(make_detector):
    detector = make_detector()
    window = bursty(5, WINDOW / 16000)
    one = detector.score_window(window)
    assert detector.score_windows([window.astype(np.float32) / 32768])[0].tolist() == list(one.values())
    with pytest.raises(ValueError):
        detector.score_windows([np.zeros(WINDOW - 1, np.float32)])


def test_new_stream_shares_the_model_but_not_the_state(make_detector):
    detector = make_detector()
    detector.process(bursty(6, 2.0))
    other = detector.new_stream()
    assert other.network is detector.network and other._end == 0 and detector._end > 0
    assert other.policy is not detector.policy and other.policy.active is not detector.policy.active
