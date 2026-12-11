import pytest

from noisejev import AlertState

HOP = 7680


@pytest.fixture
def state():
    return AlertState(["hum", "clicks"], {"hum": 0.5, "clicks": 0.9}, off_ratio=0.8, hold_s=1.0)


def _kinds(events):
    return [(e["kind"], e["label"]) for e in events]


def test_score_equal_to_threshold_opens(state):
    assert _kinds(state.update({"hum": 0.5, "clicks": 0.0}, HOP)) == [("on", "hum")]


def test_alert_stays_open_at_off_ratio_boundary(state):
    state.update({"hum": 0.6, "clicks": 0.0}, HOP)
    # 0.5 * 0.8 = 0.4 keeps the alert open and refreshes the hold timer.
    assert state.update({"hum": 0.4, "clicks": 0.0}, 2 * HOP) == []


def test_alert_closes_only_after_hold(state):
    state.update({"hum": 0.6, "clicks": 0.0}, HOP)
    low = {"hum": 0.1, "clicks": 0.0}
    # Hold is 16,000 samples; 2 hops = 15,360 < 16,000, 3 hops = 23,040 >= 16,000.
    assert state.update(low, 2 * HOP) == []
    assert state.update(low, 3 * HOP) == []
    assert _kinds(state.update(low, 4 * HOP)) == [("off", "hum")]


def test_labels_are_independent(state):
    events = state.update({"hum": 0.7, "clicks": 0.95}, HOP)
    assert _kinds(events) == [("on", "hum"), ("on", "clicks")]


def test_clock_must_advance(state):
    state.update({"hum": 0.0, "clicks": 0.0}, HOP)
    with pytest.raises(ValueError, match="advance"):
        state.update({"hum": 0.0, "clicks": 0.0}, HOP)


def test_scores_must_cover_labels(state):
    with pytest.raises(ValueError):
        state.update({"hum": 0.2}, HOP)
