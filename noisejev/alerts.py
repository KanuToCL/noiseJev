"""Hysteresis state on the audio sample clock. An instance belongs to one stream."""
import math


class AlertState:
    def __init__(self, labels, thresholds, off_ratio=0.8, hold_s=1., sample_rate=16000):
        self.labels = tuple(labels)
        self.thresholds = dict(thresholds)
        if set(self.labels) != set(self.thresholds) or not all(
                math.isfinite(x) and 0 <= x <= 1 for x in self.thresholds.values()):
            raise ValueError("Missing or invalid per-label cutoff")
        if not (0 < off_ratio <= 1 and math.isfinite(hold_s) and hold_s >= 0 and sample_rate > 0):
            raise ValueError("Invalid hysteresis configuration")
        self.off_ratio = off_ratio
        self.hold_samples = round(hold_s * sample_rate)
        self.reset()

    def reset(self):
        self.active = dict.fromkeys(self.labels, False)
        self.last_above = dict.fromkeys(self.labels, 0)
        self.last_end = 0

    def update(self, scores, end_sample):
        if end_sample <= self.last_end:
            raise ValueError("The audio sample clock must advance (reset between streams)")
        if set(scores) != set(self.labels) or not all(
                math.isfinite(x) and 0 <= x <= 1 for x in scores.values()):
            raise ValueError("Expected one finite score between zero and one per label")
        self.last_end = end_sample
        events = []
        for label in self.labels:
            score, cutoff = scores[label], self.thresholds[label]
            if not self.active[label]:
                if score < cutoff:
                    continue
                self.active[label] = True
                self.last_above[label] = end_sample
                kind = "on"
            elif score >= cutoff * self.off_ratio:
                self.last_above[label] = end_sample
                continue
            elif end_sample - self.last_above[label] >= self.hold_samples:
                self.active[label] = False
                kind = "off"
            else:
                continue
            events.append({"type": "alert", "kind": kind, "label": label,
                           "score": round(float(score), 6), "end_sample": int(end_sample)})
        return events
