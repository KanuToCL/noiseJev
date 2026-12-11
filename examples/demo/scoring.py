"""Score alert openings against injected episodes with the McGill evaluation rule.

An opening of the injected label matches when it happens at or after the onset and its
2.4 s evidence window still overlaps the episode (0.1 s tolerance). Unmatched openings are
classified as warm-up, repeat (same label re-opening for an already matched episode),
confusion (another label while a fault's evidence is in view) or false alarm (clean speech).
"""
TOLERANCE_S = 0.1


def score(injections, events, sample_rate, window_samples):
    window = window_samples / sample_rate
    episodes = [dict(label=i["label"], start_s=i["start_sample"] / sample_rate,
                     end_s=i["end_sample"] / sample_rate) for i in injections]
    openings = [dict(label=e["label"], time_s=e["end_sample"] / sample_rate)
                for e in events if e["kind"] == "on"]
    used = set()
    for ep in episodes:
        ep.update(outcome="missed", alert_on_s=None, delay_s=None, before_offset=False)
        for k, op in enumerate(openings):
            if k in used or op["label"] != ep["label"]:
                continue
            if ep["start_s"] <= op["time_s"] and op["time_s"] - window <= ep["end_s"] + TOLERANCE_S:
                used.add(k)
                ep.update(outcome="detected", alert_on_s=op["time_s"],
                          delay_s=round(op["time_s"] - ep["start_s"], 4),
                          before_offset=op["time_s"] <= ep["end_s"])
                break
    extra = []
    for k, op in enumerate(openings):
        if k in used:
            continue
        in_view = [ep for ep in episodes
                   if ep["start_s"] <= op["time_s"] and op["time_s"] - window <= ep["end_s"] + TOLERANCE_S]
        if op["time_s"] < window:
            kind, during = "warmup", None
        elif any(ep["label"] == op["label"] and ep["outcome"] == "detected" for ep in in_view):
            kind, during = "repeat", op["label"]
        elif in_view:
            kind, during = "confusion", in_view[0]["label"]
        else:
            kind, during = "false_alarm", None
        extra.append(dict(op, kind=kind, during=during))
    hits = sorted(ep["delay_s"] for ep in episodes if ep["outcome"] == "detected")
    summary = dict(
        episodes=len(episodes), detected=len(hits), missed=len(episodes) - len(hits),
        within_1s=sum(d <= 1.0 for d in hits),
        median_delay_s=(hits[len(hits) // 2] if len(hits) % 2 else
                        (hits[len(hits) // 2 - 1] + hits[len(hits) // 2]) / 2) if hits else None,
        **{k: sum(x["kind"] == k for x in extra) for k in ("false_alarm", "confusion", "repeat", "warmup")},
    )
    return dict(rule=dict(tolerance_s=TOLERANCE_S, evidence_window_s=window), summary=summary,
                episodes=episodes, extra=extra)
