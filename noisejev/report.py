"""Alert intervals and fault statistics for batch results, written as CSV, JSON and Markdown.

Flagged time runs on the alert clock. An alert opens at the end of the first hop whose score reaches
the label's cutoff, after the fault has started, and closes once the score has stayed below 0.8 x
cutoff for the 1 s hold, after the fault has ended. Flagged spans therefore start late and end late,
and durations run long. Counts, and which files are affected, are more reliable than durations.

Sections: intervals (Alert, file_alerts) · statistics (summarize) · output (write_report, markdown).
"""
import csv
import json
import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import median


@dataclass
class Alert:
    file: str
    label: str
    start_s: float
    end_s: float
    closed: bool   # False: still open at the last scored hop
    warmup: bool   # opened before the first full 2.4 s window
    peak_score: float

    @property
    def duration_s(self):
        return self.end_s - self.start_s


def file_alerts(result, name, labels, sample_rate, window):
    """Pair each opening with its closing; an alert still open ends at the last scored hop."""
    if result.status != "ok":
        return []
    column = {label: i for i, label in enumerate(labels)}
    ends = result.end_samples
    opened, alerts = {}, []

    def close(label, end, closed):
        start = opened.pop(label)
        span = (ends >= start) & (ends <= end)
        alerts.append(Alert(name, label, start / sample_rate, end / sample_rate, closed,
                            start < window, float(result.scores[span, column[label]].max())))

    for event in result.events:
        if event["kind"] == "on":
            opened[event["label"]] = event["end_sample"]
        else:
            close(event["label"], event["end_sample"], True)
    for label in list(opened):
        close(label, int(ends[-1]), False)
    return sorted(alerts, key=lambda a: (a.start_s, column[a.label]))


def _union_s(alerts):
    total, cursor = 0.0, None
    for start, end in sorted((a.start_s, a.end_s) for a in alerts):
        if cursor is None or start > cursor:
            total += end - start
            cursor = end
        elif end > cursor:
            total += end - cursor
            cursor = end
    return total


def _pct(part, whole):
    return round(100.0 * part / whole, 2) if whole else None


def display_names(results):
    """Paths relative to the folder they share, so reports stay readable and portable."""
    paths = [Path(r.path).resolve() for r in results]
    if not paths:
        return []
    try:
        root = Path(os.path.commonpath([p.parent for p in paths]))
    except ValueError:  # different drives
        return [p.as_posix() for p in paths]
    return [p.relative_to(root).as_posix() for p in paths]


def _audio_seconds(results, sample_rate):
    # Sum frames at their original rate before rounding, not the ceil(N/3) detector count.
    frames_by_rate = {}
    for result in results:
        rate = result.input_rate if result.input_frames is not None else sample_rate
        frames = result.input_frames if result.input_frames is not None else result.samples
        frames_by_rate[rate] = frames_by_rate.get(rate, 0) + frames
    return sum(frames / rate for rate, frames in frames_by_rate.items())


def summarize(results, names, alerts, labels, sample_rate, wall_s, settings):
    """Dataset-level statistics as a JSON-ready dict."""
    ingested = [r for r in results if r.status in ("ok", "too_short")]
    ok_files = [n for r, n in zip(results, names) if r.status == "ok"]
    audio_s = _audio_seconds(ingested, sample_rate)
    scored_s = _audio_seconds((r for r in ingested if r.status == "ok"), sample_rate)
    hours = scored_s / 3600
    by_file = {}
    for alert in alerts:
        by_file.setdefault(alert.file, []).append(alert)

    per_label = {}
    for label in labels:
        mine = [a for a in alerts if a.label == label]
        files = {a.file for a in mine}
        flagged = sum(a.duration_s for a in mine)
        per_label[label] = {
            "alerts": len(mine), "files": len(files), "files_pct": _pct(len(files), len(ok_files)),
            "flagged_s": round(flagged, 2), "flagged_pct_of_audio": _pct(flagged, scored_s),
            "median_alert_s": round(median(a.duration_s for a in mine), 2) if mine else None,
            "alerts_per_hour": round(len(mine) / hours, 2) if hours else None,
            "open_at_end": sum(not a.closed for a in mine), "opened_in_warmup": sum(a.warmup for a in mine)}

    pairs = {}
    for file_alerts_ in by_file.values():
        seen = set()
        for a, b in combinations(file_alerts_, 2):
            if a.label != b.label and a.start_s < b.end_s and b.start_s < a.end_s:
                seen.add(tuple(sorted((a.label, b.label), key=labels.index)))
        for pair in seen:
            pairs[pair] = pairs.get(pair, 0) + 1
    together = [{"labels": list(p), "files": n}
                for p, n in sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))]

    ranked = sorted(by_file.items(), key=lambda kv: -_union_s(kv[1]))[:10]
    top = [{"file": f, "flagged_s": round(_union_s(a), 2),
            "labels": [label for label in labels if any(x.label == label for x in a)]} for f, a in ranked]
    return {
        "status": "no_scored_files" if not ok_files else ("partial" if len(ok_files) < len(results) else "ok"),
        "files": len(results), "scored_files": len(ok_files),
        "too_short_files": sum(r.status == "too_short" for r in ingested),
        "skipped": [{"file": n, "reason": r.status} for r, n in zip(results, names)
                    if r.status not in ("ok", "too_short")],
        "audio_s": round(audio_s, 2), "scored_audio_s": round(scored_s, 2),
        "files_with_alerts": len(by_file),
        "files_without_alerts": len(ok_files) - len(by_file), "alerts": len(alerts),
        "per_label": per_label, "flagged_together": together, "most_flagged_files": top,
        "wall_s": round(wall_s, 2), "x_real_time": round(audio_s / wall_s, 1) if wall_s and ok_files else None,
        "settings": settings}


def _hms(seconds):
    if seconds >= 3600:
        return f"{int(seconds // 3600)} h {int(seconds % 3600 // 60):02d} min"
    if seconds >= 60:
        return f"{int(seconds // 60)} min {int(seconds % 60):02d} s"
    return f"{seconds:.1f} s"


def markdown(summary, labels):
    s, cfg = summary, summary["settings"]
    lines = [
        "# noiseJev batch report", "",
        f"{s['files']} files · {_hms(s['audio_s'])} ingested · {_hms(s['scored_audio_s'])} in scored files"
        f" · {len(s['skipped'])} skipped"
        f" · {s['too_short_files']} too short for a decision", ""]
    if cfg.get("input_rate"):
        lines += [f"Input: {cfg['input_rate']} Hz · detector clock: {cfg['detector_rate']} Hz", ""]
    if not s["scored_files"]:
        lines += ["**No files scored. No fault assessment was made.**", "",
                  "Check the input rate, WAV format and durations in `files.csv`.", ""]
        lines += [f"- {k['file']}: {k['reason']}" for k in s["skipped"]]
        return "\n".join(lines)
    if s["scored_files"] < s["files"]:
        lines += ["**Partial result.** Unscored files are not evidence of clean audio. See `files.csv`.", ""]
    lines += [
        f"Scored in {_hms(s['wall_s'])} on {cfg['device_name']} (batch {cfg['batch_size']}, FP32): "
        f"**{s['x_real_time']}× real time** for ingested duration, including WAV reads.", "",
        f"**{s['files_with_alerts']} of {s['scored_files']} files** had at least one alert "
        f"({_pct(s['files_with_alerts'], s['scored_files'])}%); {s['files_without_alerts']} had none.", "",
        "Alerts per hour and flagged percentages use only the duration of files with decisions.", "",
        "| Fault | Files flagged | % of files | Alerts | Alerts per hour | Flagged time | % of scored audio | Median alert |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label in labels:
        p = s["per_label"][label]
        median_s = f"{p['median_alert_s']:.1f} s" if p["median_alert_s"] is not None else "–"
        lines.append(f"| {label.replace('_', ' ')} | {p['files']} | {p['files_pct']}% | {p['alerts']} | "
                     f"{p['alerts_per_hour']} | {_hms(p['flagged_s'])} | {p['flagged_pct_of_audio']}% | {median_s} |")
    if s["flagged_together"]:
        lines += ["", "## Faults flagged at the same time", "", "| Faults | Files |", "|---|---:|"]
        lines += [f"| {' + '.join(label.replace('_', ' ') for label in t['labels'])} | {t['files']} |"
                  for t in s["flagged_together"][:10]]
    if s["most_flagged_files"]:
        lines += ["", "## Files with the most flagged time", "", "| File | Flagged | Faults |", "|---|---:|---|"]
        lines += [f"| {t['file']} | {_hms(t['flagged_s'])} | {', '.join(label.replace('_', ' ') for label in t['labels'])} |"
                  for t in s["most_flagged_files"]]
    if s["skipped"]:
        lines += ["", "## Skipped files", ""] + [f"- {k['file']}: {k['reason']}" for k in s["skipped"]]
    lines += ["", "## How to read this", "",
              "- An alert opens after its fault starts and closes after it ends (the 1 s hold, plus the "
              "2.4 s each decision looks back over), so flagged time runs long. Counts and which files are "
              "affected are more reliable than durations.",
              "- Alerts opened in the first 2.4 s of a file, before a full window, are marked `warmup` in "
              "`alerts.csv`. Alerts still open at the end of a file are marked `closed = False`.",
              "- No alert does not prove a recording is fault-free.",
              f"- Model: {cfg['model']}. Per-label cutoffs, 0.8 close ratio and 1 s hold as released.", ""]
    return "\n".join(lines)


def write_report(out_dir, results, labels, sample_rate, window, wall_s, settings):
    """Write alerts.csv, files.csv, summary.json and summary.md; return the summary dict."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = display_names(results)
    per_file = [file_alerts(r, n, labels, sample_rate, window) for r, n in zip(results, names)]
    alerts = [a for group in per_file for a in group]

    with (out / "alerts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label", "start_s", "end_s", "duration_s", "closed", "warmup", "peak_score"])
        for a in alerts:
            writer.writerow([a.file, a.label, f"{a.start_s:.2f}", f"{a.end_s:.2f}", f"{a.duration_s:.2f}",
                             a.closed, a.warmup, f"{a.peak_score:.6f}"])
    with (out / "files.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "status", "duration_s", "decisions", "alerts", "faults", "flagged_s_any"]
                        + [f"flagged_s_{label}" for label in labels])
        for r, n, group in zip(results, names, per_file):
            duration = r.duration_s if r.input_frames is not None else r.samples / sample_rate
            writer.writerow([n, r.status, f"{duration:.2f}", len(r.end_samples), len(group),
                             ";".join(label for label in labels if any(a.label == label for a in group)),
                             f"{_union_s(group):.2f}"]
                            + [f"{sum(a.duration_s for a in group if a.label == label):.2f}" for label in labels])

    summary = summarize(results, names, alerts, labels, sample_rate, wall_s, settings)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(markdown(summary, labels), encoding="utf-8")
    return summary
