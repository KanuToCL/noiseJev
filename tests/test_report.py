import csv
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import LABELS
from noisejev import batch_cli
from noisejev.batch import FileResult
from noisejev.report import _union_s, display_names, file_alerts, summarize, write_report
from test_batch import bursty, write_wav

SR, HOP, WINDOW = 16000, 7680, 38400


def on(label, k):
    return {"type": "alert", "kind": "on", "label": label, "score": 0.9, "end_sample": k * HOP}


def off(label, k):
    return {"type": "alert", "kind": "off", "label": label, "score": 0.1, "end_sample": k * HOP}


def result(path, n, events, peaks=()):
    scores = np.full((n, len(LABELS)), 0.05, np.float32)
    for label, k, value in peaks:
        scores[k - 1, LABELS.index(label)] = value
    return FileResult(Path(path), "ok", n * HOP + 100, np.arange(1, n + 1) * HOP, scores, events)


@pytest.fixture
def batch():
    """Three files: hum then clipping overlapping; nothing; hum during warm-up, still open at the end."""
    return [
        result("/lab/line1/a.wav", 40, [on("hum", 10), on("clipping", 12), off("hum", 20), off("clipping", 25)],
               peaks=[("hum", 14, 0.97)]),
        result("/lab/line1/b.wav", 30, []),
        result("/lab/line2/c.wav", 20, [on("hum", 2)]),
        FileResult(Path("/lab/line2/d.wav"), "not 16 kHz mono PCM16 (44100 Hz, 1 ch, 16-bit)"),
        FileResult(Path("/lab/line2/e.wav"), "too_short", 5000),
    ]


def alerts_of(batch):
    names = display_names(batch)
    return names, [a for r, n in zip(batch, names) for a in file_alerts(r, n, LABELS, SR, WINDOW)]


def test_alerts_pair_openings_with_closings_and_mark_warmup_and_open_at_end(batch):
    _, alerts = alerts_of(batch)
    hum_a, clip_a, hum_c = alerts
    assert (hum_a.file, hum_a.label, hum_a.start_s, hum_a.end_s) == ("line1/a.wav", "hum", 4.8, 9.6)
    assert hum_a.closed and not hum_a.warmup and hum_a.peak_score == pytest.approx(0.97)
    assert (clip_a.start_s, clip_a.end_s) == (5.76, 12.0)
    assert (hum_c.file, hum_c.start_s, hum_c.end_s) == ("line2/c.wav", 0.96, 9.6)
    assert hum_c.warmup and not hum_c.closed


def test_union_counts_overlapping_alerts_once(batch):
    _, alerts = alerts_of(batch)
    assert _union_s(alerts[:2]) == pytest.approx(12.0 - 4.8)


def test_summary_counts_files_labels_and_overlaps(batch):
    names, alerts = alerts_of(batch)
    s = summarize(batch, names, alerts, list(LABELS), SR, wall_s=2.0, settings={})
    assert (s["files"], s["scored_files"], s["too_short_files"]) == (5, 3, 1)
    assert s["skipped"] == [{"file": "line2/d.wav", "reason": batch[3].status}]
    assert (s["files_with_alerts"], s["files_without_alerts"], s["alerts"]) == (2, 1, 3)
    audio_s = (90 * HOP + 300 + 5000) / SR
    assert s["audio_s"] == round(audio_s, 2) and s["x_real_time"] == round(audio_s / 2.0, 1)
    hum = s["per_label"]["hum"]
    assert (hum["alerts"], hum["files"], hum["open_at_end"], hum["opened_in_warmup"]) == (2, 2, 1, 1)
    assert hum["flagged_s"] == pytest.approx(4.8 + 8.64) and hum["median_alert_s"] == pytest.approx(6.72)
    assert hum["files_pct"] == pytest.approx(66.67)
    assert s["per_label"]["noise"]["alerts"] == 0 and s["per_label"]["noise"]["median_alert_s"] is None
    assert s["flagged_together"] == [{"labels": ["clipping", "hum"], "files": 1}]
    assert [t["file"] for t in s["most_flagged_files"]] == ["line2/c.wav", "line1/a.wav"]


def test_write_report_writes_csv_json_and_markdown(tmp_path, batch):
    summary = write_report(tmp_path, batch, list(LABELS), SR, WINDOW, 2.0,
                           {"device_name": "test CPU", "batch_size": 8, "model": "test"})
    rows = list(csv.DictReader((tmp_path / "alerts.csv").open(encoding="utf-8")))
    assert [(r["file"], r["label"], r["start_s"], r["closed"]) for r in rows] == [
        ("line1/a.wav", "hum", "4.80", "True"), ("line1/a.wav", "clipping", "5.76", "True"),
        ("line2/c.wav", "hum", "0.96", "False")]
    files = {r["file"]: r for r in csv.DictReader((tmp_path / "files.csv").open(encoding="utf-8"))}
    assert files["line1/a.wav"]["faults"] == "clipping;hum" and files["line1/a.wav"]["flagged_s_any"] == "7.20"
    assert files["line1/b.wav"]["alerts"] == "0" and files["line2/d.wav"]["status"].startswith("not 16 kHz")
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8")) == summary
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "**2 of 3 files** had at least one alert" in md and "| clipping + hum | 1 |" in md
    assert "| hum | 2 | 66.67% | 2 |" in md and "line2/d.wav: not 16 kHz" in md


@pytest.mark.parametrize("rate", [16000, 48000])
def test_short_files_do_not_dilute_alert_rates_or_flagged_percentages(tmp_path, rate):
    valid = result("valid.wav", 3, [on("hum", 1), off("hum", 3)])
    valid.input_rate = rate
    valid.input_frames = 3 * HOP * (rate // SR)
    valid.samples = 3 * HOP
    short = FileResult(Path("short.wav"), "too_short", 6400, input_rate=rate, input_frames=rate * 2 // 5)
    batch = [valid, short, FileResult(Path("bad.wav"), "unreadable WAV")]
    summary = write_report(tmp_path, batch, list(LABELS), SR, WINDOW, 1.0,
                           {"device_name": "test CPU", "batch_size": 8, "model": "test"})
    assert summary["audio_s"] == 1.84 and summary["scored_audio_s"] == 1.44
    assert summary["x_real_time"] == 1.8
    assert summary["per_label"]["hum"]["alerts_per_hour"] == 2500.0
    assert summary["per_label"]["hum"]["flagged_pct_of_audio"] == 66.67
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "1.8 s ingested" in md and "1.4 s in scored files" in md


def test_cli_scores_a_folder_and_writes_the_report(tmp_path, monkeypatch, make_detector, capsys):
    data = tmp_path / "data"
    data.mkdir()
    for k, seconds in enumerate((6.0, 3.0)):
        write_wav(data / f"take{k}.wav", bursty(k, seconds))
    monkeypatch.setattr(batch_cli, "load_detector", lambda args, device: make_detector())
    batch_cli.main([str(data), "--out", str(tmp_path / "report"), "--batch-size", "5"])
    summary = json.loads((tmp_path / "report" / "summary.json").read_text(encoding="utf-8"))
    assert summary["files"] == 2 and summary["settings"]["batch_size"] == 5
    assert "Report:" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["missing-folder"], ["{empty}"], ["{empty}", "--batch-size", "0"],
                                  ["{empty}", "--offline"]])
def test_cli_rejects_bad_arguments_before_loading_the_model(tmp_path, monkeypatch, argv):
    monkeypatch.setattr(batch_cli, "load_detector", lambda *a: pytest.fail("model loaded"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit):
        batch_cli.main([a.replace("{empty}", str(tmp_path / "empty")) for a in argv])
