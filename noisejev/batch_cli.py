"""Score folders of mono PCM16 WAVs and write a fault-statistics report.

Writes alerts.csv (one row per alert), files.csv (one row per file), summary.json and summary.md.
Each file is scored from a reset state, as if streamed through `noisejev`.
"""
import argparse
from pathlib import Path
import sys
import time

import torch

from . import hub
from ._cli import add_input_rate, add_model_options, check_model_options, load_detector
from .batch import find_wavs, score_files
from .report import write_report


def _device_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return f"CPU ({torch.get_num_threads()} threads)"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path, help="WAV files and/or folders (searched recursively)")
    parser.add_argument("--out", type=Path, default=Path("noisejev-report"), help="report folder (default: %(default)s)")
    add_model_options(parser)
    add_input_rate(parser)
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda:0")
    parser.add_argument("--batch-size", type=int, default=64, help="windows per network call (default: %(default)s)")
    args = parser.parse_args(argv)
    check_model_options(parser, args)
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    missing = [str(p) for p in args.inputs if not p.exists()]
    if missing:
        parser.error(f"not found: {', '.join(missing)}")
    paths = find_wavs(args.inputs)
    if not paths:
        parser.error("no .wav files found")

    started = time.perf_counter()
    detector = load_detector(args, args.device)
    load_s = time.perf_counter() - started
    print(f"{len(paths)} files; model loaded in {load_s:.1f} s on {_device_name(detector.device)}", file=sys.stderr)

    results, audio_s, shown = [], 0.0, time.perf_counter()
    started = time.perf_counter()
    for result in score_files(detector, paths, args.batch_size, input_rate=args.input_rate):
        results.append(result)
        audio_s += result.duration_s
        if time.perf_counter() - shown > 5 or len(results) == len(paths):
            elapsed = time.perf_counter() - started
            print(f"  {len(results)}/{len(paths)} files, {audio_s / 3600:.2f} h of audio, "
                  f"{audio_s / elapsed:.0f}x real time", file=sys.stderr)
            shown = time.perf_counter()
    wall_s = time.perf_counter() - started

    policy = detector.policy
    settings = {
        "model": f"{hub.REPO_ID}@{hub.REVISION}" if args.from_hub else args.model,
        "device": str(detector.device), "device_name": _device_name(detector.device),
        "input_rate": args.input_rate, "detector_rate": detector.sample_rate,
        "batch_size": args.batch_size, "precision": "float32", "torch": torch.__version__,
        "model_load_s": round(load_s, 2), "window_s": detector.window / detector.sample_rate,
        "hop_s": detector.hop / detector.sample_rate, "thresholds": policy.thresholds,
        "off_ratio": policy.off_ratio, "hold_s": policy.hold_samples / detector.sample_rate}
    summary = write_report(args.out, results, detector.labels, detector.sample_rate, detector.window,
                           wall_s, settings)
    if summary["status"] != "ok":
        print(f"Warning: {len(summary['skipped'])} skipped, {summary['too_short_files']} too short; "
              f"see {args.out / 'files.csv'} for reasons.", file=sys.stderr)
    if not summary["scored_files"]:
        print(f"No files scored. No fault assessment was made. Report: {args.out / 'summary.md'}",
              file=sys.stderr)
        raise SystemExit(1)
    print(f"{summary['files_with_alerts']} of {summary['scored_files']} files had alerts; "
          f"{summary['alerts']} alerts in {summary['scored_audio_s']:.2f} s of scored files; "
          f"{summary['audio_s']:.2f} s ingested ({summary['x_real_time']}x real time). "
          f"Report: {args.out / 'summary.md'}")


if __name__ == "__main__":
    main()
