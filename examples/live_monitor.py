"""A small terminal display for a real microphone or a WAV arriving at playback speed."""
import argparse
import sys
import time
import wave
from pathlib import Path

import numpy as np

from noisejev import Detector


def replay(path, hop, rate):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (rate, 1, 2, "NONE"):
            raise ValueError("Convert the WAV to uncompressed mono PCM16 at 16 kHz first.")
        start, total = time.monotonic(), 0
        while raw := wav.readframes(hop):
            samples = np.frombuffer(raw, dtype="<i2")
            total += len(samples)
            time.sleep(max(0, start + total / rate - time.monotonic()))
            yield samples, False


def microphone(hop, rate, input_device):
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise ValueError("For microphone input, install sounddevice and its PortAudio dependency.") from exc
    # Read full hops. The device continues acquiring samples while the model scores.
    # PortAudio flags missing input explicitly; never stitch across that gap.
    with sd.RawInputStream(samplerate=rate, channels=1, dtype="int16", blocksize=hop,
                           device=input_device, latency="high") as stream:
        while True:
            data, overflow = stream.read(hop)
            yield np.frombuffer(data, dtype=np.int16).copy(), overflow


def monitor(detector, source, out):
    active, segment = set(), 1
    for samples, gap in source:
        if gap:
            detector.reset()
            segment += 1
            active.clear()
            print(f"Input gap: reset. Starting segment {segment}; audio time restarts at zero.", file=out, flush=True)
        for row in detector.process(samples):
            for event in row["events"]:
                label = event["label"]
                if event["kind"] == "on":
                    active.add(label)
                else:
                    active.discard(label)
            t = row["end_sample"] / detector.sample_rate
            warm = " (warm-up)" if row["end_sample"] < detector.window else ""
            labels = ", ".join(sorted(active)) or "No open alerts"
            print(f"{t:6.2f} s{warm} | {labels}", file=out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mic", action="store_true", help="Open the local default input; Ctrl+C stops it")
    source.add_argument("--replay", type=Path, help="Feed a WAV at playback speed (no speaker output)")
    parser.add_argument("--model", required=True, help="Directory holding the official RC1 model data")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--input-device", type=int, help="Optional PortAudio input device number for --mic")
    args = parser.parse_args()
    if args.input_device is not None and not args.mic:
        parser.error("--input-device applies only to --mic")
    detector = Detector.from_pretrained(args.model, device=args.device)
    data = (microphone(detector.hop, detector.sample_rate, args.input_device) if args.mic else
            replay(args.replay, detector.hop, detector.sample_rate))
    print("Audio time | Open model alerts     (not microphone-to-alert latency)", flush=True)
    try:
        monitor(detector, data, sys.stdout)
    except KeyboardInterrupt:
        return
    except (ValueError, wave.Error) as exc:
        parser.exit(2, f"{exc}\n")
    finally:
        data.close()


if __name__ == "__main__":
    main()
