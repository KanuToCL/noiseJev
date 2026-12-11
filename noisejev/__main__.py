"""Replay a mono 16 kHz PCM16 WAV through noiseJev-16k RC1."""
import argparse
import json
from pathlib import Path
import wave

import numpy as np

from . import Detector, hub


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="16 kHz mono uncompressed signed PCM16 WAV")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", default=".", help="local RC1 directory (default: current directory)")
    source.add_argument("--from-hub", action="store_true",
                        help=f"use {hub.REPO_ID} at the pinned revision, downloaded once and verified")
    parser.add_argument("--cache-dir", help="Hugging Face cache directory for --from-hub")
    parser.add_argument("--offline", action="store_true", help="with --from-hub, use only cached files")
    parser.add_argument("--verify", action="store_true",
                        help="check a local --model directory against the pinned SHA-256 values")
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda:0")
    parser.add_argument("--scores", action="store_true", help="also print each hop and all 12 scores")
    args = parser.parse_args(argv)
    if (args.cache_dir or args.offline) and not args.from_hub:
        parser.error("--cache-dir and --offline apply only with --from-hub")
    with wave.open(str(args.wav), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (16000, 1, 2, "NONE"):
            parser.error("Expected an uncompressed 16 kHz mono PCM16 WAV; convert the input first.")
        if args.from_hub:
            directory = hub.download(args.cache_dir, args.offline)
        else:
            directory = args.model
            if args.verify:
                hub.verify_snapshot(directory)
        model = Detector.from_pretrained(directory, args.device)
        while chunk := wav.readframes(model.hop):
            for row in model.process(np.frombuffer(chunk, dtype="<i2")):
                end = row["end_sample"]
                timing = {"time_s": end / model.sample_rate, "warmup": end < model.window}
                if args.scores:
                    print(json.dumps({"type": "step", "end_sample": end, **timing, "scores": row["scores"]}))
                for event in row["events"]:
                    print(json.dumps({**event, **timing}))


if __name__ == "__main__":
    main()
