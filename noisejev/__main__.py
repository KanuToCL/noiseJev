"""Replay a mono 16 kHz PCM16 WAV through noiseJev-16k RC1."""
import argparse
import json
from pathlib import Path
import wave

import numpy as np

from . import Detector  # noqa: F401  (kept importable here: tests patch Detector through this module)
from ._cli import add_model_options, check_model_options, load_detector


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="16 kHz mono uncompressed signed PCM16 WAV")
    add_model_options(parser)
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda:0")
    parser.add_argument("--scores", action="store_true", help="also print each hop and all 12 scores")
    args = parser.parse_args(argv)
    check_model_options(parser, args)
    with wave.open(str(args.wav), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (16000, 1, 2, "NONE"):
            parser.error("Expected an uncompressed 16 kHz mono PCM16 WAV; convert the input first.")
        model = load_detector(args, args.device)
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
