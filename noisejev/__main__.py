"""Replay a mono PCM16 WAV through noiseJev-16k RC1."""
import argparse
import json
from pathlib import Path

from . import Detector, Stream48k  # noqa: F401
from ._cli import add_input_rate, add_model_options, check_model_options, load_detector
from ._wav import WavError, open_pcm16


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="mono uncompressed signed PCM16 WAV")
    add_input_rate(parser)
    add_model_options(parser)
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda:0")
    parser.add_argument("--scores", action="store_true", help="also print each hop and all 12 scores")
    args = parser.parse_args(argv)
    check_model_options(parser, args)
    try:
        with open_pcm16(args.wav, args.input_rate) as wav:
            model = load_detector(args, args.device)
            stream, block = model, model.hop
            if args.input_rate == 48000:
                stream = Stream48k(model)
                block = stream.input_hop
            for chunk in wav.blocks(block):
                for row in stream.process(chunk):
                    _print_row(row, model, args.scores)
    except WavError as exc:
        parser.error(f"{exc}. For 48 kHz input use --input-rate 48000.")


def _print_row(row, model, scores):
    end = row["end_sample"]
    timing = {"time_s": end / model.sample_rate, "warmup": end < model.window}
    if scores:
        print(json.dumps({"type": "step", "end_sample": end, **timing, "scores": row["scores"]}))
    for event in row["events"]:
        print(json.dumps({**event, **timing}))


if __name__ == "__main__":
    main()
