"""Make a 48 kHz mono test WAV and replay it through Stream48k. No recording needed."""
import argparse
import json
from pathlib import Path
import wave

import numpy as np

from noisejev import Detector, Stream48k, download_model
from noisejev.batch import score_files
from noisejev.hub import verify_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="local RC1 directory (default: verified Hub download)")
    parser.add_argument("--wav", type=Path, default=Path("fixture48.wav"), help="new WAV path, never overwritten")
    parser.add_argument("--check-batch", action="store_true", help="also compare offline output at batch size 1")
    args = parser.parse_args()
    if args.model is not None:
        verify_snapshot(args.model)
    model = Detector.from_pretrained(args.model or download_model())
    stream = Stream48k(model)
    # A repeatable noise burst between quiet sections, not a speech-quality benchmark.
    pcm = np.zeros(144000, dtype="<i2")
    pcm[24000:120000] = np.random.default_rng(48).integers(-3000, 3001, 96000, dtype=np.int16)
    with args.wav.open("xb") as file, wave.open(file, "wb") as out:
        out.setparams((1, 2, stream.input_rate, 0, "NONE", "not compressed"))
        out.writeframes(pcm.tobytes())

    # Deliberately split off the 3:1 phase boundary; the adapter owns the carry.
    rows = []
    for offset in range(0, len(pcm), 1001):
        for row in stream.process(pcm[offset:offset + 1001]):
            rows.append(row)
            print(json.dumps(row))
    if args.check_batch:
        result = next(score_files(model, [args.wav], batch_size=1, input_rate=48000))
        if result.status != "ok":
            raise RuntimeError(result.status)
        if (result.end_samples.tolist() != [r["end_sample"] for r in rows]
                or result.scores.tolist() != [[r["scores"][key] for key in model.labels] for r in rows]
                or result.events != [event for r in rows for event in r["events"]]):
            raise RuntimeError("batch and streaming decisions differ")


if __name__ == "__main__":
    main()
