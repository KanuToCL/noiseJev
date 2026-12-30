"""Model-source options shared by the `noisejev` and `noisejev-batch` commands."""
from . import Detector, hub


def add_input_rate(parser):
    parser.add_argument("--input-rate", type=int, choices=(16000, 48000), default=16000,
                        help="required WAV rate in Hz (default 16000); 48000 enables causal conversion")


def add_model_options(parser):
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", default=".", help="local RC1 directory (default: current directory)")
    source.add_argument("--from-hub", action="store_true",
                        help=f"use {hub.REPO_ID} at the pinned revision, downloaded once and verified")
    parser.add_argument("--cache-dir", help="Hugging Face cache directory for --from-hub")
    parser.add_argument("--offline", action="store_true", help="with --from-hub, use only cached files")
    parser.add_argument("--verify", action="store_true",
                        help="check a local --model directory against the pinned SHA-256 values")


def check_model_options(parser, args):
    if (args.cache_dir or args.offline) and not args.from_hub:
        parser.error("--cache-dir and --offline apply only with --from-hub")


def load_detector(args, device):
    if args.from_hub:
        directory = hub.download(args.cache_dir, args.offline)
    else:
        directory = args.model
        if args.verify:
            hub.verify_snapshot(directory)
    return Detector.from_pretrained(directory, device)
