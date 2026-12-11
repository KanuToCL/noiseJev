"""Fetch the pinned noiseJev-16k RC1 config and weights from Hugging Face, data files only.

Nothing downloaded is imported or executed: the runner code is this installed package.
"""
import argparse
import hashlib
from pathlib import Path

REPO_ID = "kanutoCL/noiseJev-16k"
REVISION = "6af51818202c2110e94bd0f424ac155a4f64e7e4"
# Matches export_manifest.json export_files; config.json is a byte alias of noisejev_config.json.
PINNED_FILES = {
    "config.json": (2115, "8dddd41fa9f2a38ee30c9d6d40667b08795e388cd6909c3495cc92e103b6a717"),
    "model.safetensors": (698792248, "483cf230eb172a5ca25bab5fd45fdc0a9e1bdb01af2eedafdbe1ef6152f6ce55"),
}


class IntegrityError(RuntimeError):
    """A model file does not match the pinned RC1 size or SHA-256."""


def sha256_file(path, block=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path, name):
    size, sha256 = PINNED_FILES[name]
    path = Path(path)
    actual_size = path.stat().st_size
    if actual_size != size:
        raise IntegrityError(f"{path}: expected {size} bytes for {name}, found {actual_size}")
    actual = sha256_file(path)
    if actual != sha256:
        raise IntegrityError(f"{path}: SHA-256 {actual} does not match pinned {name} {sha256}")


def verify_snapshot(directory):
    """Check a local RC1 directory's weights and every config file present against the pins."""
    root = Path(directory)
    verify_file(root / "model.safetensors", "model.safetensors")
    configs = [p for p in (root / "config.json", root / "noisejev_config.json") if p.is_file()]
    if not configs:
        raise FileNotFoundError(f"No noisejev_config.json or config.json in {root}")
    for path in configs:
        verify_file(path, "config.json")


def download(cache_dir=None, local_files_only=False):
    """Return a directory holding the verified pinned config.json and model.safetensors."""
    from huggingface_hub import hf_hub_download

    paths = []
    for name in PINNED_FILES:
        path = Path(hf_hub_download(repo_id=REPO_ID, filename=name, revision=REVISION,
                                    cache_dir=cache_dir, local_files_only=local_files_only))
        verify_file(path, name)
        paths.append(path)
    if len({p.parent for p in paths}) != 1:
        raise RuntimeError("Pinned files were not placed in one snapshot directory")
    return paths[0].parent


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=f"Download and verify {REPO_ID} at revision {REVISION} (config and weights only).")
    parser.add_argument("--cache-dir", help="Hugging Face cache directory (default: HF_HOME cache)")
    parser.add_argument("--offline", action="store_true", help="use only already cached files")
    args = parser.parse_args(argv)
    print(download(args.cache_dir, args.offline))


if __name__ == "__main__":
    main()
