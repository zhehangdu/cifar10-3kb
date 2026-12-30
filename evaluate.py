"""Evaluate a classifier script on the official CIFAR-10 binary batches."""
import argparse
import hashlib
from pathlib import Path
import runpy
import shutil
import tarfile
import tempfile
import urllib.request

import numpy as np
import torch

URL = "https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz"
SHA256 = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"


def verify(path):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA256:
            raise ValueError(f"CIFAR-10 checksum mismatch for {path}")


def prepare(path):
    if path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        download = Path(tmp) / "cifar.tgz"
        with urllib.request.urlopen(URL, timeout=120) as src, download.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        verify(download)
        download.replace(path)


@torch.no_grad()
def predict(images, classify=None):
    """Apply the single-image classifier to a batch in input order."""
    if classify is None:
        from classifier import f as classify
    out = []
    for start in range(0, len(images), 128):
        batch = images[start:start + 128].copy()
        p = np.asarray([classify(image) for image in batch])
        if p.shape != (len(batch),) or p.dtype.kind not in "iu" or p.min() < 0 or p.max() > 9:
            raise ValueError("Expected one class ID from 0 to 9 per image")
        out.append(p)
    return np.concatenate(out)


def evaluate(archive, split, classify=None):
    names = [f"data_batch_{i}" for i in range(1, 6)] if split == "train" else ["test_batch"]
    correct = total = 0
    for name in names:
        with archive.extractfile(f"cifar-10-batches-bin/{name}.bin") as file:
            rows = np.frombuffer(file.read(), np.uint8).reshape(10000, 3073)
        images = rows[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        correct += int((predict(images, classify) == rows[:, 0]).sum())
        total += len(rows)
    print(f"{split}  {correct}/{total}  {correct / total:.2%}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classifier", nargs="?", type=Path, default=Path(__file__).with_name("classifier.py"),
                        help="Python file defining f(image) (default: classifier.py)")
    parser.add_argument("--split", choices=["train", "test", "both"], default="both")
    parser.add_argument("--archive", type=Path, default=Path.home() / ".cache" / "cifar-10-binary.tar.gz")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if not args.classifier.is_file():
        parser.error(f"File not found: {args.classifier}")
    classify = runpy.run_path(str(args.classifier)).get("f")
    if not callable(classify):
        parser.error(f"{args.classifier} must define f(image)")
    print(args.classifier.name, args.classifier.stat().st_size, "bytes", flush=True)
    prepare(args.archive)
    with tarfile.open(args.archive, "r:gz") as archive:
        for split in (["train", "test"] if args.split == "both" else [args.split]):
            evaluate(archive, split, classify)
