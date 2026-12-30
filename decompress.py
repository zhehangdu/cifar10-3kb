"""Restore both classifier scripts using only the Python standard library."""
import lzma
from pathlib import Path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    out = root / "restored"
    out.mkdir(exist_ok=True)
    filters = [dict(id=lzma.FILTER_LZMA1, dict_size=4096, lc=0, lp=0, pb=0)]
    for name in ("classifier.py", "classifier_small.py"):
        data = (root / (name + ".compressed")).read_bytes()
        source = lzma.decompress(data, format=lzma.FORMAT_RAW, filters=filters)
        (out / name).write_bytes(source)
        print(f"restored/{name}  {len(source)} bytes")
