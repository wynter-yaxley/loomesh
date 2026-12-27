"""Content identity for source files and derived artifacts."""

import hashlib
from pathlib import Path


def digest(path: Path | str) -> str:
    checksum = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            checksum.update(data)
    return checksum.hexdigest()
