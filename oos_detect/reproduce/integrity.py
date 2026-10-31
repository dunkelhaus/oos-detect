"""Hash exact file bytes without importing model or serialization code."""

import hashlib
from pathlib import Path


def file_sha256(path: str | Path) -> str:
    """Read a binary file and return its SHA-256 digest as hexadecimal text."""
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()
