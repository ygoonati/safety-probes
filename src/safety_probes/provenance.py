"""Small, strict helpers for identities and immutable JSON artifacts.

Hashes identify the bytes or JSON values supplied; they do not certify review,
semantic validity, or scientific provenance on their own.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any


def _check_json_value(value: Any) -> None:
    """Avoid ambiguous keys, nonfinite numbers, and implicit string coercion."""
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Nonfinite numbers are not valid provenance JSON")
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_json_value(item)
        return
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Provenance JSON object keys must be strings")
        for item in value.values():
            _check_json_value(item)
        return
    raise TypeError(f"Unsupported provenance JSON value: {type(value).__name__}")


def canonical_hash(value: Any) -> str:
    """SHA-256 of sorted, compact, UTF-8 JSON, rejecting non-JSON values.

    Unicode is preserved, not normalized: two different prompt spellings remain
    different identities. Dictionary insertion order does not affect the hash.
    """
    _check_json_value(value)
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def prompt_sha256(text: str) -> str:
    """Hash exact prompt UTF-8 bytes, including whitespace and capitalization."""
    if not isinstance(text, str):
        raise TypeError("A prompt must be a string")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: str | os.PathLike[str]) -> str:
    """Hash exact file bytes without loading the whole file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(
    path: str | os.PathLike[str], value: Any, *, overwrite: bool = False,
) -> None:
    """Write UTF-8 JSON atomically; fail on an existing target by default.

    A same-directory temporary file is fsynced before publication. The default
    uses an exclusive hard-link operation, so a concurrent writer cannot be
    silently overwritten. ``overwrite=True`` explicitly permits replacement.
    """
    _check_json_value(value)
    payload = (json.dumps(
        value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False,
    ) + "\n").encode("utf-8")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=target.parent, prefix=f".{target.name}.",
            suffix=".tmp", delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temp_path, target)
        else:
            # link() is atomic and refuses both files and dangling symlinks.
            os.link(temp_path, target)
            temp_path.unlink()
        temp_path = None
        # Sync the directory where supported; visibility is already atomic.
        try:
            directory_fd = os.open(target.parent, os.O_RDONLY)
        except OSError:
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            except OSError:
                pass
            finally:
                os.close(directory_fd)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
