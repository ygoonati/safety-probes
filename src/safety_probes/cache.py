"""Immutable selected-vector caches with identity, order, and digest validation.

``run.npz`` is accompanied by ``run.npz.json``. Both files are required. Hashes
detect accidental changes; they are not signatures or protection from a person
who can edit this code or rewrite both files. Test loading is denied by default.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile


SCHEMA_VERSION = 1
SPLITS = {"pilot", "train", "dev", "test"}


def sidecar_path(path):
    """The stable sidecar convention preserves the entire ``.npz`` suffix."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("cache path must end in .npz")
    return Path(str(path) + ".json")


def _identity(identity):
    from .provenance import canonical_hash

    if not isinstance(identity, dict) or not isinstance(identity.get("split"), str) or identity["split"] not in SPLITS:
        raise ValueError("cache identity requires one split: pilot, train, dev, or test")
    return canonical_hash(identity)


def _names(values, name):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be an ordered sequence")
    values = list(values)
    if not values or any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"{name} must contain nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must be unique")
    return values


def _arrays(vectors, row_ids, representations, token_lengths, *, cast):
    import numpy as np

    row_ids = _names(row_ids, "row_ids")
    representations = _names(representations, "representations")
    vectors = np.asarray(vectors)
    if vectors.ndim != 3 or vectors.shape[:2] != (len(row_ids), len(representations)) or vectors.shape[2] < 1:
        raise ValueError("vectors must have shape [ordered rows, ordered representations, hidden size]")
    if vectors.dtype.kind != "f" or not np.isfinite(vectors).all():
        raise ValueError("vectors must be finite real floating-point values")
    if cast:
        with np.errstate(over="ignore", invalid="ignore"):
            vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.dtype != np.dtype("float32") or not np.isfinite(vectors).all():
        raise ValueError("vectors must be finite in storage dtype float32")
    if token_lengths is not None:
        token_lengths = np.asarray(token_lengths)
        if token_lengths.shape != (len(row_ids),) or token_lengths.dtype.kind not in "iu" or (token_lengths <= 0).any():
            raise ValueError("token_lengths must be positive integers aligned to rows")
        if (token_lengths > np.iinfo(np.int64).max).any():
            raise ValueError("token_lengths exceed int64")
        token_lengths = token_lengths.astype(np.int64)
    return vectors, row_ids, representations, token_lengths


def _audit(boundary_audit, row_ids):
    if boundary_audit is None:
        return
    if not isinstance(boundary_audit, list) or len(boundary_audit) != len(row_ids):
        raise ValueError("boundary_audit must be a list aligned to every row")
    for row_id, entry in zip(row_ids, boundary_audit):
        if not isinstance(entry, dict):
            raise ValueError("boundary_audit entries must be objects")
        if "row_id" in entry and entry["row_id"] != row_id:
            raise ValueError("boundary_audit row order differs from vector row order")


def save_cache(path, vectors, row_ids, representations, identity, *,
               token_lengths=None, boundary_audit=None):
    """Write a new NPZ and JSON sidecar; refuse any existing output component.

    Only selected float32 vectors, Unicode ID arrays, and optional integer token
    lengths enter NPZ. The sidecar stores boundary audits and exact identities.
    Atomic no-clobber links publish the files. A crash between the two links can
    leave an incomplete artifact, which load_cache rejects rather than repairs.
    """
    import numpy as np
    from .provenance import canonical_hash, file_sha256

    path = Path(path)
    metadata_path = sidecar_path(path)
    identity_hash = _identity(identity)
    vectors, row_ids, representations, token_lengths = _arrays(
        vectors, row_ids, representations, token_lengths, cast=True
    )
    _audit(boundary_audit, row_ids)
    # Validate all JSON values before creating even a temporary data file.
    canonical_hash(boundary_audit)
    for target in (path, metadata_path):
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"refusing to overwrite cache component: {target}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_paths = []
    published_data = published_metadata = False
    try:
        with tempfile.NamedTemporaryFile(mode="w+b", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False) as temporary:
            temporary_paths.append(Path(temporary.name))
            arrays = {
                "vectors": vectors,
                "row_ids": np.asarray(row_ids, dtype=np.str_),
                "representations": np.asarray(representations, dtype=np.str_),
            }
            if token_lengths is not None:
                arrays["token_lengths"] = token_lengths
            np.savez_compressed(temporary, **arrays)
            temporary.flush()
            os.fsync(temporary.fileno())
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "npz_sha256": file_sha256(temporary_paths[0]),
            "identity": identity,
            "identity_sha256": identity_hash,
            "shape": list(vectors.shape),
            "storage_dtype": "float32",
            "row_ids": row_ids,
            "representations": representations,
            "has_token_lengths": token_lengths is not None,
            "boundary_audit": boundary_audit,
        }
        metadata["metadata_sha256"] = canonical_hash(metadata)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix=f".{metadata_path.name}.", suffix=".tmp", dir=path.parent, delete=False) as temporary:
            temporary_paths.append(Path(temporary.name))
            json.dump(metadata, temporary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.link(temporary_paths[0], path)
        published_data = True
        os.link(temporary_paths[1], metadata_path)
        published_metadata = True
    finally:
        # If this process published only half a pair, remove its own data link.
        # An abrupt process/host crash can still leave a half pair; fail closed.
        if published_data and not published_metadata:
            path.unlink(missing_ok=True)
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)


def load_cache(path, *, expected_identity=None, allow_test=False):
    """Validate the entire cache and preserve its explicit row/readout ordering.

    expected_identity is an EXACT identity, not a subset match. Pass allow_test
    only after the caller verifies the frozen analysis record. By default a test
    cache is rejected before its NPZ vectors are opened.
    """
    import numpy as np
    from .provenance import canonical_hash, file_sha256

    path = Path(path)
    metadata_path = sidecar_path(path)
    if not path.is_file() or not metadata_path.is_file():
        raise ValueError("cache requires both an NPZ file and its .npz.json sidecar")
    with metadata_path.open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    if not isinstance(metadata, dict):
        raise ValueError("cache sidecar must be a JSON object")
    recorded_hash = metadata.get("metadata_sha256")
    payload = {key: value for key, value in metadata.items() if key != "metadata_sha256"}
    if recorded_hash != canonical_hash(payload):
        raise ValueError("cache metadata digest mismatch")
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported cache schema version")
    identity_hash = _identity(metadata.get("identity"))
    if metadata.get("identity_sha256") != identity_hash:
        raise ValueError("cache identity digest mismatch")
    if metadata["identity"]["split"] == "test" and allow_test is not True:
        raise PermissionError("test vectors require explicit access after analysis freeze")
    if expected_identity is not None and _identity(expected_identity) != identity_hash:
        raise ValueError("cache identity does not match the exact expected identity")
    if file_sha256(path) != metadata.get("npz_sha256"):
        raise ValueError("cache NPZ digest mismatch")

    try:
        with np.load(path, allow_pickle=False) as archive:
            required = {"vectors", "row_ids", "representations"}
            if metadata.get("has_token_lengths") is True:
                required.add("token_lengths")
            elif metadata.get("has_token_lengths") is not False:
                raise ValueError("malformed token-length presence flag")
            if set(archive.files) != required:
                raise ValueError("cache NPZ members differ from the declared schema")
            for key in ("row_ids", "representations"):
                if archive[key].ndim != 1 or archive[key].dtype.kind != "U":
                    raise ValueError(f"{key} must be a one-dimensional Unicode array")
            vectors, row_ids, representations, token_lengths = _arrays(
                archive["vectors"],
                archive["row_ids"].tolist(),
                archive["representations"].tolist(),
                archive["token_lengths"] if "token_lengths" in required else None,
                cast=False,
            )
    except (OSError, EOFError) as exc:
        raise ValueError("cache NPZ cannot be read") from exc
    if row_ids != metadata.get("row_ids") or representations != metadata.get("representations"):
        raise ValueError("cache row/readout order differs between NPZ and metadata")
    if list(vectors.shape) != metadata.get("shape") or metadata.get("storage_dtype") != "float32":
        raise ValueError("cache shape/dtype differs from metadata")
    _audit(metadata.get("boundary_audit"), row_ids)
    return {
        "vectors": vectors,
        "row_ids": row_ids,
        "representations": representations,
        "token_lengths": token_lengths,
        "boundary_audit": metadata.get("boundary_audit"),
        "identity": metadata["identity"],
        "metadata": metadata,
    }
