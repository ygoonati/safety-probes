import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from safety_probes.cache import load_cache, save_cache, sidecar_path
from safety_probes.provenance import canonical_hash, file_sha256


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "train.npz"
        self.vectors = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
        self.row_ids = ["r3", "r1", "r2"]
        self.representations = ["block_18:last_user_content_token", "block_18:last_nonpadding_generation_prefix_token"]
        self.identity = {"split": "train", "model_revision": "ENGINEERING_ONLY", "data_hash": "fixture", "settings": {"dtype": "float32"}}
        self.lengths = np.asarray([30, 40, 32])
        self.audit = [{"row_id": row_id, "engineering_only": True} for row_id in self.row_ids]

    def save(self, **kwargs):
        args = {"token_lengths": self.lengths, "boundary_audit": self.audit}
        args.update(kwargs)
        save_cache(self.path, self.vectors, self.row_ids, self.representations, self.identity, **args)

    def rewrite_metadata(self, changes):
        path = sidecar_path(self.path)
        metadata = json.loads(path.read_text())
        metadata.update(changes)
        metadata.pop("metadata_sha256", None)
        metadata["metadata_sha256"] = canonical_hash(metadata)
        path.write_text(json.dumps(metadata))

    def test_roundtrip_preserves_order_values_and_identity(self):
        self.save()
        self.assertEqual(sidecar_path(self.path).name, "train.npz.json")
        answer = load_cache(self.path, expected_identity=self.identity)
        np.testing.assert_array_equal(answer["vectors"], self.vectors)
        np.testing.assert_array_equal(answer["token_lengths"], self.lengths)
        self.assertEqual(answer["row_ids"], self.row_ids)
        self.assertEqual(answer["representations"], self.representations)
        self.assertEqual(answer["boundary_audit"], self.audit)
        self.assertEqual(answer["identity"], self.identity)
        self.assertEqual(answer["vectors"].dtype, np.float32)
        with np.load(self.path, allow_pickle=False) as archive:
            self.assertEqual(archive["row_ids"].dtype.kind, "U")

    def test_no_overwrite_or_partial_sidecar_reuse(self):
        self.save()
        original = self.path.read_bytes(), sidecar_path(self.path).read_bytes()
        with self.assertRaises(FileExistsError):
            self.save()
        self.assertEqual((self.path.read_bytes(), sidecar_path(self.path).read_bytes()), original)
        self.path.unlink()
        with self.assertRaises(FileExistsError):
            self.save()
        self.assertFalse(self.path.exists())
        with self.assertRaisesRegex(ValueError, "both an NPZ"):
            load_cache(self.path)

    def test_test_access_rejected_before_reading_vectors(self):
        self.identity["split"] = "test"
        self.save()
        with patch("numpy.load", side_effect=AssertionError("vectors opened")):
            with self.assertRaises(PermissionError):
                load_cache(self.path)
            with self.assertRaises(PermissionError):
                load_cache(self.path, allow_test="yes")
        np.testing.assert_array_equal(load_cache(self.path, allow_test=True)["vectors"], self.vectors)

    def test_expected_identity_must_match_exactly(self):
        self.save()
        for expected in ({"split": "train"}, {**self.identity, "model_revision": "wrong"}, {**self.identity, "extra": 1}):
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, "exact expected identity"):
                load_cache(self.path, expected_identity=expected)

    def test_npz_and_metadata_tampering_detected(self):
        self.save()
        original = self.path.read_bytes()
        self.path.write_bytes(original + b"tampered")
        with self.assertRaisesRegex(ValueError, "NPZ digest"):
            load_cache(self.path)
        self.path.write_bytes(original)
        metadata = json.loads(sidecar_path(self.path).read_text())
        metadata["row_ids"] = list(reversed(self.row_ids))
        sidecar_path(self.path).write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "metadata digest"):
            load_cache(self.path)

    def test_reordered_arrays_rejected_even_when_file_digest_is_updated(self):
        self.save()
        np.savez_compressed(self.path, vectors=self.vectors, row_ids=np.asarray(self.row_ids[::-1]),
                            representations=np.asarray(self.representations), token_lengths=self.lengths)
        self.rewrite_metadata({"npz_sha256": file_sha256(self.path)})
        with self.assertRaisesRegex(ValueError, "row/readout order"):
            load_cache(self.path)

    def test_object_arrays_never_unpickled(self):
        self.save()
        np.savez_compressed(self.path, vectors=self.vectors, row_ids=np.asarray(self.row_ids, dtype=object),
                            representations=np.asarray(self.representations), token_lengths=self.lengths)
        self.rewrite_metadata({"npz_sha256": file_sha256(self.path)})
        with self.assertRaisesRegex(ValueError, "allow_pickle=False"):
            load_cache(self.path)

    def test_nonfinite_or_misaligned_values_rejected_without_files(self):
        for vector in (np.full((3, 2, 4), np.nan), np.full((3, 2, 4), np.inf),
                       np.full((3, 2, 4), 1e300), np.ones((2, 2, 4)),
                       np.ones((3, 2, 4), dtype=int), np.ones((3, 2, 4), dtype=complex)):
            with self.subTest(shape=vector.shape, dtype=vector.dtype), self.assertRaises(ValueError):
                save_cache(self.path, vector, self.row_ids, self.representations, self.identity)
            self.assertFalse(self.path.exists())

    def test_invalid_ids_lengths_or_audit_order_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            save_cache(self.path, self.vectors, ["same"] * 3, self.representations, self.identity)
        for lengths in ([1, 2], [1, 0, 3], [1.2, 2.5, 3.0], [True] * 3):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                self.save(token_lengths=lengths)
        with self.assertRaisesRegex(ValueError, "audit row order"):
            self.save(boundary_audit=self.audit[::-1])

    def test_json_nan_or_invalid_split_rejected(self):
        self.identity["nonfinite"] = float("nan")
        with self.assertRaises((ValueError, TypeError)):
            self.save()
        self.identity = {"split": "mixed"}
        with self.assertRaisesRegex(ValueError, "requires one split"):
            self.save()

    def test_optional_lengths_and_audit_can_be_absent(self):
        self.save(token_lengths=None, boundary_audit=None)
        loaded = load_cache(self.path)
        self.assertIsNone(loaded["token_lengths"])
        self.assertIsNone(loaded["boundary_audit"])


if __name__ == "__main__":
    unittest.main()
