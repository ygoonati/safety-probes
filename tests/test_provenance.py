import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

from safety_probes.provenance import (
    canonical_hash, file_sha256, prompt_sha256, write_json_atomic,
)


class ProvenanceTests(unittest.TestCase):
    def test_canonical_hash_is_order_invariant_but_content_sensitive(self):
        first = {"b": [1, "é", True], "a": {"x": None}}
        second = {"a": {"x": None}, "b": [1, "é", True]}
        encoded = '{"a":{"x":null},"b":[1,"é",true]}'.encode("utf-8")
        self.assertEqual(canonical_hash(first), hashlib.sha256(encoded).hexdigest())
        self.assertEqual(canonical_hash(first), canonical_hash(second))
        second["b"][0] = 2
        self.assertNotEqual(canonical_hash(first), canonical_hash(second))

    def test_nonfinite_and_ambiguous_values_are_rejected(self):
        for value in (float("nan"), float("inf"), {"nested": [float("-inf")]}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                canonical_hash(value)
        for value in ({1: "not a JSON string key"}, {"unsupported": {1, 2}}):
            with self.subTest(value=value), self.assertRaises(TypeError):
                canonical_hash(value)

    def test_prompt_hash_is_exact_not_matching_normalized(self):
        self.assertEqual(prompt_sha256("é\n"), hashlib.sha256("é\n".encode()).hexdigest())
        self.assertNotEqual(prompt_sha256("Term"), prompt_sha256("term"))
        self.assertNotEqual(prompt_sha256("term"), prompt_sha256("term "))
        self.assertNotEqual(prompt_sha256("é"), prompt_sha256("e\u0301"))
        with self.assertRaises(TypeError):
            prompt_sha256(None)

    def test_file_hash_reads_exact_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bytes.bin"
            data = b"\x00\xff\r\n" * 400000
            path.write_bytes(data)
            self.assertEqual(file_sha256(path), hashlib.sha256(data).hexdigest())

    def test_atomic_json_refuses_overwrite_without_corrupting_target(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "new" / "manifest.json"
            value = {"status": "NOT_RUN", "text": "é"}
            write_json_atomic(path, value)
            initial = path.read_bytes()
            self.assertEqual(json.loads(initial), value)
            with self.assertRaises(FileExistsError):
                write_json_atomic(path, {"status": "different"})
            self.assertEqual(path.read_bytes(), initial)
            self.assertEqual([item.name for item in path.parent.iterdir()], ["manifest.json"])
            write_json_atomic(path, {"status": "replacement"}, overwrite=True)
            self.assertEqual(json.loads(path.read_text()), {"status": "replacement"})

    def test_invalid_json_does_not_replace_a_good_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            write_json_atomic(path, {"valid": True})
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                write_json_atomic(path, {"score": float("nan")}, overwrite=True)
            self.assertEqual(path.read_bytes(), before)

    def test_concurrent_create_has_exactly_one_winner(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"

            def create(index):
                try:
                    write_json_atomic(path, {"writer": index})
                except FileExistsError:
                    return "exists"
                return index

            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(create, range(4)))
            winners = [item for item in results if item != "exists"]
            self.assertEqual(len(winners), 1)
            self.assertEqual(json.loads(path.read_text())["writer"], winners[0])
            self.assertEqual([item.name for item in Path(directory).iterdir()], ["manifest.json"])

    def test_no_overwrite_refuses_a_dangling_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            target = Path(directory) / "missing.json"
            path.symlink_to(target)
            with self.assertRaises(FileExistsError):
                write_json_atomic(path, {"value": 1})
            self.assertTrue(path.is_symlink())
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
