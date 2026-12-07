"""Distribution checks use tiny files, without scientific execution."""

import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from scripts.verify_reproduction_bundle import sha256, verify_bundle


class ReproductionBundleTests(unittest.TestCase):
    def bundle(self, directory, corrupt_payload=False, unsafe=False):
        path = directory / "bundle.tar.gz"
        payload = b"sealed-input"
        name = "rootfs/input.json" if not unsafe else "../outside.json"
        import hashlib

        manifest = dict(sha256={name: hashlib.sha256(payload).hexdigest()})
        files = {
            "BUNDLE-MANIFEST.json": json.dumps(manifest).encode(),
            "Dockerfile": b"FROM ubuntu:22.04\n",
            "README.txt": b"fresh directory required",
            name: b"changed" if corrupt_payload else payload,
        }
        with tarfile.open(path, "w:gz") as archive:
            for name, value in files.items():
                member = tarfile.TarInfo(name)
                member.size = len(value)
                member.mode = 0o644
                archive.addfile(member, io.BytesIO(value))
        return path

    def test_roundtrip_and_existing_output_protection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = self.bundle(root)
            output = root / "new"
            receipt = verify_bundle(archive, sha256(archive), output)
            self.assertEqual(receipt["checked_payload_files"], 1)
            self.assertEqual((output / "rootfs/input.json").read_bytes(), b"sealed-input")
            with self.assertRaises(FileExistsError):
                verify_bundle(archive, sha256(archive), output)

    def test_archive_digest_mismatch_prevents_extraction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = self.bundle(root)
            with self.assertRaisesRegex(ValueError, "Archive SHA256 mismatch"):
                verify_bundle(archive, "0" * 64, root / "new")
            self.assertFalse((root / "new").exists())

    def test_payload_digest_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = self.bundle(Path(temporary), corrupt_payload=True)
            with self.assertRaisesRegex(ValueError, "Payload SHA256 mismatch"):
                verify_bundle(archive, sha256(archive))

    def test_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = self.bundle(Path(temporary), unsafe=True)
            with self.assertRaisesRegex(ValueError, "Invalid archive member"):
                verify_bundle(archive, sha256(archive))


if __name__ == "__main__":
    unittest.main()
