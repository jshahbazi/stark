"""Check that the Codex package stages only its pinned public resources."""

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codex_client_resources as codex_resources


class CodexClientResourceTests(unittest.TestCase):
    def test_copies_exact_bytes_and_reports_the_committed_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            resources = Path(temporary)
            record = codex_resources.install_codex_client(resources)
            lock_bytes = codex_resources.LOCK_PATH.read_bytes()
            lock = json.loads(lock_bytes)
            self.assertEqual(record["revision"], lock["revision"])
            self.assertEqual(
                record["lock_sha256"], hashlib.sha256(lock_bytes).hexdigest()
            )
            self.assertEqual(
                record["resources_sha256"],
                {
                    f"CodexClient/{name}": digest
                    for name, digest in lock["files_sha256"].items()
                },
            )
            files = {
                path.relative_to(resources).as_posix(): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in (resources / "CodexClient").rglob("*")
                if path.is_file()
            }
            self.assertEqual(files, record["resources_sha256"])

    def test_rejects_a_changed_setup_script_before_staging(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            producer = root / "input"
            producer.mkdir()
            resources = root / "Resources"
            resources.mkdir()
            lock = producer / codex_resources.LOCK_PATH.name
            shutil.copyfile(codex_resources.LOCK_PATH, lock)
            snapshot = producer / "CodexClient"
            shutil.copytree(codex_resources.LOCK_PATH.parent / "CodexClient", snapshot)
            script = snapshot / "src/codex-connect.py"
            script.write_bytes(script.read_bytes() + b"\n# altered bytes\n")

            with self.assertRaisesRegex(
                codex_resources.CodexClientResourceError, "^codex_client_hash_mismatch$"
            ):
                codex_resources.install_codex_client(resources, lockfile=lock)
            self.assertFalse((resources / "CodexClient").exists())


if __name__ == "__main__":
    unittest.main()
