"""Compile the Codex connection controller and exercise injected side effects."""

from __future__ import annotations

import platform
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@unittest.skipUnless(platform.system() == "Darwin", "macOS Swift checks")
class CodexConnectionTests(unittest.TestCase):
    def test_setup_fences_model_changes_and_opens_only_after_success(self):
        with tempfile.TemporaryDirectory(prefix="stark-codex-controller-") as temporary:
            root = Path(temporary)
            executable = root / "controller-checks"
            sources = ROOT / "apps/menu-bar"
            compiled = subprocess.run(
                [
                    "xcrun",
                    "swiftc",
                    "-parse-as-library",
                    "-module-cache-path",
                    str(root / "ModuleCache"),
                    "-target",
                    "arm64-apple-macosx26.4",
                    str(sources / "Sources/CodexConnectionController.swift"),
                    str(sources / "Tests/CodexConnectionTests.swift"),
                    "-o",
                    str(executable),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(
                compiled.returncode, 0, "codex_controller_compilation_failed"
            )
            checked = subprocess.run(
                [str(executable)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=20,
                check=False,
            )
            diagnostic = checked.stderr.decode("utf-8", errors="replace").strip()
            self.assertEqual(
                checked.returncode,
                0,
                diagnostic
                if diagnostic.startswith("codex_connection_check_failed_")
                else "codex_controller_check_failed",
            )


if __name__ == "__main__":
    unittest.main()
