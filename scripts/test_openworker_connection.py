"""Native OpenWorker connection checks using temporary profiles and injected Keychain storage."""

import platform
import subprocess
import tempfile
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "apps/menu-bar"


@unittest.skipUnless(platform.system() == "Darwin", "macOS desktop connection")
class OpenWorkerTests(unittest.TestCase):
    def compile(self, root, name, sources):
        binary = Path(root) / name
        subprocess.run(
            [
                "xcrun",
                "swiftc",
                "-parse-as-library",
                "-target",
                "arm64-apple-macosx26.4",
                *(APP / "Sources" / source for source in sources),
                APP / "Tests" / (name + ".swift"),
                "-o",
                binary,
            ],
            check=True,
            timeout=120,
        )
        return binary

    def test_profile(self):
        with tempfile.TemporaryDirectory() as root:
            binary = self.compile(
                root,
                "OpenWorkerProfileTests",
                ["APICredentialStore.swift", "OpenWorkerProfile.swift"],
            )
            for scenario in (
                "install",
                "reconnect",
                "remove",
                "wrong-owner",
                "wrong-token",
                "foreign-replacement",
                "foreign-profile",
                "malformed",
                "engine-busy",
                "invalid-endpoint",
            ):
                with self.subTest(scenario=scenario):
                    subprocess.run([binary, scenario], check=True, timeout=15)

    def test_pair_restore_and_disconnect(self):
        with tempfile.TemporaryDirectory() as root:
            binary = self.compile(
                root,
                "OpenWorkerConnectionTests",
                [
                    "APICredentialStore.swift",
                    "DesktopConnectionApproval.swift",
                    "DesktopClientPeer.swift",
                    "OpenWorkerProfile.swift",
                    "OpenWorkerConnectionController.swift",
                ],
            )
            subprocess.run([binary], check=True, timeout=90)


if __name__ == "__main__":
    unittest.main()
