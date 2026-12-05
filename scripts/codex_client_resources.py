"""Stage the public, hash-pinned Codex adapter resources into Stark.app."""

from pathlib import Path
from typing import Never

from pi_client_resources import install_locked_client

FILES = (
    "LICENSE",
    "src/codex.mjs",
    "src/codex-catalog.mjs",
    "src/codex-connect.py",
    "src/codex-responses.mjs",
    "src/codex-server.mjs",
    "src/config.mjs",
    "src/guarded-fetch.mjs",
)
LOCK_PATH = (
    Path(__file__).resolve().parent.parent
    / "apps/menu-bar/Resources/CodexClient.lock.json"
)


class CodexClientResourceError(Exception):
    """A fixed, content-free resource packaging error."""


def _fail(reason: str) -> Never:
    raise CodexClientResourceError(f"codex_client_{reason}")


def install_codex_client(resources: Path, *, lockfile: Path = LOCK_PATH) -> dict:
    return install_locked_client(
        resources,
        directory="CodexClient",
        names=FILES,
        source=None,
        lockfile=lockfile,
        fail=_fail,
    )
