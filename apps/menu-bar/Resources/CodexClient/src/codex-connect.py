"""Configure the local Responses adapter after a user requests Codex setup."""

import argparse
import copy
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import plistlib
import re
import secrets
import shlex
import stat
import subprocess
import tempfile
import time
import tomllib
from urllib.parse import urlsplit


PROVIDER = "stark-local"
LABEL = "local.stark.codex-adapter"
CLIENT_SERVICE = "stark-codex-adapter"
STARK_SERVICE = "com.starkengine.menubar.local-api"
ADAPTER_PORT = 17891
ADAPTER_URL = f"http://127.0.0.1:{ADAPTER_PORT}/v1"
KEYCHAIN = "/usr/bin/security"
LAUNCHCTL = "/bin/launchctl"
MODULES = ("codex.mjs", "codex-catalog.mjs", "codex-responses.mjs", "codex-server.mjs", "config.mjs", "guarded-fetch.mjs")
FILE_LIMIT = 256 * 1024
LOCAL_TOOLS_DESCRIPTION = "The model running in Stark on this Mac, with Codex shell tools."
RECEIPT_OWNER = "com.starkengine.codex-adapter/v1"
# The manual Codex pilot at c1cc2b3 has no receipt. Recognize only its exact
# source closure when moving an existing installation to scoped local tools.
MANUAL_PILOT_HASHES = {
    "codex.mjs": "02a8745fa1dbe73da47a24e8d89e18cf43d4883961f5fce45dfab3ac3ee5c8d7",
    "codex-catalog.mjs": "bd8bd5eff8c6e41c042ccb801684598a6ac3d9a57500121a0de9e0890f4d452e",
    "codex-responses.mjs": "cee657c9ac0eb9793a5cbd655d82be20f61bcc72a1847378ed148fae3b15d318",
    "codex-server.mjs": "c957aab3c986f4727ec3cc2ccd3597befe64b4df6971e104d38c280cc99cac12",
    "config.mjs": "8bff1eff3f1a3d971a83b33e8e300eec543e33be6f14a8e76cc7959595e418c7",
    "guarded-fetch.mjs": "4e9880e4cb847deeff262d53093eb2afa267f77319a08f1088e3f55e82077802",
}

PROVIDER_FIELDS = {
    "name": "Stark local",
    "base_url": ADAPTER_URL,
    "wire_api": "responses",
    "model_catalog_url": ADAPTER_URL + "/models",
    "supports_websockets": False,
    "request_max_retries": 0,
    "stream_max_retries": 0,
    "capabilities": {"remote_compaction": "unsupported"},
    "auth": {
        "command": KEYCHAIN,
        "args": ["find-generic-password", "-s", CLIENT_SERVICE, "-a", "local", "-w"],
        "timeout_ms": 30000,
    },
}


class SetupError(Exception):
    """A fixed error code safe to return to Stark."""


def require(condition, code):
    if not condition:
        raise SetupError(code)


def run(argv, **kwargs):
    return subprocess.run(argv, capture_output=True, timeout=8, **kwargs)


def loopback(value):
    require(re.fullmatch(r"http://(?:127\.0\.0\.1|\[::1\]):[0-9]{1,5}/v1/?", value), "invalid_request")
    url = urlsplit(value)
    require(0 < int(url.netloc.rsplit(":", 1)[1]) <= 65535, "invalid_request")
    require(url.port != ADAPTER_PORT or url.hostname != "127.0.0.1", "invalid_request")
    return value.rstrip("/")


def keychain_result(service, account):
    return run([KEYCHAIN, "find-generic-password", "-s", service, "-a", account, "-w"])


def keychain_token(result):
    value = result.stdout.strip()
    require(result.returncode == 0 and re.fullmatch(rb"[!-~]{16,4096}", value), "credential_unavailable")
    return value.decode("ascii")


def adapter_key():
    item = keychain_result(CLIENT_SERVICE, "local")
    if item.returncode == 0:
        return keychain_token(item), False
    # Check existence separately so an inaccessible item is never replaced.
    metadata = run([KEYCHAIN, "find-generic-password", "-s", CLIENT_SERVICE, "-a", "local"])
    require(metadata.returncode == 44, "credential_unavailable")
    key = secrets.token_hex(32)
    # The Keychain command reader receives the random key on private stdin.
    # This command allows only /usr/bin/security to retrieve the item.
    command = f"add-generic-password -a local -s {CLIENT_SERVICE} -T {KEYCHAIN} -w {key}\n"
    run([KEYCHAIN, "-i"], input=command.encode())
    require(keychain_token(keychain_result(CLIENT_SERVICE, "local")) == key, "credential_unavailable")
    return key, True


def authenticated_json(url, key):
    resolved = urlsplit(url)
    connection = http.client.HTTPConnection(resolved.hostname, resolved.port, timeout=1.5)
    try:
        connection.request("GET", resolved.path, headers={"Authorization": "Bearer " + key, "Accept": "application/json"})
        result = connection.getresponse()
        if result.status != 200 or result.headers.get_content_type() != "application/json":
            return None
        body = result.read(FILE_LIMIT + 1)
        if len(body) > FILE_LIMIT:
            return None
        value = json.loads(body)
        return value if isinstance(value, dict) else None
    except (OSError, ValueError, http.client.HTTPException):
        return None
    finally:
        connection.close()


def has_model(document, items_key, id_key, model):
    if not isinstance(document, dict):
        return False
    models = document.get(items_key)
    return (
        isinstance(models, list) and len(models) == 1 and isinstance(models[0], dict)
        and models[0].get(id_key) == model
    )


def catalog_ready(model, key):
    catalog = authenticated_json(ADAPTER_URL + "/models", key)
    return (has_model(catalog, "models", "slug", model)
            and catalog["models"][0].get("description") == LOCAL_TOOLS_DESCRIPTION)


def wait_for_catalog(model, key):
    deadline = time.monotonic() + 7
    while time.monotonic() < deadline:
        if catalog_ready(model, key):
            return
        time.sleep(0.2)
    raise SetupError("adapter_unavailable")


def provider_toml():
    lines = []
    for suffix, values in (
        ("", {key: value for key, value in PROVIDER_FIELDS.items() if not isinstance(value, dict)}),
        (".capabilities", PROVIDER_FIELDS["capabilities"]),
        (".auth", PROVIDER_FIELDS["auth"]),
    ):
        lines.append(f"\n[model_providers.{PROVIDER}{suffix}]\n")
        lines.extend(f"{key} = {json.dumps(value)}\n" for key, value in values.items())
    return "".join(lines)


def parsed_config(data):
    try:
        return tomllib.loads(data.decode("utf-8"))
    except (ValueError, UnicodeError) as error:
        raise SetupError("configuration_conflict") from error


def active_config(before, model):
    prior = parsed_config(before)
    providers = prior.get("model_providers", {})
    require(isinstance(providers, dict) and "model_catalog_json" not in prior, "configuration_conflict")
    require(PROVIDER not in providers or providers[PROVIDER] == PROVIDER_FIELDS, "configuration_conflict")
    expected = copy.deepcopy(prior)
    expected.setdefault("model_providers", {})[PROVIDER] = PROVIDER_FIELDS
    text = before.decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    new_keys = []
    for key, value in (("model_provider", PROVIDER), ("model", model)):
        expected[key] = value
        assignment = json.dumps(value, ensure_ascii=False)
        if key not in prior:
            new_keys.append(f"{key} = {assignment}{newline}")
        elif prior[key] != value:
            # Preserve the existing assignment's spacing and inline comment.
            # A semantic comparison below rejects ambiguous TOML layouts.
            pattern = re.compile(
                r"(?m)^([ \t]*(?:" + key + r'|"' + key + r'"|\'' + key + r"')[ \t]*=[ \t]*)"
                r"""(?:"(?:[^"\\\r\n]|\\.)*"|'[^'\r\n]*')([ \t]*(?:#[^\r\n]*)?)(?=\r?$)"""
            )
            text, changed = pattern.subn(lambda match: match[1] + assignment + match[2], text, count=1)
            require(changed == 1, "configuration_conflict")
    text = "".join(new_keys) + text
    if PROVIDER not in providers:
        text += newline + provider_toml().replace("\n", newline)
    after = text.encode("utf-8")
    require(len(after) <= FILE_LIMIT and parsed_config(after) == expected, "configuration_conflict")
    return after


def bounded_file(path, owner, code, *, optional=False):
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        if optional:
            return None
        raise SetupError(code) from None
    except OSError as error:
        raise SetupError(code) from error
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid in owner
                and not (info.st_mode & 0o022) and info.st_size <= FILE_LIMIT, code)
        data = stream.read(FILE_LIMIT + 1)
        require(len(data) <= FILE_LIMIT, code)
        return data


def owned_directory(path, uid, *, private=False):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == uid
            and not (info.st_mode & (0o077 if private else 0o022)), "setup_failed")


def create_file(path, data, mode):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode), "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def replace_file(path, previous, data, uid, code, *, mode=0o600):
    descriptor, staging = tempfile.mkstemp(prefix=".stark-codex-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            os.fchmod(stream.fileno(), mode)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        require(bounded_file(path, {uid}, code, optional=True) == previous, code)
        if previous is None:
            os.link(staging, path)
        else:
            os.replace(staging, path)
    finally:
        Path(staging).unlink(missing_ok=True)


def launch_script(node, entry, base_url, model, service, *, local_tools=True):
    upstream = shlex.join([KEYCHAIN, "find-generic-password", "-s", service, "-a", "bearer-key-v1", "-w"])
    client = shlex.join([KEYCHAIN, "find-generic-password", "-s", CLIENT_SERVICE, "-a", "local", "-w"])
    argv = [str(node), str(entry), "--base-url", base_url, "--model", model, "--port", str(ADAPTER_PORT)]
    if local_tools:
        argv.append("--local-tools")
    launch = shlex.join(argv)
    return (
        "#!/bin/sh\n"
        f"STARK_API_KEY=$({upstream}) || exit 1\n"
        f"STARK_CODEX_KEY=$({client}) || exit 1\n"
        "export STARK_API_KEY STARK_CODEX_KEY\n"
        f"exec {launch}\n"
    ).encode("utf-8")


def launch_plist(launcher):
    return {
        "Label": LABEL,
        "ProgramArguments": [str(launcher)],
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 60,
        "StandardOutPath": "/dev/null",
        "StandardErrorPath": "/dev/null",
        "LimitLoadToSessionType": "Aqua",
    }


def module_hashes(files):
    return {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


def snapshot_receipt(files):
    return (json.dumps({"owner": RECEIPT_OWNER, "sha256": module_hashes(files)}, sort_keys=True) + "\n").encode()


def recognized_launcher(data, entry):
    try:
        text = data.decode("utf-8").splitlines()
        keychain_line = text[1]
        service = keychain_line.split(" -s ", 1)[1].split(" -a ", 1)[0]
        command = shlex.split(text[-1])
        local_tools = command[-1] == "--local-tools"
        if local_tools:
            command.pop()
        _, node, _, _, base_url, _, model, _, _ = command
        return (
            valid_service(service) and Path(node).is_absolute()
            and launch_script(node, entry, loopback(base_url), model, service, local_tools=local_tools) == data
        )
    except (ValueError, IndexError, UnicodeError, SetupError):
        return False


def valid_service(service):
    return re.fullmatch(
        re.escape(STARK_SERVICE) + r"(?:\.development(?:\.[a-zA-Z0-9._-]{1,120})?)?", service
    ) is not None


def runtime_version(executable, args, pattern, code):
    require(os.path.isabs(executable) and Path(executable).is_file() and os.access(executable, os.X_OK), code)
    result = run([executable, *args])
    require(result.returncode == 0 and re.fullmatch(pattern, result.stdout.strip()), code)
    return result.stdout.strip()


def configure(options, *, home, source, uid):
    base_url = loopback(options.base_url)
    model = options.model
    require(re.fullmatch(r"[^\x00-\x1f\x7f]{1,1024}", model) and model.strip()
            and valid_service(options.stark_keychain_service), "invalid_request")
    service = options.stark_keychain_service
    version = runtime_version(options.node, ["--version"], rb"v[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.+-]+)?", "node_unavailable")
    major, minor = map(int, version[1:].split(b".")[:2])
    require((major, minor) >= (22, 19), "node_unavailable")
    runtime_version(options.codex, ["--version"], rb"codex-cli [0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.+-]+)?", "codex_unavailable")

    app_support = home / "Library/Application Support"
    stark = app_support / "Stark"
    agents = home / "Library/LaunchAgents"
    codex = home / ".codex"
    for directory in (home / "Library", app_support, stark):
        owned_directory(directory, uid)
    for directory in (agents, codex):
        directory.mkdir(mode=0o700, exist_ok=True)
        owned_directory(directory, uid)

    lock = stark / ".codex-connect.lock"
    with os.fdopen(os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600), "r+b") as guard:
        info = os.fstat(guard.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == uid
                and not info.st_mode & 0o077, "setup_failed")
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SetupError("configuration_changed") from error
        finish_setup(options.node, base_url, model, service, codex, stark, agents, source, uid)


def finish_setup(node, base_url, model, service, codex, stark, agents, source, uid):
    install = stark / "Codex"
    launcher = install / "run-adapter"
    source_install = install / "src"
    entry = source_install / "codex.mjs"
    agent = agents / (LABEL + ".plist")
    config = codex / "config.toml"
    backup = install / "config.toml.before-stark"
    receipt = install / "adapter-receipt.json"
    domain = f"gui/{uid}"
    target = domain + "/" + LABEL
    current = bounded_file(config, {uid}, "configuration_conflict", optional=True)
    candidate = active_config(current or b"", model)
    copies = {module: bounded_file(source / module, {0, uid}, "setup_failed") for module in MODULES}
    plist = launch_plist(launcher)
    old_plist = bounded_file(agent, {uid}, "adapter_conflict", optional=True)
    old_launcher = None
    old_receipt = None
    previous_copies = {}
    job_loaded = run([LAUNCHCTL, "print", target]).returncode == 0
    require(run([LAUNCHCTL, "print", domain]).returncode == 0, "adapter_unavailable")
    if old_plist is not None:
        try:
            require(plistlib.loads(old_plist) == plist, "adapter_conflict")
        except (ValueError, plistlib.InvalidFileException) as error:
            raise SetupError("adapter_conflict") from error
        owned_directory(install, uid, private=True)
        owned_directory(source_install, uid, private=True)
        old_launcher = bounded_file(launcher, {uid}, "adapter_conflict")
        require(recognized_launcher(old_launcher, entry), "adapter_conflict")
        previous_copies = {module: bounded_file(source_install / module, {uid}, "adapter_conflict") for module in MODULES}
        old_receipt = bounded_file(receipt, {uid}, "adapter_conflict", optional=True)
        if old_receipt is not None:
            require(old_receipt == snapshot_receipt(previous_copies), "adapter_conflict")
        elif previous_copies != copies:
            require(module_hashes(previous_copies) == MANUAL_PILOT_HASHES, "adapter_conflict")
    else:
        require(not job_loaded and not install.exists() and not install.is_symlink(), "adapter_conflict")

    upstream_key = keychain_token(keychain_result(service, "bearer-key-v1"))
    ready = authenticated_json(base_url + "/capabilities", upstream_key)
    require(has_model(ready, "models", "id", model) and ready.get("model_loaded") is True
            and isinstance(ready.get("capabilities"), dict)
            and ready["capabilities"].get("tool_calling") is True, "model_unavailable")
    client_key, new_key = adapter_key()
    require(client_key != upstream_key, "credential_unavailable")
    desired = launch_script(node, entry, base_url, model, service)
    created = []
    new_job = False
    reconfigured = False
    receipt_replaced = False
    old_job_stopped = False
    upgraded = []
    new_receipt = snapshot_receipt(copies)
    try:
        if old_plist is None:
            install.mkdir(mode=0o700)
            created.append(install)
            source_install.mkdir(mode=0o700)
            created.append(source_install)
            for module, data in copies.items():
                destination = source_install / module
                create_file(destination, data, 0o600)
                created.append(destination)
            create_file(launcher, desired, 0o700)
            created.append(launcher)
            create_file(agent, plistlib.dumps(plist), 0o644)
            created.append(agent)
        needs_upgrade = bool(previous_copies) and previous_copies != copies
        if needs_upgrade and job_loaded:
            require(run([LAUNCHCTL, "bootout", target]).returncode == 0, "adapter_unavailable")
            old_job_stopped = True
        if needs_upgrade:
            for module, original in previous_copies.items():
                if original != copies[module]:
                    replace_file(source_install / module, original, copies[module], uid, "adapter_conflict")
                    upgraded.append(module)
        running = job_loaded and not old_job_stopped
        if not (running and catalog_ready(model, client_key)):
            if old_launcher is not None and old_launcher != desired:
                replace_file(launcher, old_launcher, desired, uid, "adapter_conflict", mode=0o700)
                reconfigured = True
            if running:
                require(run([LAUNCHCTL, "kickstart", "-k", target]).returncode == 0, "adapter_unavailable")
            else:
                require(run([LAUNCHCTL, "bootstrap", domain, str(agent)]).returncode == 0, "adapter_unavailable")
                new_job = True
            wait_for_catalog(model, client_key)
        if old_receipt != new_receipt:
            replace_file(receipt, old_receipt, new_receipt, uid, "adapter_conflict")
            if old_receipt is None:
                created.append(receipt)
            else:
                receipt_replaced = True
        if current != candidate:
            if bounded_file(backup, {uid}, "configuration_conflict", optional=True) is None:
                create_file(backup, current or b"", 0o600)
                created.append(backup)
            replace_file(config, current, candidate, uid, "configuration_changed")
    except (SetupError, OSError, subprocess.SubprocessError):
        if new_job:
            try:
                run([LAUNCHCTL, "bootout", target])
            except (OSError, subprocess.SubprocessError):
                pass
        if receipt_replaced:
            try:
                replace_file(receipt, new_receipt, old_receipt, uid, "adapter_conflict")
            except (SetupError, OSError):
                pass
        for module in reversed(upgraded):
            try:
                replace_file(source_install / module, copies[module], previous_copies[module], uid, "adapter_conflict")
            except (SetupError, OSError):
                pass
        if reconfigured:
            try:
                replace_file(launcher, desired, old_launcher, uid, "adapter_conflict", mode=0o700)
                if job_loaded and not old_job_stopped:
                    run([LAUNCHCTL, "kickstart", "-k", target])
            except (SetupError, OSError, subprocess.SubprocessError):
                pass
        if old_job_stopped:
            try:
                run([LAUNCHCTL, "bootstrap", domain, str(agent)])
            except (OSError, subprocess.SubprocessError):
                pass
        for path in reversed(created):
            try:
                path.rmdir() if path.is_dir() else path.unlink()
            except OSError:
                pass
        if new_key:
            try:
                if keychain_token(keychain_result(CLIENT_SERVICE, "local")) == client_key:
                    run([KEYCHAIN, "delete-generic-password", "-s", CLIENT_SERVICE, "-a", "local"])
            except (SetupError, OSError, subprocess.SubprocessError):
                pass
        raise


class ArgumentParser(argparse.ArgumentParser):
    def error(self, _message):
        raise SetupError("invalid_request")


def main():
    arguments = ArgumentParser(add_help=False)
    for name in ("base-url", "model", "node", "codex", "stark-keychain-service"):
        arguments.add_argument(f"--{name}", required=True)
    try:
        configure(arguments.parse_args(), home=Path.home(), source=Path(__file__).resolve().parent, uid=os.getuid())
    except SetupError as error:
        print(json.dumps({"ok": False, "error": str(error)}, separators=(",", ":")))
        return 1
    except (OSError, subprocess.SubprocessError, ValueError):
        print('{"ok":false,"error":"setup_failed"}')
        return 1
    print('{"ok":true}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
