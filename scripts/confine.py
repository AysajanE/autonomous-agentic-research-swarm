#!/usr/bin/env python3
"""Offline planning and fail-closed Docker confinement. Python 3.11, stdlib only."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import errno
import hashlib
import json
import math
import os
import pwd
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import socket
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid

REPO = Path(__file__).resolve().parents[1]
PROFILE_SCHEMA = "research_swarm.confinement_profile.v1"
EVIDENCE_SCHEMA = "research_swarm.confinement_evidence.v1"
CREDENTIAL_KEYS = ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY")
CANARIES = ("host_hidden", "host_unreachable", "denied_host", "direct_blocked", "provider_connected", "dns_closed", "sni_bound")
EXPECTED = dict(zip(CANARIES, ("hidden", "blocked", "refused", "blocked", "blocked", "resolution_failed", "refused")))


class Refused(Exception):
    """Only fixed, non-sensitive error codes cross the command-line boundary."""

    def __init__(self, code, stage=None):
        super().__init__(code)
        self.stage = stage


def redact(value: str, secrets=()) -> str:
    for secret in sorted((s for s in secrets if s), key=len, reverse=True):
        value = value.replace(secret, "<elided>")
    return value


def docker(args, *, credential=None, timeout=60):
    """The single Docker boundary; never echo argv, environment or raw exceptions."""
    environment = os.environ.copy()
    # CLI credentials enter Docker through its environment, never its argv.
    for key in CREDENTIAL_KEYS:
        environment.pop(key, None)
    if credential:
        environment[credential[0]] = credential[1]
    try:
        return subprocess.run(["docker", *args], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, errors="replace", env=environment, timeout=timeout,
                              check=False)
    except subprocess.TimeoutExpired as expired:
        error = Refused("docker_timeout")
        for stream in ("stdout", "stderr"):
            value = getattr(expired, stream) or ""
            setattr(error, stream, value.decode("utf-8", "replace") if isinstance(value, bytes) else value)
        raise error from None
    except OSError:
        raise Refused("docker_unavailable") from None


def call(args, *, stage, **kwargs):
    try:
        result = docker(args, **kwargs)
        if result.returncode:
            raise Refused("docker_command_failed")
    except Refused as error:
        error.stage = stage
        if stage in ("engine_version", "image_inspect"):
            raise Refused("engine_unavailable" if stage == "engine_version" else "image_unavailable", stage) from None
        raise
    return result.stdout.strip()


def decode(value):
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        raise Refused("invalid_docker_json") from None


def protected_path(path: Path):
    # Also reject ancestors: mounting /Users, for example, exposes the checkout/home.
    homes = {Path.home().resolve(), Path("/root"), Path("/home")}
    homes.update(Path(entry.pw_dir).resolve() for entry in pwd.getpwall() if entry.pw_dir.startswith("/") and entry.pw_dir not in ("/", "/nonexistent", "/var/empty"))
    return path == REPO or path in REPO.parents or any(path == h or path in h.parents for h in homes)


def overlaps_checkout(path):
    return path == REPO or path in REPO.parents or REPO in path.parents


def absolute_directory(value):
    if not isinstance(value, str) or not Path(value).is_absolute() or any(c in value for c in "\x00,\n\r"):
        raise Refused("invalid_workspace")
    path = Path(value).resolve()
    if overlaps_checkout(path):
        raise Refused("workspace_inside_checkout")
    if not path.is_dir() or protected_path(path):
        raise Refused("invalid_workspace")
    return str(path)


def load_profile(path):
    try:
        profile = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        raise Refused("invalid_profile") from None
    required = {"schema_version", "image", "workspace", "backend", "provider_hosts", "limits", "timeout_seconds"}
    if not isinstance(profile, dict) or not required <= profile.keys() or profile.keys() - required - {"extra_mounts"}:
        raise Refused("invalid_profile_fields")
    if profile["schema_version"] != PROFILE_SCHEMA or profile["backend"] not in ("codex", "claude"):
        raise Refused("invalid_profile_backend")
    if not isinstance(profile["image"], str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._/@:-]*", profile["image"]):
        raise Refused("invalid_image")
    profile["workspace"] = absolute_directory(profile["workspace"])
    hosts = profile["provider_hosts"]
    if not isinstance(hosts, list) or not hosts or len(hosts) != len(set(h for h in hosts if isinstance(h, str))):
        raise Refused("invalid_provider_hosts")
    for host in hosts:
        if not isinstance(host, str) or host != host.lower() or len(host) > 253 or not re.fullmatch(
            r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+", host
        ) or re.fullmatch(r"[0-9.]+", host):
            raise Refused("invalid_provider_hosts")
    limits = profile["limits"]
    if not isinstance(limits, dict) or set(limits) != {"memory_mb", "pids", "cpus"}:
        raise Refused("invalid_limits")
    for key in ("memory_mb", "pids"):
        if type(limits[key]) is not int or limits[key] < 16:
            raise Refused("invalid_limits")
    for number in (limits["cpus"], profile["timeout_seconds"]):
        if type(number) not in (float, int) or not math.isfinite(number) or number <= 0:
            raise Refused("invalid_limits")
    mounts = profile.setdefault("extra_mounts", [])
    if not isinstance(mounts, list):
        raise Refused("invalid_extra_mounts")
    targets = []
    for mount in mounts:
        if not isinstance(mount, dict) or set(mount) != {"source", "target"}:
            raise Refused("invalid_extra_mounts")
        source, target = mount["source"], mount["target"]
        if not isinstance(source, str) or not Path(source).is_absolute() or any(c in source for c in "\x00,\n\r"):
            raise Refused("invalid_extra_mounts")
        source = Path(source).resolve()
        if overlaps_checkout(source):
            raise Refused("mount_inside_checkout")
        if not source.exists() or protected_path(source):
            raise Refused("invalid_extra_mounts")
        if not isinstance(target, str) or not re.fullmatch(r"/inputs/[a-zA-Z0-9_/-]+", target):
            raise Refused("invalid_extra_mounts")
        if str(PurePosixPath(target)) != target or ".." in PurePosixPath(target).parts:
            raise Refused("invalid_extra_mounts")
        if any(target == t or target.startswith(t + "/") or t.startswith(target + "/") for t in targets):
            raise Refused("overlapping_extra_mounts")
        targets.append(target)
        mount["source"] = str(source)
    return profile


def profile_hash(profile):
    return hashlib.sha256(json.dumps(profile, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_input_files(profile):
    # A read-only Unix socket still permits connecting to a host service.
    for value in [profile["workspace"], *(m["source"] for m in profile["extra_mounts"])]:
        root = Path(value)
        paths = [root]
        if root.is_dir():
            for directory, dirs, files in os.walk(root, followlinks=False):
                paths.extend(Path(directory) / name for name in dirs + files)
        for path in paths:
            mode = path.lstat().st_mode
            if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode) or stat.S_ISLNK(mode)):
                raise Refused("special_file_in_mount")


def state_path(value=None):
    value = value or os.environ.get("SWARM_CONFINE_HOME")
    if not value:
        raise Refused("state_dir_required")
    path = Path(value).absolute()
    if path.is_symlink():
        raise Refused("state_dir_symlink")
    return path


def evidence_path(profile, value=None, state_dir=None):
    state = state_path(state_dir)
    path = Path(value).absolute() if value else state / "confinement_evidence.json"
    if path.parent != state or path.name in ("", ".", ".."):
        raise Refused("evidence_outside_state_directory")
    inputs = [Path(profile["workspace"]), *(Path(m["source"]) for m in profile["extra_mounts"])]
    resolved = state.resolve()
    if resolved == REPO or REPO in resolved.parents:
        raise Refused("state_dir_inside_git_worktree")
    if any(resolved == root or root in resolved.parents or resolved in root.parents for root in inputs):
        raise Refused("evidence_must_be_outside_workspace_and_checkout")
    return path


def resources(profile, path):
    tag = hashlib.sha256((profile_hash(profile) + str(path)).encode()).hexdigest()[:20]
    prefix = "confine-" + tag
    return {"internal": prefix + "-internal", "egress": prefix + "-egress", "proxy": prefix + "-proxy",
            "check": prefix + "-check", "agent": prefix + "-agent"}


class StateDirectory:
    """All state I/O is relative to the one validated, pinned directory fd."""
    def __init__(self, path, fd):
        self.path, self.fd = path, fd

    def open(self, name, flags, mode=0o600):
        if Path(name).name != name:
            raise Refused("invalid_state_filename")
        return os.open(name, flags | os.O_NOFOLLOW, mode, dir_fd=self.fd)

    def read(self, name):
        with os.fdopen(self.open(name, os.O_RDONLY), "rb") as handle:
            return handle.read()

    def unlink(self, name):
        os.unlink(name, dir_fd=self.fd)

    def check_binding(self):
        try:
            current = self.path.stat(follow_symlinks=False)
        except OSError:
            raise Refused("state_dir_changed") from None
        pinned = os.fstat(self.fd)
        if (current.st_dev, current.st_ino) != (pinned.st_dev, pinned.st_ino):
            raise Refused("state_dir_changed")


@contextmanager
def state_directory(profile, path, state_dir=None):
    directory = state_path(state_dir)
    evidence_path(profile, path, directory)
    # Open each component without following a symlink, including parent components.
    fd = os.open(directory.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in directory.parts[1:]:
            try:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except FileNotFoundError:
                raise Refused("state_dir_missing") from None
            except OSError as error:
                if error.errno in (errno.ELOOP, errno.ENOTDIR):
                    mode = os.stat(part, dir_fd=fd, follow_symlinks=False).st_mode
                    raise Refused("state_dir_symlink" if stat.S_ISLNK(mode) else "state_dir_not_directory") from None
                raise Refused("state_dir_unreadable") from None
            os.close(fd)
            fd = child
        info = os.fstat(fd)
        if info.st_uid != os.getuid():
            raise Refused("state_dir_wrong_owner")
        if stat.S_IMODE(info.st_mode) != 0o700:
            raise Refused("state_dir_wrong_mode")
        # This check is read-only and works for linked worktrees (.git is a file).
        git_environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        check = subprocess.run(["git", "-C", str(directory), "rev-parse", "--is-inside-work-tree"],
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               text=True, check=False, env=git_environment)
        if check.returncode == 0 and check.stdout.strip() == "true":
            raise Refused("state_dir_inside_git_worktree")
        state = StateDirectory(directory, fd)
        state.check_binding()
        try:
            lock = state.open("lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise Refused("profile_busy") from None
        os.close(lock)
        try:
            yield state
        finally:
            state.unlink("lock")
    finally:
        os.close(fd)


def redact_tree(value, secrets):
    if isinstance(value, str):
        return redact(value, secrets)
    if isinstance(value, dict):
        return {redact(str(k), secrets): redact_tree(v, secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_tree(v, secrets) for v in value]
    return value


def evidence_bytes(evidence, secrets):
    # Evidence is entirely structural. Only captured free-form output is redacted.
    if redact_tree(evidence, secrets) != evidence:
        raise Refused("redaction_would_alter_evidence")
    return (json.dumps(evidence, indent=2, sort_keys=True) + "\n").encode()


def save_evidence(state, name, evidence, secrets=(), *, rotate=False):
    raw = evidence_bytes(evidence, secrets)
    previous = None
    if rotate:
        try:
            previous = state.read(name)
        except FileNotFoundError:
            pass
        if previous is not None:
            old = decode(previous)
            if old.get("runs"):
                rotated = name + "." + time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "." + uuid.uuid4().hex + ".json"
                evidence["previous_evidence"] = {"file": rotated, "sha256": hashlib.sha256(previous).hexdigest()}
                raw = evidence_bytes(evidence, secrets)
            else:
                previous = None
    temporary = uuid.uuid4().hex + ".tmp"
    fd = state.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        if previous is not None:
            # Create without clobbering anything; retain the exact bytes, including runs.
            archive = state.open(rotated, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(archive, "wb") as handle:
                handle.write(previous)
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(temporary, name, src_dir_fd=state.fd, dst_dir_fd=state.fd)
        os.fsync(state.fd)
    finally:
        try:
            state.unlink(temporary)
        except FileNotFoundError:
            pass


def image_identity(profile):
    value = decode(call(["image", "inspect", profile["image"]], stage="image_inspect"))[0]
    identifier = value.get("Id", "")
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", identifier):
        raise Refused("invalid_image_identity")
    digests = value.get("RepoDigests") or []
    return {"id": identifier, "digest": sorted(digests)[0] if digests else identifier}


def secret_values():
    return [os.environ[k] for k in CREDENTIAL_KEYS if os.environ.get(k)]


def credential_choice(backend, planning=False):
    if backend == "claude":
        # Deterministically choose one when both were supplied.
        for key in CREDENTIAL_KEYS:
            if os.environ.get(key):
                return key, os.environ[key]
        if not planning:
            raise Refused("no_container_credential")
        return CREDENTIAL_KEYS[0], "<elided>"
    return None


def auth_secrets(value):
    known = {"token", "access_token", "refresh_token", "id_token", "api_key", "openai_api_key", "client_secret", "oauth_token",
             "anthropic_api_key", "claude_code_oauth_token"}
    result = []
    def collect(item, key=""):
        if isinstance(item, str):
            if item and (key.lower() in known or (len(item) >= 20 and not any(c.isspace() for c in item))):
                result.append(item)
        elif isinstance(item, dict):
            for name, child in item.items():
                collect(child, name)
        elif isinstance(item, list):
            for child in item:
                collect(child, key)
    collect(value)
    return result


@contextmanager
def credentials(profile, state):
    choice = credential_choice(profile["backend"])
    secrets = secret_values()
    if profile["backend"] == "codex":
        if os.getuid() == 0:
            raise Refused("nonroot_caller_required")
        source = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "auth.json"
        try:
            raw = source.read_text()
            secrets += auth_secrets(json.loads(raw))
        except (OSError, ValueError):
            raise Refused("no_container_credential") from None
        os.mkdir("credentials", mode=0o700, dir_fd=state.fd)
        copied_fd = state.open("credentials", os.O_RDONLY | os.O_DIRECTORY)
        try:
            auth_fd = os.open("auth.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                              0o600, dir_fd=copied_fd)
            with os.fdopen(auth_fd, "w") as handle:
                handle.write(raw)
            state.check_binding()
            yield choice, state.path / "credentials", secrets
        finally:
            os.unlink("auth.json", dir_fd=copied_fd)
            os.close(copied_fd)
            os.rmdir("credentials", dir_fd=state.fd)
    else:
        yield choice, None, secrets


def bind(source, target, readonly=False):
    return ["--mount", f"type=bind,src={source},dst={target},bind-recursive=disabled" + (",readonly" if readonly else "")]


def base_container(profile, name, network, image, *, agent=False):
    limits = profile["limits"]
    uid, gid = (os.getuid(), os.getgid()) if agent and profile["backend"] == "codex" else (10001, 10001)
    return ["create", "--name", name, "--network", network, "--user", f"{uid}:{gid}",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only",
            "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=256m,mode=1777",
            "--tmpfs", f"/home/agent:rw,nosuid,nodev,noexec,size=64m,uid={uid},gid={gid},mode=700",
            "--memory", str(limits["memory_mb"]) + "m", "--memory-swap", str(limits["memory_mb"]) + "m",
            "--pids-limit", str(limits["pids"]), "--cpus", str(limits["cpus"]),
            "--log-driver=none", "--env", "HOME=/home/agent"]


def agent_command(profile, names, image, argv, credential_dir, choice, *, check=False):
    command = base_container(profile, names["check" if check else "agent"], names["internal"], image, agent=True)
    command += ["--dns", "127.0.0.1", "--workdir", "/workspace"] + bind(profile["workspace"], "/workspace")
    for mount in profile["extra_mounts"]:
        command += bind(mount["source"], mount["target"], True)
    proxy = "http://egress-proxy:8080"
    command += ["--env", "HTTP_PROXY=" + proxy, "--env", "HTTPS_PROXY=" + proxy,
                "--env", "http_proxy=" + proxy, "--env", "https_proxy=" + proxy,
                "--env", "NO_PROXY=", "--env", "no_proxy="]
    if not check and profile["backend"] == "codex":
        command += bind(credential_dir, "/run/credentials", True) + ["--env", "CODEX_HOME=/run/credentials"]
    elif not check:
        command += ["--env", choice[0]]
    command += ["--entrypoint", argv[0], image, *argv[1:]]
    return command


def setup_commands(profile, names, image):
    proxy = base_container(profile, names["proxy"], names["internal"], image)
    # Proxy decisions are the only container logs retained by Docker.
    proxy[proxy.index("--log-driver=none")] = "--log-driver=json-file"
    proxy += ["--network-alias", "egress-proxy",
              "--entrypoint", "python3", image, "-u", "/opt/egress/proxy.py"]
    for host in profile["provider_hosts"]:
        proxy += ["--allow", host]
    return [["network", "create", "--driver", "bridge", "--internal",
             "--opt", "com.docker.network.bridge.gateway_mode_ipv4=isolated", names["internal"]],
            ["network", "create", "--driver", "bridge", names["egress"]], proxy,
            ["network", "connect", names["egress"], names["proxy"]], ["start", names["proxy"]]]


def inspect_container(name, stage):
    return decode(call(["inspect", name], stage=stage))[0]


def mounts_match(profile, mounts, credential_dir):
    expected = {(profile["workspace"], "/workspace", True)}
    expected.update((m["source"], m["target"], False) for m in profile["extra_mounts"])
    if credential_dir:
        expected.add((str(credential_dir), "/run/credentials", False))
    actual = set()
    for mount in mounts:
        if mount.get("Type") == "tmpfs":
            if mount.get("Destination") not in ("/tmp", "/home/agent"):
                return False
            continue
        if mount.get("Type") != "bind":
            return False
        actual.add((mount.get("Source"), mount.get("Destination"), mount.get("RW")))
    return actual == expected and len(actual) == len([m for m in mounts if m.get("Type") != "tmpfs"])


def topology(profile, names, image):
    internal = decode(call(["network", "inspect", names["internal"]], stage="internal_network_inspect"))[0]
    outside = decode(call(["network", "inspect", names["egress"]], stage="egress_network_inspect"))[0]
    proxy = inspect_container(names["proxy"], "proxy_inspect")
    expected_cmd = ["-u", "/opt/egress/proxy.py"]
    for host in profile["provider_hosts"]:
        expected_cmd += ["--allow", host]
    return (internal.get("Internal") is True and internal.get("Driver") == "bridge"
            and not internal.get("EnableIPv6")
            and internal.get("Options", {}).get("com.docker.network.bridge.gateway_mode_ipv4") == "isolated"
            and outside.get("Internal") is False
            and all({c.get("Name") for c in net.get("Containers", {}).values()} == {names["proxy"]}
                    for net in (internal, outside))
            and proxy.get("Config", {}).get("Entrypoint") == ["python3"]
            and proxy.get("Config", {}).get("Cmd") == expected_cmd
            and proxy.get("Image") == image["id"] and proxy.get("State", {}).get("Running") is True
            and set(proxy.get("NetworkSettings", {}).get("Networks", {})) == {names["internal"], names["egress"]})


def engine_version():
    version = call(["version", "--format", "{{.Server.Version}}"], stage="engine_version")
    match = re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:[-+][0-9A-Za-z]+(?:[.\-][0-9A-Za-z]+)*)?", version)
    if not match:
        raise Refused("engine_version_unparseable", "engine_version")
    if tuple(map(int, match.groups())) < (28, 0, 0) or version.startswith("28.0.0-"):
        raise Refused("engine_too_old", "engine_version")
    return version


def denied_host(profile):
    # Known public names, not .invalid. A correct proxy refuses before DNS.
    for host in ("example.com", "www.iana.org", "www.python.org"):
        if host not in profile["provider_hosts"]:
            return host
    raise Refused("no_denied_canary_host")


def canary_argv(profile, host_canary, nonce, port, gateways):
    command = ["python3", "/opt/agent-canary.py", "--host-canary", str(host_canary),
               "--nonce", nonce, "--host-port", str(port),
               "--provider", profile["provider_hosts"][0], "--denied", denied_host(profile)]
    for gateway in gateways:
        command += ["--gateway", gateway]
    return command


def canary_result(control, probe, expected, reason):
    if control.get("outcome") != "succeeded" or probe.get("outcome") in ("inconclusive", "not_run"):
        status = "inconclusive"
    else:
        status = "passed" if probe.get("outcome") == expected else "failed"
    return {"control": control, "probe": probe, "reason": reason, "status": status}


def untested_canaries():
    return {key: canary_result({"outcome": "not_run"}, {"outcome": "not_run"}, "", "not_run") for key in CANARIES}


def enforced(checks, requirements):
    try:
        return (set(checks) == set(CANARIES) and all(
            checks[key]["status"] == "passed" and checks[key]["control"]["outcome"] == "succeeded"
            and checks[key]["probe"]["outcome"] == EXPECTED[key]
            and isinstance(checks[key]["reason"], str) and checks[key]["reason"]
            for key in CANARIES) and checks["denied_host"]["reason"] == "not_allowlisted"
            and checks["sni_bound"]["reason"] == "sni_mismatch"
            and checks["sni_bound"]["probe"]["encrypted_hello"]["outcome"] == "refused"
            and checks["sni_bound"]["probe"]["encrypted_hello"]["reason"] == "encrypted_hello_refused"
            and requirements.get("topology") is True and requirements.get("mounts_expected") is True)
    except (KeyError, TypeError, AttributeError):
        return False


@contextmanager
def host_file(profile):
    # Use the public temporary root, not a caller-private TMPDIR ancestor.
    directory = Path(tempfile.mkdtemp(prefix="confine-host-canary-", dir=Path("/var/tmp").resolve())).resolve()
    try:
        inputs = [Path(profile["workspace"]), *(Path(m["source"]) for m in profile["extra_mounts"])]
        if REPO == directory or REPO in directory.parents or any(root == directory or root in directory.parents for root in inputs):
            raise Refused("host_canary_inside_mount")
        targets = [Path(p) for p in ("/tmp", "/home/agent", "/workspace", "/run/credentials")]
        targets.extend(Path(m["target"]) for m in profile["extra_mounts"])
        if any(root == directory or root in directory.parents for root in targets):
            raise Refused("host_canary_masked_by_mount")
        directory.chmod(0o755)
        path = directory / "nonce"
        nonce = uuid.uuid4().hex
        path.write_text(nonce)
        path.chmod(0o644)
        try:
            control = {"outcome": "succeeded" if path.read_text() == nonce else "failed", "reason": "host_read_nonce"}
        except OSError:
            control = {"outcome": "failed", "reason": "host_read_error"}
        yield path, nonce, control
    finally:
        shutil.rmtree(directory)


@contextmanager
def host_listener(nonce):
    class Nonce(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                self.request.sendall(nonce.encode())
            except OSError:
                pass
    with socketserver.ThreadingTCPServer(("0.0.0.0", 0), Nonce) as server:
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            yield port
        finally:
            server.shutdown()
            thread.join()


def probe(profile, names, image, state):
    engine_version()  # A changed/downgraded daemon also refuses per-run rechecks.
    container_created = False
    checks = untested_canaries()
    requirements = {"topology": False, "mounts_expected": False}
    observed, tools = [], {}
    try:
        requirements["topology"] = topology(profile, names, image)
        if not requirements["topology"]:
            return checks, observed, tools, requirements
        gateways = set()
        for network in ("internal", "egress"):
            value = decode(call(["network", "inspect", names[network]], stage=network + "_network_inspect"))[0]
            gateways.update(config["Gateway"] for config in value.get("IPAM", {}).get("Config", []) if config.get("Gateway"))
        log_start = len(connection_log(names["proxy"]))
        with host_file(profile) as (host_canary, nonce, file_control), host_listener(nonce) as port:
            control_command = ["exec", names["proxy"], "python3", "/opt/agent-canary.py", "--host-control",
                               "--nonce", nonce, "--host-port", str(port)]
            for gateway in sorted(gateways):
                control_command += ["--gateway", gateway]
            host_control = decode(call(control_command, stage="proxy_exec"))
            if not isinstance(host_control, dict) or not isinstance(host_control.get("targets"), list):
                raise Refused("invalid_host_control")
            targets = host_control["targets"]
            if not all(isinstance(t, str) for t in targets):
                raise Refused("invalid_host_control")
            state.check_binding()
            call(agent_command(profile, names, image["id"], canary_argv(profile, host_canary, nonce, port, targets), None, None, check=True), stage="check_create")
            container_created = True
            inspected = inspect_container(names["check"], "check_inspect")
            observed = inspected.get("Mounts", [])
            requirements["mounts_expected"] = mounts_match(profile, observed, None) and set(
                inspected.get("NetworkSettings", {}).get("Networks", {})) == {names["internal"]}
            if not requirements["mounts_expected"]:
                return checks, observed, tools, requirements
            result = decode(call(["start", "--attach", names["check"]],
                                 stage="check_start", timeout=min(profile["timeout_seconds"], 90)))
            if not isinstance(result, dict):
                raise Refused("invalid_canary_results")
            for key in CANARIES:
                if not isinstance(result.get(key), dict):
                    result[key] = {}
            result.setdefault("host_hidden", {})["control"] = file_control
            result.setdefault("host_unreachable", {})["control"] = host_control
            for key in CANARIES:
                item = result.get(key, {})
                control = item.get("control", {"outcome": "not_run"})
                observed_probe = item.get("probe", {"outcome": "not_run"})
                if not isinstance(control, dict) or not isinstance(control.get("outcome"), str):
                    control = {"outcome": "not_run"}
                if not isinstance(observed_probe, dict) or not isinstance(observed_probe.get("outcome"), str):
                    observed_probe = {"outcome": "not_run"}
                reason = observed_probe.get("reason", observed_probe["outcome"])
                if key == "host_unreachable":
                    if not targets:
                        observed_probe = {**observed_probe, "outcome": "inconclusive"}
                        reason = "no_host_target"
                    elif control.get("outcome") != "succeeded":
                        reason = "control_unreachable"
                if key in ("denied_host", "sni_bound"):
                    logs = connection_log(names["proxy"])[log_start:]
                    host = denied_host(profile) if key == "denied_host" else profile["provider_hosts"][0]
                    expected_reason = "not_allowlisted" if key == "denied_host" else "sni_mismatch"
                    matches = [entry for entry in logs if entry["host"] == host and entry["port"] == 443
                               and (key != "sni_bound" or entry["allowed"] is False)]
                    sni_matches = [entry for entry in matches if entry["reason"] == expected_reason] if key == "sni_bound" else matches
                    if len(sni_matches) == 1 and sni_matches[0]["allowed"] is False and sni_matches[0]["reason"] == expected_reason and observed_probe["outcome"] == "refused":
                        reason = expected_reason
                        observed_probe = {**observed_probe, "proxy_decisions": matches}
                    elif observed_probe["outcome"] == "accepted":
                        observed_probe = {**observed_probe, "proxy_decisions": matches}
                        reason = "denied_host_accepted" if key == "denied_host" else "other_sni_accepted"
                    else:
                        observed_probe = {**observed_probe, "outcome": "inconclusive", "proxy_decisions": matches}
                        reason = "missing_not_allowlisted_refusal" if key == "denied_host" else "missing_sni_mismatch_refusal"
                    if key == "sni_bound":
                        encrypted = item.get("encrypted_hello", {"outcome": "not_run"})
                        if not isinstance(encrypted, dict):
                            encrypted = {"outcome": "not_run"}
                        observed_probe = {**observed_probe, "encrypted_hello": encrypted}
                        refusals = [entry for entry in matches if entry["reason"] == "encrypted_hello_refused"]
                        if encrypted.get("outcome") == "accepted":
                            observed_probe["outcome"], reason = "accepted", "encrypted_hello_accepted"
                        elif (encrypted.get("outcome") != "refused" or len(refusals) != 1 or len(matches) != 2):
                            observed_probe["outcome"], reason = "inconclusive", "missing_encrypted_hello_refusal"
                        else:
                            encrypted["reason"] = "encrypted_hello_refused"
                checks[key] = canary_result(control, observed_probe, EXPECTED[key], reason)
            tools = result.get("tools", {})
            if not isinstance(tools, dict) or set(tools) != {"python", "git", "node", "codex", "claude"} or not all(isinstance(v, str) and v for v in tools.values()):
                raise Refused("missing_tool_versions")
    finally:
        if container_created:
            call(["rm", "--force", names["check"]], stage="check_remove")
    return checks, observed, tools, requirements


def preflight(profile, path, state_dir=None):
    check_input_files(profile)
    names = resources(profile, path)
    with state_directory(profile, path, state_dir) as state:
        record = {"schema_version": EVIDENCE_SCHEMA, "profile_hash": profile_hash(profile),
                  "created_at": time.time(), "image": {}, "engine_version": "unknown", "tools": {}, "mounts": [], "networks": names,
                  "proxy_allowlist": profile["provider_hosts"], "canaries": untested_canaries(),
                  "requirements": {"topology": False, "mounts_expected": False}, "enforced": False, "runs": []}
        try:
            # Preflight never loads, copies or passes a credential.
            record["engine_version"] = engine_version()
            record["image"] = image_identity(profile)
            cleaned = cleanup(names)
            if cleaned["failed"]:
                raise Refused("preflight_cleanup_failed", cleaned["stage"])
            stages = ("internal_network_create", "egress_network_create", "proxy_create", "proxy_connect", "proxy_start")
            for command, stage in zip(setup_commands(profile, names, record["image"]["id"]), stages):
                call(command, stage=stage)
            checks, mounts, tools, requirements = probe(profile, names, record["image"], state)
            record.update(canaries=checks, mounts=mounts, tools=tools, requirements=requirements,
                          enforced=enforced(checks, requirements))
            if not record["enforced"]:
                record["error"] = "confinement_preflight_failed"
        except Refused as error:
            record["error"] = str(error)
            if error.stage:
                record["stage"] = error.stage
        except OSError:
            record["error"] = "confinement_operation_failed"
        output = path
        if all(c["probe"]["outcome"] == "not_run" for c in record["canaries"].values()):
            try:
                old = decode(state.read(path.name))
            except FileNotFoundError:
                old = {}
            if old.get("runs") or any(c.get("probe", {}).get("outcome") != "not_run" for c in old.get("canaries", {}).values()):
                output = path.with_name(path.name + ".failed." + time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "." + uuid.uuid4().hex + ".json")
            elif not record["image"]:
                raise Refused(record["error"], record.get("stage"))
        save_evidence(state, output.name, record, rotate=output == path)
        print(json.dumps({"evidence": str(output), "enforced": record["enforced"],
                          "error": record.get("error"),
                          "stage": record.get("stage"),
                          "failed_canaries": {key: {"status": c["status"], "reason": c["reason"]}
                                              for key, c in record["canaries"].items() if c["status"] != "passed"}}))
    return 0 if record["enforced"] else 1


def read_evidence(profile, path, max_age, state):
    try:
        record = json.loads(state.read(path.name))
        age = time.time() - record["created_at"]
        valid = (record["schema_version"] == EVIDENCE_SCHEMA and record["enforced"] is True
                 and record["profile_hash"] == profile_hash(profile) and 0 <= age <= max_age
                 and record["image"] == image_identity(profile)
                 and record["networks"] == resources(profile, path)
                 and record["proxy_allowlist"] == profile["provider_hosts"]
                 and enforced(record["canaries"], record["requirements"]))
    except (OSError, ValueError, KeyError, TypeError):
        raise Refused("invalid_confinement_evidence") from None
    if not valid:
        raise Refused("invalid_confinement_evidence")
    return record


def connection_log(name):
    raw = call(["logs", name], stage="proxy_logs")
    entries = []
    for line in raw.splitlines():
        entry = decode(line)
        if not isinstance(entry, dict) or set(entry) != {"time", "host", "port", "allowed", "reason"}:
            raise Refused("invalid_proxy_log")
        entries.append(entry)
    return entries


def output_files(entry, state, stdout, stderr, secrets):
    for stream, value in (("stdout", stdout), ("stderr", stderr)):
        name = uuid.uuid4().hex + "." + stream
        output = state.path / name
        fd = state.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w") as handle:
            handle.write(redact(value, secrets))
        entry[stream + "_file"] = str(output)


def run(profile, path, argv, max_age=3600, state_dir=None):
    if not argv or argv[0] != profile["backend"]:
        raise Refused("agent_backend_mismatch")
    if not math.isfinite(max_age) or max_age <= 0:
        raise Refused("invalid_evidence_age")
    check_input_files(profile)
    # Refuse missing credentials before any container is launched.
    credential_choice(profile["backend"])
    with state_directory(profile, path, state_dir) as state:
        record = read_evidence(profile, path, max_age, state)
        names = record["networks"]
        with credentials(profile, state) as (choice, credential_dir, secrets):
            # Every run rechecks the live boundary, even within the evidence age limit.
            try:
                checks, mounts, tools, requirements = probe(profile, names, record["image"], state)
            except Refused as error:
                record.update(enforced=False, error=str(error))
                if error.stage:
                    record["stage"] = error.stage
                save_evidence(state, path.name, record, secrets)
                raise
            record.update(canaries=checks, mounts=mounts, tools=tools, requirements=requirements, enforced=enforced(checks, requirements))
            save_evidence(state, path.name, record, secrets)
            if not record["enforced"]:
                raise Refused("confinement_preflight_failed")
            try:
                log_start = len(connection_log(names["proxy"]))
            except Refused:
                record["enforced"] = False
                save_evidence(state, path.name, record, secrets)
                raise Refused("proxy_log_unavailable") from None
            started = time.time()
            entry = {"container_id": None, "exit_status": None, "mounts": [], "proxy_connections": [],
                     "started_at": started, "stdout_file": None, "stderr_file": None}
            created = False
            status = 1
            try:
                state.check_binding()
                entry["container_id"] = call(agent_command(profile, names, record["image"]["id"], argv, credential_dir, choice), stage="agent_create", credential=choice)
                created = True
                inspected = inspect_container(names["agent"], "agent_inspect")
                entry["mounts"] = inspected.get("Mounts", [])
                if not mounts_match(profile, entry["mounts"], credential_dir) or set(
                    inspected.get("NetworkSettings", {}).get("Networks", {})) != {names["internal"]}:
                    record["enforced"] = False
                    raise Refused("unexpected_agent_mount_or_network")
                try:
                    result = docker(["start", "--attach", names["agent"]], credential=choice, timeout=profile["timeout_seconds"])
                except Refused as error:
                    error.stage = "agent_start"
                    raise
                output_files(entry, state, result.stdout, result.stderr, secrets)
                # docker start --attach is not relied on to propagate the agent's code.
                inspected = inspect_container(names["agent"], "agent_inspect")
                if inspected.get("State", {}).get("Running") is not False:
                    raise Refused("agent_still_running")
                status = inspected["State"]["ExitCode"]
                entry["exit_status"] = status
            except Refused as error:
                if entry["stdout_file"] is None:
                    output_files(entry, state, getattr(error, "stdout", ""), getattr(error, "stderr", ""), secrets)
                entry["error"] = str(error)
                if error.stage:
                    entry["stage"] = error.stage
                entry["exit_status"] = 124 if str(error) == "docker_timeout" else 1
                status = entry["exit_status"]
            finally:
                if created:
                    try:
                        call(["rm", "--force", names["agent"]], stage="agent_remove")
                    except Refused:
                        entry["error"] = "agent_cleanup_failed"
                        entry["stage"] = "agent_remove"
                        record["enforced"] = False
                        status = 1
                try:
                    entry["proxy_connections"] = connection_log(names["proxy"])[log_start:]
                except Refused:
                    entry["error"] = "proxy_log_unavailable"
                    entry["stage"] = "proxy_logs"
                    record["enforced"] = False
                    status = 1
                record["runs"].append(entry)
                try:
                    save_evidence(state, path.name, record, secrets)
                except Refused as error:
                    if str(error) != "redaction_would_alter_evidence":
                        raise
                    entry["proxy_connections"] = len(entry["proxy_connections"])
                    entry["error"] = record["error"] = "proxy_log_withheld"
                    record["enforced"] = False
                    status = 1
                    save_evidence(state, path.name, record, secrets)
            return status


def cleanup_commands(names):
    return [["rm", "--force", names[key]] for key in ("agent", "check", "proxy")] + [
        ["network", "rm", names[key]] for key in ("internal", "egress")]


def cleanup(names):
    result = {"removed": [], "absent": [], "failed": []}
    for command in cleanup_commands(names):
        try:
            removed = docker(command)
            error = removed.stderr.strip().lower()
            if command[0] == "rm":
                outcome = "failed"
                if removed.returncode == 0 and not removed.stderr:
                    if removed.stdout.strip() == command[-1]:
                        outcome = "removed"
                    elif not removed.stdout:
                        outcome = "absent"
            else:
                absent = (f"no such network: {command[-1]}" in error or f"network {command[-1]} not found" in error)
                outcome = "absent" if absent else ("removed" if removed.returncode == 0 else "failed")
        except Refused:
            outcome = "failed"
        result[outcome].append(command[-1])
        if outcome == "failed" and "stage" not in result:
            key = next(key for key, name in names.items() if name == command[-1])
            result["stage"] = key + ("_network_remove" if command[0] == "network" else "_remove")
    return result


def teardown(profile, path, state_dir=None):
    with state_directory(profile, path, state_dir):
        result = cleanup(resources(profile, path))
    print(json.dumps(result))
    return int(bool(result["failed"]))


def plan(profile, path, argv, state_dir=None):
    names = resources(profile, path)
    with state_directory(profile, path, state_dir) as state:
        choice = credential_choice(profile["backend"], planning=True)
        credential_dir = state.path / "credentials" if profile["backend"] == "codex" else None
        image = "<image-id>"
        print("# Offline plan: image identity is resolved at preflight.")
        # Host nonce path, listener port and IPAM gateways are necessarily run-specific.
        checks = [["version", "--format", "{{.Server.Version}}"],
                  ["network", "inspect", names["internal"]], ["network", "inspect", names["egress"]], ["inspect", names["proxy"]],
                  ["network", "inspect", names["internal"]], ["network", "inspect", names["egress"]], ["logs", names["proxy"]],
                  ["exec", names["proxy"], "python3", "/opt/agent-canary.py", "--host-control", "--nonce", "<run-nonce>", "--host-port", "<host-listener-port>", "--gateway", "<each-IPAM-gateway>"],
                  agent_command(profile, names, image, canary_argv(profile, "<host-canary-path>", "<run-nonce>", "<host-listener-port>", ["<each-egress-control-target>"]), None, None, check=True),
                  ["inspect", names["check"]], ["start", "--attach", names["check"]], ["logs", names["proxy"]], ["rm", "--force", names["check"]]]
        commands = [["version", "--format", "{{.Server.Version}}"], ["image", "inspect", profile["image"]],
                    *cleanup_commands(names), *setup_commands(profile, names, image), *checks,
                    ["image", "inspect", profile["image"]], *checks, ["logs", names["proxy"]],
                    agent_command(profile, names, image, argv or [profile["backend"]], credential_dir, choice),
                    ["inspect", names["agent"]], ["start", "--attach", names["agent"]], ["inspect", names["agent"]],
                    ["rm", "--force", names["agent"]], ["logs", names["proxy"]],
                    *cleanup_commands(names)]
        for command in commands:
            prefix = choice[0] + "='<elided>' " if choice and command[0] == "create" and names["agent"] in command else ""
            print(prefix + shlex.join([redact(argument, secret_values()) for argument in ["docker", *command]]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "preflight", "run", "teardown"))
    parser.add_argument("--profile", required=True)
    parser.add_argument("--evidence")
    parser.add_argument("--state-dir")
    parser.add_argument("--max-evidence-age", type=float, default=3600)
    raw = list(sys.argv[1:] if argv is None else argv)
    split = raw.index("--") if "--" in raw else len(raw)
    args = parser.parse_args(raw[:split])
    agent = raw[split + 1:]
    try:
        profile = load_profile(args.profile)
        path = evidence_path(profile, args.evidence, args.state_dir)
        if args.action == "plan":
            plan(profile, path, agent, args.state_dir)
            return 0
        if args.action == "preflight":
            return preflight(profile, path, args.state_dir)
        if args.action == "run":
            return run(profile, path, agent, args.max_evidence_age, args.state_dir)
        return teardown(profile, path, args.state_dir)
    except Refused as error:
        result = {"error": str(error)}
        if error.stage:
            result["stage"] = error.stage
        if args.action == "preflight":
            result.update(enforced=False, failed_canaries={key: {"status": "inconclusive", "reason": "not_run"} for key in CANARIES})
        print(json.dumps(result), file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        # Never interpolate exception text: it may contain a credential or argv.
        print('{"error":"confinement_operation_failed"}', file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
