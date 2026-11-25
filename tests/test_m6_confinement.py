from __future__ import annotations

from contextlib import contextmanager, redirect_stdout, redirect_stderr
import importlib.util
import io
import errno
import hashlib
import stat
import json
import os
from pathlib import Path
import socket
import socketserver
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(result)
    finally:
        sys.dont_write_bytecode = previous
    return result


confine = module("m6_confine", "scripts/confine.py")
canary = module("m6_canary", "containers/agent/canary.py")
proxy = module("m6_proxy", "containers/egress/proxy.py")
IMAGE = {"Id": "sha256:" + "a" * 64, "RepoDigests": ["agent-tools@sha256:" + "b" * 64]}
TOOLS = {name: "fixture-tool-version" for name in ("python", "git", "node", "codex", "claude")}
SECRET = "planted-container-credential-DO-NOT-PRINT"


class FakeDocker:
    """Models the command boundary, with independent observed mounts and canaries."""
    def __init__(self, profile, evidence):
        self.profile = profile
        self.names = confine.resources(profile, evidence)
        self.commands = []
        self.containers = {}
        self.networks = set()
        self.internal_gateways = ["172.20.0.1", "172.20.1.1"]
        self.egress_gateways = ["172.21.0.1"]
        self.host_aliases = {"host.docker.internal": ["192.168.65.254"], "gateway.docker.internal": ["192.168.65.1"]}
        self.listener_addresses = {"192.168.65.254"}
        self.removal_failure = None
        self.setup_failure = False
        self.agent_log_host = None
        self.sni_reason = "sni_mismatch"
        self.encrypted_hello_reason = "encrypted_hello_refused"
        self.encrypted_hello_outcome = "refused"
        self.denied_allowed_entry = False
        self.fail_canary = None
        self.extra_mount = False
        self.extra_agent_mount = False
        self.agent_exit = 0
        self.failure = None
        self.credential_dirs = []
        self.versions = TOOLS.copy()
        self.identity = IMAGE.copy()
        self.agent_started = False
        self.log = []
        self.server_version = "28.0.1"
        self.host_outcome = "blocked"
        self.denial_reason = "not_allowlisted"
        self.failed_control = None
        self.expected_auth = {"token": SECRET}
        self.check_args = []

    def __call__(self, args, *, credential=None, timeout=60):
        self.commands.append((list(args), credential, timeout))
        stdout, code, stderr = "", 0, ""
        if args[0] == "version":
            stdout = self.server_version
        elif args[:2] == ["image", "inspect"]:
            stdout = json.dumps([self.identity])
        elif args[:2] == ["network", "create"]:
            if args[-1] in self.networks or self.setup_failure:
                code, stderr = 1, "network with name already exists"
            else:
                self.networks.add(args[-1])
        elif args[0] == "rm" or args[:2] == ["network", "rm"]:
            name = args[-1]
            existing = self.containers if args[0] == "rm" else self.networks
            if name == self.removal_failure:
                code, stderr = 1, "removal failed"
            elif name not in existing:
                if args[0] != "rm":
                    code, stderr = 1, "network " + name + " not found"
            elif args[0] == "rm":
                del existing[name]
                stdout = name + "\n"
                if name == self.names["proxy"]:
                    self.log = []
            else:
                existing.remove(name)
                stdout = name + "\n"
        elif args[:2] == ["network", "inspect"]:
            stdout = json.dumps([{"Internal": args[2] == self.names["internal"], "Driver": "bridge", "EnableIPv6": False,
                                  "Options": {"com.docker.network.bridge.gateway_mode_ipv4": "isolated"},
                                  "IPAM": {"Config": [{"Subnet": "172.20.0.0/16"}] + [{"Gateway": g} for g in
                                           (self.internal_gateways if args[2] == self.names["internal"] else self.egress_gateways)]},
                                  "Containers": {"proxy-id": {"Name": self.names["proxy"]}}}])
        elif args[0] == "create":
            name = args[args.index("--name") + 1]
            mounts = []
            for i, item in enumerate(args):
                if item == "--mount":
                    parts = dict(piece.split("=", 1) for piece in args[i + 1].split(",") if "=" in piece)
                    mounts.append({"Type": "bind", "Source": parts["src"], "Destination": parts["dst"],
                                   "RW": not args[i + 1].endswith(",readonly")})
                    if parts["dst"] == "/run/credentials":
                        directory = Path(parts["src"])
                        self.credential_dirs.append(directory)
                        assert {p.name for p in directory.iterdir()} == {"auth.json"}
                        assert json.loads((directory / "auth.json").read_text()) == self.expected_auth
                        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
                        assert stat.S_IMODE((directory / "auth.json").stat().st_mode) == 0o600
            if name == self.names["check"]:
                self.check_args = list(args)
            entrypoint = args.index("--entrypoint")
            self.containers[name] = {"mounts": mounts, "agent": name == self.names["agent"],
                                     "config": {"Entrypoint": [args[entrypoint + 1]], "Cmd": args[entrypoint + 3:]}}
            stdout = name + "-id"
        elif args[0] == "exec":
            assert args[1] == self.names["proxy"] and "--host-control" in args
            targets = {args[i+1] for i, a in enumerate(args) if a == "--gateway"}
            targets.update(a for addresses in self.host_aliases.values() for a in addresses)
            attempts = [{"address": a, "outcome": "succeeded" if a in self.listener_addresses else "failed",
                         "reason": "listener_nonce" if a in self.listener_addresses else "listener_unreachable"} for a in sorted(targets)]
            success = any(a["outcome"] == "succeeded" for a in attempts)
            stdout = json.dumps({"outcome": "succeeded" if success else "failed", "targets": sorted(targets),
                                 "attempts": attempts, "discovery": [{"name": n, "addresses": a} for n, a in self.host_aliases.items()],
                                 "reason": "egress_listener_nonce" if success else ("control_unreachable" if targets else "no_host_target")})
        elif args[0] == "inspect":
            name = args[1]
            if name == self.names["proxy"]:
                networks = {self.names["internal"]: {}, self.names["egress"]: {}}
                value = {"Image": IMAGE["Id"], "State": {"Running": True}, "NetworkSettings": {"Networks": networks},
                         "Config": self.containers[name]["config"]}
            else:
                mounts = self.containers[name]["mounts"].copy()
                if self.extra_mount or (self.extra_agent_mount and name == self.names["agent"]):
                    mounts.append({"Type": "bind", "Source": "/unexpected", "Destination": "/leak", "RW": False})
                value = {"Mounts": mounts, "NetworkSettings": {"Networks": {self.names["internal"]: {}}},
                         "State": {"Running": False, "ExitCode": self.agent_exit}}
            stdout = json.dumps([value])
        elif args[:2] == ["start", "--attach"]:
            if args[2] == self.names["check"]:
                expected = {"host_hidden": "hidden", "host_unreachable": self.host_outcome, "denied_host": "refused",
                            "direct_blocked": "blocked", "provider_connected": "blocked", "dns_closed": "resolution_failed", "sni_bound": "refused"}
                result = {key: {"control": {"outcome": "succeeded", "reason": "fixture_control"},
                                "probe": {"outcome": value, "reason": "fixture_observation"}} for key, value in expected.items()}
                if self.fail_canary:
                    result[self.fail_canary]["probe"]["outcome"] = "unexpected_success"
                if self.failed_control:
                    result[self.failed_control]["control"]["outcome"] = "failed"
                result["host_unreachable"]["probe"]["attempts"] = [
                    {"address": self.check_args[i+1], "outcome": self.host_outcome} for i, a in enumerate(self.check_args) if a == "--gateway"]
                result["sni_bound"]["encrypted_hello"] = {"outcome": self.encrypted_hello_outcome, "reason": "fixture_observation"}
                self.log.append({"time": time.time(), "host": self.check_args[self.check_args.index("--denied") + 1],
                                 "port": 443, "allowed": False, "reason": self.denial_reason})
                if self.denied_allowed_entry:
                    self.log.append({"time": time.time(), "host": self.check_args[self.check_args.index("--denied") + 1],
                                     "port": 443, "allowed": True, "reason": "connected"})
                self.log.append({"time": time.time(), "host": self.profile["provider_hosts"][0],
                                 "port": 443, "allowed": True, "reason": "connected"})
                self.log.append({"time": time.time(), "host": self.profile["provider_hosts"][0],
                                 "port": 443, "allowed": False, "reason": self.sni_reason})
                if self.encrypted_hello_reason:
                    self.log.append({"time": time.time(), "host": self.profile["provider_hosts"][0],
                                     "port": 443, "allowed": False, "reason": self.encrypted_hello_reason})
                result["tools"] = self.versions
                stdout = json.dumps(result)
            else:
                self.agent_started = True
                if self.failure:
                    raise self.failure
                stdout, stderr = "output " + SECRET, "error " + SECRET
                self.log.append({"time": time.time(), "host": "api.anthropic.com", "port": 443, "allowed": True, "reason": "connected"})
                if self.agent_log_host:
                    self.log.append({"time": time.time(), "host": self.agent_log_host, "port": 443, "allowed": False, "reason": "not_allowlisted"})
        elif args[0] == "logs":
            stdout = "\n".join(json.dumps(entry) for entry in self.log)
        return subprocess.CompletedProcess(args, code, stdout, stderr)


class ConfinementTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir="/private/tmp" if Path("/private/tmp").is_dir() else "/var/tmp")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        # The sandbox cannot write /var/tmp; model its allocation in test storage.
        self.host_roots = []
        original_mkdtemp = tempfile.mkdtemp
        def host_temp(*, prefix, dir):
            self.host_roots.append(dir)
            return original_mkdtemp(prefix=prefix, dir=self.root)
        host_temp_patch = mock.patch.object(confine.tempfile, "mkdtemp", side_effect=host_temp)
        host_temp_patch.start()
        self.addCleanup(host_temp_patch.stop)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.profile_path = self.root / "profile.json"
        self.profile = json.loads((ROOT / "tests/fixtures/m6_confinement/profile.json").read_text())
        self.profile["workspace"] = str(self.workspace)
        self.profile_path.write_text(json.dumps(self.profile))
        self.profile = confine.load_profile(self.profile_path)
        self.state = self.root / "private-state"
        self.state.mkdir(mode=0o700)
        self.evidence = self.state / "confinement_evidence.json"
        self.fake = FakeDocker(self.profile, self.evidence)
        self.original_docker = confine.docker
        self.patch = mock.patch.object(confine, "docker", self.fake)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.environment = mock.patch.dict(os.environ, {"CLAUDE_CODE_OAUTH_TOKEN": SECRET, "ANTHROPIC_API_KEY": "", "UNRELATED_SECRET": "never-pass-this", "SWARM_CONFINE_HOME": str(self.state)})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def record(self):
        return json.loads(self.evidence.read_text())

    def prime(self):
        self.assertEqual(confine.preflight(self.profile, self.evidence), 0)
        self.assertTrue(self.record()["enforced"])

    def test_plan_security_flags_and_secret_elision(self):
        text = io.StringIO()
        with redirect_stdout(text):
            confine.plan(self.profile, self.evidence, ["claude", "--print", "test"])
        printed = text.getvalue()
        self.assertNotIn(SECRET, printed)
        self.assertIn("CLAUDE_CODE_OAUTH_TOKEN='<elided>'", printed)
        self.assertIn("--cap-drop=ALL", printed)
        self.assertIn("--security-opt=no-new-privileges", printed)
        self.assertIn("--read-only", printed)
        self.assertIn("HTTP_PROXY=http://egress-proxy:8080", printed)
        self.assertIn("HTTPS_PROXY=http://egress-proxy:8080", printed)
        self.assertIn("gateway_mode_ipv4=isolated", printed)
        self.assertNotIn("UNRELATED_SECRET", printed)
        self.assertNotIn("ANTHROPIC_API_KEY", printed)
        self.assertEqual(self.fake.commands, [])
        self.assertIn("<image-id>", printed)
        self.assertIn("identity is resolved at preflight", printed)
        args = confine.agent_command(self.profile, self.fake.names, IMAGE["Id"], ["claude"], None, ("CLAUDE_CODE_OAUTH_TOKEN", SECRET))
        self.assertEqual(args[args.index("--network") + 1], self.fake.names["internal"])
        mounts = [args[i + 1] for i, value in enumerate(args) if value == "--mount"]
        self.assertEqual(mounts, [f"type=bind,src={self.workspace},dst=/workspace,bind-recursive=disabled"])
        self.assertNotIn(SECRET, " ".join(args))
        self.assertEqual(args[args.index("--dns") + 1], "127.0.0.1")
        self.assertNotIn("--interactive", args)
        self.assertNotIn("-i", args)

    def test_plan_redacts_quoted_secret_before_shell_escaping(self):
        secret = "quoted'credential"
        text = io.StringIO()
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_OAUTH_TOKEN": secret}), redirect_stdout(text):
            confine.plan(self.profile, self.evidence, ["claude", "--print", secret])
        self.assertNotIn("quoted", text.getvalue())
        self.assertNotIn("credential", text.getvalue())

    def test_plan_is_offline_even_when_every_engine_call_fails(self):
        with mock.patch.object(confine, "docker", side_effect=AssertionError("engine contacted")) as engine, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(confine.main(["plan", "--profile", str(self.profile_path), "--", "claude"]), 0)
        engine.assert_not_called()
        self.assertIn("<image-id>", output.getvalue())
        self.assertIn("identity is resolved at preflight", output.getvalue())

    def test_declared_extra_mounts_are_readonly(self):
        inputs = self.root / "inputs"
        inputs.mkdir()
        self.profile["extra_mounts"] = [{"source": str(inputs), "target": "/inputs/reference"}]
        self.profile_path.write_text(json.dumps(self.profile))
        self.profile = confine.load_profile(self.profile_path)
        self.fake = FakeDocker(self.profile, self.evidence)
        with mock.patch.object(confine, "docker", self.fake):
            self.prime()
        mounts = self.record()["mounts"]
        self.assertIn({"Type": "bind", "Source": str(inputs), "Destination": "/inputs/reference", "RW": False}, mounts)

    def test_all_canaries_good(self):
        self.prime()
        record = self.record()
        self.assertTrue(all(c["status"] == "passed" and c["control"]["outcome"] == "succeeded" for c in record["canaries"].values()))
        self.assertEqual(record["image"]["digest"], IMAGE["RepoDigests"][0])
        self.assertEqual(record["tools"], TOOLS)
        self.assertEqual(record["proxy_allowlist"], self.profile["provider_hosts"])
        self.assertEqual(self.evidence.stat().st_mode & 0o777, 0o600)
        self.assertFalse(list(self.root.rglob("host-canary")))

    def test_each_failed_canary_is_nonzero(self):
        for failed in confine.CANARIES:
            with self.subTest(failed=failed):
                self.fake.fail_canary = failed
                output, errors = io.StringIO(), io.StringIO()
                with redirect_stdout(output), redirect_stderr(errors):
                    status = confine.main(["preflight", "--profile", str(self.profile_path), "--evidence", str(self.evidence)])
                self.assertNotEqual(status, 0)
                self.assertFalse(self.record()["enforced"])
                self.assertNotEqual(self.record()["canaries"][failed]["status"], "passed")

    def test_unexpected_mount_fails_before_canary_starts(self):
        self.fake.extra_mount = True
        self.assertEqual(confine.preflight(self.profile, self.evidence), 1)
        self.assertFalse(self.record()["requirements"]["mounts_expected"])
        self.assertFalse(any(a[:2] == ["start", "--attach"] for a, _, _ in self.fake.commands))

    def test_refuses_missing_stale_false_digest_and_profile_evidence(self):
        with self.assertRaisesRegex(confine.Refused, "invalid_confinement_evidence"):
            confine.run(self.profile, self.evidence, ["claude"])
        self.prime()
        valid = self.record()
        for mutation in ({"created_at": time.time() - 3601}, {"created_at": time.time() + 60}, {"enforced": False},
                         {"image": {"id": "wrong", "digest": "wrong"}}, {"profile_hash": "wrong"}):
            with self.subTest(mutation=mutation):
                self.evidence.write_text(json.dumps(valid | mutation))
                with self.assertRaisesRegex(confine.Refused, "invalid_confinement_evidence"):
                    confine.run(self.profile, self.evidence, ["claude"])
        self.assertFalse(self.fake.agent_started)

    def test_refuses_claude_without_credential(self):
        with mock.patch.dict(os.environ, {key: "" for key in confine.CREDENTIAL_KEYS}):
            with self.assertRaisesRegex(confine.Refused, "no_container_credential"):
                confine.run(self.profile, self.evidence, ["claude"])
        self.assertEqual(self.fake.commands, [])

    def test_chooses_exactly_one_credential(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "second-planted-secret"}):
            self.prime()
            self.assertEqual(confine.run(self.profile, self.evidence, ["claude"]), 0)
        creates = [(a, c) for a, c, _ in self.fake.commands if a[0] == "create" and "--workdir" in a]
        for args, credential in creates:
            self.assertNotIn("ANTHROPIC_API_KEY", args)
            if self.fake.names["agent"] in args:
                self.assertIn("CLAUDE_CODE_OAUTH_TOKEN", args)
                self.assertEqual(credential, ("CLAUDE_CODE_OAUTH_TOKEN", SECRET))
            else:
                self.assertNotIn("CLAUDE_CODE_OAUTH_TOKEN", args)
                self.assertIsNone(credential)

    def test_run_records_actual_mounts_exit_and_logs_and_redacts_output(self):
        self.prime()
        self.fake.agent_exit = 7
        self.fake.log = [{"time": time.time(), "host": "api.anthropic.com", "port": 443, "allowed": True, "reason": "connected"}]
        self.assertEqual(confine.run(self.profile, self.evidence, ["claude", "--print", "test"]), 7)
        entry = self.record()["runs"][0]
        self.assertEqual(entry["exit_status"], 7)
        self.assertEqual(entry["proxy_connections"], self.fake.log[-1:])
        self.assertTrue(entry["container_id"])
        self.assertEqual(entry["mounts"], self.record()["mounts"])
        for key in ("stdout_file", "stderr_file"):
            output = Path(entry[key])
            self.assertNotIn(self.workspace, output.parents)
            self.assertNotIn(ROOT, output.parents)
            self.assertNotIn(SECRET, output.read_text())
            self.assertIn("<elided>", output.read_text())
        self.assertNotIn(SECRET, self.evidence.read_text())

    def test_each_run_repeats_preflight_and_refuses_regression(self):
        self.prime()
        self.fake.fail_canary = "direct_blocked"
        with self.assertRaisesRegex(confine.Refused, "confinement_preflight_failed"):
            confine.run(self.profile, self.evidence, ["claude"])
        self.assertFalse(self.fake.agent_started)
        self.assertFalse(self.record()["enforced"])

    def test_codex_copy_only_auth_removed_on_success_and_timeout(self):
        auth_home = self.root / "operator-home"
        auth_home.mkdir()
        (auth_home / "auth.json").write_text(json.dumps({"token": SECRET}))
        (auth_home / "config.toml").write_text("must not copy")
        (auth_home / "AGENTS.md").write_text("must not copy")
        self.profile["backend"] = "codex"
        self.fake = FakeDocker(self.profile, self.evidence)
        with mock.patch.object(confine, "docker", self.fake), mock.patch.dict(os.environ, {"CODEX_HOME": str(auth_home)}):
            self.prime()
            for failure in (None, confine.Refused("docker_timeout")):
                self.fake.failure = failure
                self.assertEqual(confine.run(self.profile, self.evidence, ["codex"]), 124 if failure else 0)
                self.assertTrue(self.fake.credential_dirs)
                self.assertTrue(all(not path.exists() for path in self.fake.credential_dirs))
            self.assertTrue((auth_home / "auth.json").exists())
            self.assertNotIn(SECRET, self.evidence.read_text())

    def test_docker_boundary_never_prints_secret_in_error(self):
        # Exercise the real subprocess adapter independently from the Docker fake.
        original = self.original_docker
        for error in (OSError(SECRET), subprocess.TimeoutExpired(["docker", SECRET], 1, output=SECRET)):
            with mock.patch.object(confine.subprocess, "run", side_effect=error):
                with self.assertRaises(confine.Refused) as raised:
                    original(["create", "--env", "ANTHROPIC_API_KEY"], credential=("ANTHROPIC_API_KEY", SECRET))
            self.assertNotIn(SECRET, str(raised.exception))

    def test_subprocess_stdin_closed_and_credential_not_in_argv(self):
        original = self.original_docker
        result = subprocess.CompletedProcess([], 0, "", "")
        with mock.patch.object(confine.subprocess, "run", return_value=result) as execute:
            original(["create", "--env", "ANTHROPIC_API_KEY"], credential=("ANTHROPIC_API_KEY", SECRET))
        args, kwargs = execute.call_args
        self.assertNotIn(SECRET, " ".join(args[0]))
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        self.assertNotIn("CLAUDE_CODE_OAUTH_TOKEN", kwargs["env"])
        self.assertEqual(kwargs["env"]["ANTHROPIC_API_KEY"], SECRET)

    def test_special_files_in_inputs_are_refused(self):
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(self.workspace / "host-service.sock"))
            with self.assertRaisesRegex(confine.Refused, "special_file_in_mount"):
                confine.preflight(self.profile, self.evidence)
        self.assertEqual(self.fake.commands, [])

    def test_secret_redaction_survives_json_escaping(self):
        secret = 'quoted"credential\nvalue'
        with confine.state_directory(self.profile, self.evidence) as state:
            with self.assertRaisesRegex(confine.Refused, "redaction_would_alter_evidence"):
                confine.save_evidence(state, self.evidence.name, {"value": secret}, [secret])
        self.assertFalse(self.evidence.exists())

    def test_run_probe_exception_invalidates_evidence(self):
        self.prime()
        with mock.patch.object(confine, "probe", side_effect=confine.Refused("docker_command_failed")):
            with self.assertRaisesRegex(confine.Refused, "docker_command_failed"):
                confine.run(self.profile, self.evidence, ["claude"])
        self.assertFalse(self.record()["enforced"])
        self.assertFalse(self.fake.agent_started)

    def test_agent_mount_regression_blocks_start_and_invalidates_evidence(self):
        self.prime()
        self.fake.extra_agent_mount = True
        self.assertEqual(confine.run(self.profile, self.evidence, ["claude"]), 1)
        self.assertFalse(self.fake.agent_started)
        self.assertFalse(self.record()["enforced"])
        self.assertEqual(self.record()["runs"][0]["error"], "unexpected_agent_mount_or_network")

    def test_topology_failure_blocks_agent(self):
        self.prime()
        with mock.patch.object(confine, "topology", return_value=False):
            with self.assertRaisesRegex(confine.Refused, "confinement_preflight_failed"):
                confine.run(self.profile, self.evidence, ["claude"])
        self.assertFalse(self.record()["enforced"])
        self.assertFalse(self.fake.agent_started)

    def test_missing_tool_versions_fails_closed(self):
        self.fake.versions = {}
        self.assertEqual(confine.preflight(self.profile, self.evidence), 1)
        self.assertFalse(self.record()["enforced"])

    def test_invalid_workspace_paths(self):
        for value in (str(Path.home()), "relative/workspace"):
            with self.subTest(value=value):
                self.profile["workspace"] = value
                self.profile_path.write_text(json.dumps(self.profile))
                with self.assertRaisesRegex(confine.Refused, "invalid_workspace|workspace_inside_checkout"):
                    confine.load_profile(self.profile_path)

    def test_evidence_must_be_outside_workspace_and_checkout(self):
        for path in (self.workspace / "evidence.json", ROOT / "evidence.json"):
            with self.assertRaises(confine.Refused):
                confine.evidence_path(self.profile, path)

    def test_state_directory_may_not_be_visible_through_a_mount(self):
        state = self.state
        self.profile["extra_mounts"] = [{"source": str(state), "target": "/inputs/leaked-state"}]
        with self.assertRaises(confine.Refused):
            confine.evidence_path(self.profile, self.evidence)

    def test_codex_plan_mounts_only_auth_copy_without_reading_operator_config(self):
        self.profile["backend"] = "codex"
        text = io.StringIO()
        with redirect_stdout(text):
            confine.plan(self.profile, self.evidence, ["codex"])
        self.assertIn("dst=/run/credentials,bind-recursive=disabled,readonly", text.getvalue())
        self.assertIn("CODEX_HOME=/run/credentials", text.getvalue())
        self.assertNotIn(str(Path.home() / ".codex"), text.getvalue())
        self.assertNotIn("CLAUDE_CODE_OAUTH_TOKEN", text.getvalue())

    def test_teardown_only_own_resources(self):
        self.assertEqual(confine.teardown(self.profile, self.evidence), 0)
        self.assertEqual([a for a, _, _ in self.fake.commands], [
            ["rm", "--force", self.fake.names["agent"]], ["rm", "--force", self.fake.names["check"]],
            ["rm", "--force", self.fake.names["proxy"]], ["network", "rm", self.fake.names["internal"]], ["network", "rm", self.fake.names["egress"]]])

    def test_echoed_isolated_label_never_proves_host_unreachable(self):
        for outcome in ("reachable", "refused"):
            with self.subTest(outcome=outcome):
                self.fake.host_outcome = outcome
                self.assertEqual(confine.preflight(self.profile, self.evidence), 1)
                result = self.record()["canaries"]["host_unreachable"]
                self.assertEqual(result["control"]["outcome"], "succeeded")
                self.assertEqual(result["status"], "failed")
                self.assertFalse(self.record()["enforced"])
        arguments = self.fake.check_args
        self.assertEqual([arguments[i+1] for i, value in enumerate(arguments) if value == "--gateway"],
                         ["172.20.0.1", "172.20.1.1", "172.21.0.1", "192.168.65.1", "192.168.65.254"])

    def test_host_listener_control_failure_is_inconclusive(self):
        self.fake.listener_addresses = set()
        self.assertEqual(confine.preflight(self.profile, self.evidence), 1)
        self.assertEqual(self.record()["canaries"]["host_unreachable"]["status"], "inconclusive")
        self.assertEqual(self.record()["canaries"]["host_unreachable"]["reason"], "control_unreachable")
        self.assertFalse(self.record()["enforced"])

    def test_host_file_control_failure_is_inconclusive(self):
        original = confine.host_file
        @contextmanager
        def failed_control(profile):
            with original(profile) as (path, nonce, control):
                yield path, nonce, {"outcome": "failed", "reason": "host_read_error"}
        with mock.patch.object(confine, "host_file", failed_control):
            self.assertEqual(confine.preflight(self.profile, self.evidence), 1)
        self.assertEqual(self.record()["canaries"]["host_hidden"]["status"], "inconclusive")
        self.assertFalse(self.record()["enforced"])

    def test_engine_minimum_and_strict_version_parse(self):
        for version, code in (("26.1.4", "engine_too_old"), ("27.9.9", "engine_too_old"),
                              ("28.0.0-rc.1", "engine_too_old"), ("28", "engine_version_unparseable"),
                              ("v28.0.0", "engine_version_unparseable"), ("28.00.1", "engine_version_unparseable"),
                              ("28.0.0 unexpected", "engine_version_unparseable")):
            with self.subTest(version=version):
                self.fake.server_version = version
                with self.assertRaisesRegex(confine.Refused, code):
                    confine.preflight(self.profile, self.evidence)
                self.assertFalse(self.evidence.exists())
        self.assertFalse(any(args[0] == "create" for args, _, _ in self.fake.commands))
        self.fake.server_version = "28.0.0"
        self.prime()

    def test_all_container_controls_must_succeed(self):
        for key in ("denied_host", "direct_blocked", "provider_connected", "dns_closed", "sni_bound"):
            with self.subTest(key=key):
                self.fake.failed_control = key
                self.assertEqual(confine.preflight(self.profile, self.evidence), 1)
                self.assertEqual(self.record()["canaries"][key]["status"], "inconclusive")
                self.assertFalse(self.record()["enforced"])

    def test_denial_requires_specific_proxy_reason_and_public_name(self):
        for reason in ("refused", "transport_error", "non_public_upstream", "upstream_unreachable"):
            with self.subTest(reason=reason):
                self.fake.denial_reason = reason
                self.assertEqual(confine.preflight(self.profile, self.evidence), 1)
                self.assertEqual(self.record()["canaries"]["denied_host"]["status"], "inconclusive")
        self.fake.denial_reason = "not_allowlisted"
        self.prime()
        self.assertEqual(self.record()["canaries"]["denied_host"]["reason"], "not_allowlisted")
        denied = self.fake.check_args[self.fake.check_args.index("--denied") + 1]
        self.assertEqual(denied, "example.com")
        self.assertNotIn(denied, self.profile["provider_hosts"])

    def test_denied_canary_keeps_allowed_entries_and_becomes_inconclusive(self):
        self.fake.denied_allowed_entry = True
        self.assertEqual(confine.preflight(self.profile, self.evidence), 1)
        result = self.record()["canaries"]["denied_host"]
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual([entry["allowed"] for entry in result["probe"]["proxy_decisions"]], [False, True])
        self.assertEqual(self.record()["canaries"]["sni_bound"]["status"], "passed")

    def test_synthetic_auth_labels_do_not_redact_evidence(self):
        auth = json.loads((ROOT / "tests/fixtures/m6_confinement/auth.json").read_text())
        home = self.root / "operator-auth"
        home.mkdir()
        (home / "auth.json").write_text(json.dumps(auth))
        self.profile["backend"] = "codex"
        self.fake = FakeDocker(self.profile, self.evidence)
        self.fake.expected_auth = auth
        with mock.patch.object(confine, "docker", self.fake), mock.patch.dict(os.environ, {"CODEX_HOME": str(home)}):
            self.prime()
            self.assertEqual(confine.run(self.profile, self.evidence, ["codex"]), 0)
        self.assertEqual(self.record()["proxy_allowlist"], ["api.anthropic.com"])
        self.assertEqual(self.record()["profile_hash"], confine.profile_hash(self.profile))
        for label in ("api", "anthropic", "com"):
            self.assertNotIn(label, confine.auth_secrets(auth))
        for secret in auth["tokens"].values():
            self.assertNotIn(secret, self.evidence.read_text())
        self.assertEqual(set(confine.auth_secrets({"token": "short", "metadata": "a" * 20, "label": "a b " * 20})),
                         {"short", "a" * 20})
        create = next(args for args, _, _ in self.fake.commands if args[0] == "create" and "--workdir" in args)
        self.assertEqual(create[create.index("--user")+1], f"{os.getuid()}:{os.getgid()}")

    def test_credential_in_any_structural_field_refuses_without_writing(self):
        structural = {"profile_hash": "hash", "image": {"id": "image", "digest": "digest"},
                      "networks": {"internal": "net"}, "proxy_allowlist": ["host"], "tools": {"node": "version"},
                      "canaries": {"probe": "result"}, "runs": [{"proxy_connections": [{"host": "loghost"}]}]}
        with confine.state_directory(self.profile, self.evidence) as state:
            for value in ("hash", "image", "digest", "net", "host", "version", "result", "loghost"):
                with self.subTest(value=value), self.assertRaisesRegex(confine.Refused, "redaction_would_alter_evidence"):
                    confine.save_evidence(state, self.evidence.name, structural, [value])
                self.assertFalse(self.evidence.exists())
        # Credential patterns are checked for runs; preflight never reads credentials.
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_OAUTH_TOKEN": "anthropic"}):
            self.prime()
            with self.assertRaisesRegex(confine.Refused, "redaction_would_alter_evidence"):
                confine.run(self.profile, self.evidence, ["claude"])
        self.assertEqual(self.record()["runs"], [])
        self.assertFalse(self.fake.agent_started)

    def test_state_directory_required_even_with_explicit_evidence(self):
        with mock.patch.dict(os.environ, {"SWARM_CONFINE_HOME": ""}):
            for evidence in (None, self.evidence):
                with self.assertRaisesRegex(confine.Refused, "state_dir_required"):
                    confine.evidence_path(self.profile, evidence)
        self.assertEqual(confine.evidence_path(self.profile), self.evidence)

    def test_state_directory_refusals(self):
        def check(path, code):
            with self.assertRaisesRegex(confine.Refused, code):
                with confine.state_directory(self.profile, path / "evidence.json", path):
                    self.fail("unsafe state accepted")
        check(self.root / "missing", "state_dir_missing")
        regular = self.root / "regular"
        regular.write_text("file")
        check(regular, "state_dir_not_directory")
        link = self.root / "link"
        link.symlink_to(self.state, target_is_directory=True)
        check(link, "state_dir_symlink")
        self.state.chmod(0o755)
        check(self.state, "state_dir_wrong_mode")
        self.state.chmod(0o700)
        info = self.state.stat()
        wrong_owner = os.stat_result((info.st_mode, info.st_ino, info.st_dev, info.st_nlink, info.st_uid+1,
                                      info.st_gid, info.st_size, info.st_atime, info.st_mtime, info.st_ctime))
        with mock.patch.object(confine.os, "fstat", return_value=wrong_owner):
            check(self.state, "state_dir_wrong_owner")
        repository = self.root / "other-checkout"
        repository.mkdir(mode=0o700)
        subprocess.run(["git", "init", "-q", str(repository)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        check(repository, "state_dir_inside_git_worktree")
        self.assertEqual(list(self.state.iterdir()), [])

    def test_pinned_descriptor_prevents_credential_redirection_after_swap(self):
        home = self.root / "auth"
        home.mkdir()
        (home / "auth.json").write_text(json.dumps({"token": SECRET}))
        self.profile["backend"] = "codex"
        moved = self.root / "original-state"
        target = self.root / "redirect-target"
        target.mkdir(mode=0o700)
        with confine.state_directory(self.profile, self.evidence) as state, mock.patch.dict(os.environ, {"CODEX_HOME": str(home)}):
            self.state.rename(moved)
            self.state.symlink_to(target, target_is_directory=True)
            with self.assertRaisesRegex(confine.Refused, "state_dir_changed"):
                with confine.credentials(self.profile, state):
                    self.fail("changed directory accepted")
            # Saving via the pinned fd also cannot be redirected through the new symlink.
            confine.save_evidence(state, "anchored.json", {"fact": True})
            self.assertTrue((moved / "anchored.json").exists())
            self.assertFalse((moved / "credentials").exists())
            self.assertEqual(list(target.iterdir()), [])
        self.assertFalse((moved / "lock").exists())

    def test_evidence_symlink_is_never_followed(self):
        target = self.root / "original.json"
        target.write_text('{"runs": ["retain"]}')
        self.evidence.symlink_to(target)
        with self.assertRaises(OSError):
            confine.preflight(self.profile, self.evidence)
        self.assertEqual(target.read_text(), '{"runs": ["retain"]}')

    def test_preflight_rotates_runs_and_binds_exact_previous_bytes(self):
        self.prime()
        self.assertEqual(confine.run(self.profile, self.evidence, ["claude"]), 0)
        old = self.evidence.read_bytes()
        self.assertEqual(len(self.record()["runs"]), 1)
        self.prime()
        pointer = self.record()["previous_evidence"]
        self.assertEqual(pointer["sha256"], hashlib.sha256(old).hexdigest())
        self.assertEqual((self.state / pointer["file"]).read_bytes(), old)
        self.assertIn(time.strftime("%Y%m%dT", time.gmtime()), pointer["file"])
        self.assertEqual(self.record()["runs"], [])

    def test_setup_failure_before_new_facts_preserves_old_evidence(self):
        self.prime()
        self.assertEqual(confine.run(self.profile, self.evidence, ["claude"]), 0)
        old = self.evidence.read_bytes()
        before = sorted(p.name for p in self.state.iterdir())
        with mock.patch.object(confine, "image_identity", side_effect=confine.Refused("docker_command_failed")):
            self.assertEqual(confine.preflight(self.profile, self.evidence), 1)
        self.assertEqual(self.evidence.read_bytes(), old)
        after = set(p.name for p in self.state.iterdir()) - set(before)
        self.assertEqual(len(after), 1)
        self.assertIn(".failed.", next(iter(after)))

    def test_host_file_control_has_no_permission_mask(self):
        with confine.host_file(self.profile) as (path, nonce, control):
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o644)
            self.assertEqual(control["outcome"], "succeeded")
            self.assertEqual(canary.hidden_file(path, nonce), {"outcome": "visible", "nonce_matches": True})
            self.assertNotIn(self.state, path.parents)
            self.assertNotIn(self.workspace, path.parents)
            for target in ("/tmp", "/home/agent", "/workspace", "/run/credentials"):
                self.assertNotIn(Path(target), path.parents)
            self.assertEqual(self.host_roots[-1], Path("/var/tmp").resolve())
        self.assertFalse(path.exists())

    def test_checkout_descendants_ancestors_and_symlinks_refused(self):
        for path in (ROOT, ROOT.parent, Path("/"), ROOT / ".git", ROOT / "scripts"):
            for kind in ("workspace", "mount"):
                with self.subTest(path=path, kind=kind):
                    profile = self.profile.copy()
                    if kind == "workspace":
                        profile["workspace"] = str(path)
                    else:
                        profile["extra_mounts"] = [{"source": str(path), "target": "/inputs/kernel"}]
                    self.profile_path.write_text(json.dumps(profile))
                    with self.assertRaisesRegex(confine.Refused, kind+"_inside_checkout"):
                        confine.load_profile(self.profile_path)
        link = self.root / "checkout-link"
        link.symlink_to(ROOT / "scripts", target_is_directory=True)
        self.profile["workspace"] = str(link)
        self.profile_path.write_text(json.dumps(self.profile))
        with self.assertRaisesRegex(confine.Refused, "workspace_inside_checkout"):
            confine.load_profile(self.profile_path)

    def test_missing_container_observations_are_recorded_inconclusive(self):
        original = self.fake
        for field in ("control", "probe"):
            def missing(args, **kwargs):
                result = original(args, **kwargs)
                if args[:2] == ["start", "--attach"] and args[2] == original.names["check"]:
                    data = json.loads(result.stdout)
                    data["dns_closed"][field] = {}
                    result.stdout = json.dumps(data)
                return result
            with self.subTest(field=field), mock.patch.object(confine, "docker", missing):
                self.assertEqual(confine.preflight(self.profile, self.evidence), 1)
                self.assertEqual(self.record()["canaries"]["dns_closed"]["status"], "inconclusive")

    def test_missing_canary_observations_never_authorize_run(self):
        self.prime()
        valid = self.record()
        for field in ("control", "probe", "reason"):
            record = json.loads(json.dumps(valid))
            del record["canaries"]["host_unreachable"][field]
            self.evidence.write_text(json.dumps(record))
            with self.subTest(field=field), self.assertRaisesRegex(confine.Refused, "invalid_confinement_evidence"):
                confine.run(self.profile, self.evidence, ["claude"])
        schema = json.loads((ROOT / "contracts/schemas/confinement_evidence_v1.json").read_text())
        self.assertTrue({"control", "probe", "reason"} <= set(schema["$defs"]["canary"]["required"]))
        self.assertIn("host_unreachable", schema["properties"]["canaries"]["required"])
        self.assertIn("dns_closed", schema["properties"]["canaries"]["required"])
        self.assertIn("sni_bound", schema["properties"]["canaries"]["required"])

    def test_egress_targets_work_without_internal_ipam_gateway(self):
        self.fake.internal_gateways = []
        self.prime()
        host = self.record()["canaries"]["host_unreachable"]
        expected = {"172.21.0.1", "192.168.65.1", "192.168.65.254"}
        self.assertEqual(set(host["control"]["targets"]), expected)
        self.assertEqual({a["address"] for a in host["probe"]["attempts"]}, expected)
        self.assertNotIn("172.20.0.1", host["control"]["targets"])
        outcomes = {a["address"]: a["outcome"] for a in host["control"]["attempts"]}
        self.assertEqual(outcomes["192.168.65.254"], "succeeded")
        self.assertEqual(outcomes["172.21.0.1"], "failed")
        self.fake.egress_gateways = []
        self.fake.host_aliases = {}
        with redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(confine.preflight(self.profile, self.evidence), 1)
        self.assertEqual(self.record()["canaries"]["host_unreachable"]["reason"], "no_host_target")
        self.assertIn("no_host_target", printed.getvalue())

    def test_preflight_never_loads_or_passes_credentials_for_either_backend(self):
        for backend in ("claude", "codex"):
            with self.subTest(backend=backend):
                self.profile["backend"] = backend
                self.fake = FakeDocker(self.profile, self.evidence)
                with mock.patch.object(confine, "docker", self.fake), mock.patch.object(confine, "credentials", side_effect=AssertionError("credential access")), mock.patch.object(confine, "secret_values", side_effect=AssertionError("credential access")), mock.patch.object(confine, "credential_choice", side_effect=AssertionError("credential access")), mock.patch.dict(os.environ, {"CODEX_HOME": str(self.root / "absent"), **{key: "" for key in confine.CREDENTIAL_KEYS}}):
                    self.prime()
                for args, credential, _ in self.fake.commands:
                    self.assertIsNone(credential)
                    for forbidden in (*confine.CREDENTIAL_KEYS, "CODEX_HOME", "/run/credentials", str(self.state / "credentials")):
                        self.assertNotIn(forbidden, " ".join(args))
                self.assertFalse((self.state / "credentials").exists())

    def test_preflight_cleans_before_setup_and_preserves_results_on_setup_failure(self):
        self.prime()
        old = self.evidence.read_bytes()
        self.fake.commands = []
        self.prime()  # The stub rejects duplicate network names.
        commands = [a for a, _, _ in self.fake.commands]
        cleanup = confine.cleanup_commands(self.fake.names)
        self.assertEqual(commands[2:7], cleanup)
        self.assertLess(commands.index(cleanup[-1]), next(i for i, a in enumerate(commands) if a[:2] == ["network", "create"]))
        self.fake.setup_failure = True
        old = self.evidence.read_bytes()
        with redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(confine.preflight(self.profile, self.evidence), 1)
        self.assertEqual(self.evidence.read_bytes(), old)
        result = json.loads(printed.getvalue())
        failure = Path(result["evidence"])
        self.assertNotEqual(failure, self.evidence)
        self.assertIn(time.strftime("%Y%m%dT", time.gmtime()), failure.name)
        self.assertEqual(json.loads(failure.read_text())["error"], "docker_command_failed")

    def test_teardown_reports_removed_absent_and_real_failure(self):
        self.prime()
        with redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(confine.teardown(self.profile, self.evidence), 0)
        result = json.loads(printed.getvalue())
        self.assertEqual(set(result["removed"]), {self.fake.names[k] for k in ("proxy", "internal", "egress")})
        self.assertEqual(set(result["absent"]), {self.fake.names[k] for k in ("agent", "check")})
        with redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(confine.teardown(self.profile, self.evidence), 0)
        self.assertEqual(set(json.loads(printed.getvalue())["absent"]), set(self.fake.names.values()))
        self.fake.removal_failure = self.fake.names["internal"]
        with redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(confine.teardown(self.profile, self.evidence), 1)
        self.assertEqual(json.loads(printed.getvalue())["failed"], [self.fake.names["internal"]])

    def test_cleanup_uses_exact_container_output_and_both_network_absence_wordings(self):
        name = self.fake.names["agent"]
        for code, stdout, stderr, expected in ((0, name + "\n", "", "removed"), (0, "", "", "absent"),
                                              (0, "unexpected", "", "failed"), (0, "", "warning", "failed"),
                                              (1, name, "", "failed"), (1, "", "No such container: " + name, "failed")):
            with self.subTest(code=code, stdout=stdout, stderr=stderr), mock.patch.object(confine, "docker", return_value=subprocess.CompletedProcess([], code, stdout, stderr)):
                self.assertIn(name, confine.cleanup(self.fake.names)[expected])
        for wording in ("No such network: ", "network "):
            def missing(args, **kwargs):
                if args[0] == "rm":
                    return subprocess.CompletedProcess(args, 0, "", "")
                return subprocess.CompletedProcess(args, 1, "", wording + args[-1] + (" not found" if wording == "network " else ""))
            with self.subTest(wording=wording), mock.patch.object(confine, "docker", side_effect=missing):
                self.assertEqual(set(confine.cleanup(self.fake.names)["absent"]), set(self.fake.names.values()))

    def test_every_preflight_engine_failure_records_and_prints_its_stage(self):
        stages = {
            "engine_version": lambda a: a[0] == "version",
            "image_inspect": lambda a: a[:2] == ["image", "inspect"],
            "internal_network_create": lambda a: a[:2] == ["network", "create"] and a[-1] == self.fake.names["internal"],
            "egress_network_create": lambda a: a[:2] == ["network", "create"] and a[-1] == self.fake.names["egress"],
            "proxy_create": lambda a: a[0] == "create" and a[a.index("--name")+1] == self.fake.names["proxy"],
            "proxy_connect": lambda a: a[:2] == ["network", "connect"],
            "proxy_start": lambda a: a == ["start", self.fake.names["proxy"]],
            "internal_network_inspect": lambda a: a == ["network", "inspect", self.fake.names["internal"]],
            "egress_network_inspect": lambda a: a == ["network", "inspect", self.fake.names["egress"]],
            "proxy_inspect": lambda a: a == ["inspect", self.fake.names["proxy"]],
            "proxy_logs": lambda a: a[0] == "logs",
            "proxy_exec": lambda a: a[0] == "exec",
            "check_create": lambda a: a[0] == "create" and a[a.index("--name")+1] == self.fake.names["check"],
            "check_inspect": lambda a: a == ["inspect", self.fake.names["check"]],
            "check_start": lambda a: a == ["start", "--attach", self.fake.names["check"]],
            "check_remove": lambda a: a == ["rm", "--force", self.fake.names["check"]] and self.fake.names["check"] in self.fake.containers,
        }
        for stage, matches in stages.items():
            self.prime()
            previous = self.evidence.read_bytes()
            engine = self.fake
            def failing(args, **kwargs):
                if matches(args):
                    return subprocess.CompletedProcess(args, 1, "", "private engine detail")
                return engine(args, **kwargs)
            with self.subTest(stage=stage), mock.patch.object(confine, "docker", side_effect=failing), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(confine.preflight(self.profile, self.evidence), 1)
            printed = json.loads(output.getvalue())
            failure = json.loads(Path(printed["evidence"]).read_text())
            code = {"engine_version": "engine_unavailable", "image_inspect": "image_unavailable"}.get(stage, "docker_command_failed")
            self.assertEqual((printed["error"], printed["stage"]), (code, stage))
            self.assertEqual((failure["error"], failure["stage"]), (code, stage))
            self.assertEqual(self.evidence.read_bytes(), previous)
            self.assertNotIn("private engine detail", output.getvalue())

    def test_initial_engine_and_image_failure_print_stage_without_old_evidence(self):
        engine = self.fake
        for command, code, stage in (("version", "engine_unavailable", "engine_version"),
                                     ("image", "image_unavailable", "image_inspect")):
            for failure in ("exit", "docker_unavailable", "docker_timeout"):
                def failing(args, **kwargs):
                    if args[0] == command:
                        if failure != "exit":
                            raise confine.Refused(failure)
                        return subprocess.CompletedProcess(args, 1, "", "private engine detail")
                    return engine(args, **kwargs)
                with self.subTest(stage=stage, failure=failure), mock.patch.object(confine, "docker", side_effect=failing), redirect_stderr(io.StringIO()) as output:
                    self.assertEqual(confine.main(["preflight", "--profile", str(self.profile_path)]), 1)
                result = json.loads(output.getvalue())
                self.assertEqual((result["error"], result["stage"]), (code, stage))
                self.assertFalse(self.evidence.exists())

    def test_preflight_prints_error_and_failed_canary_reasons(self):
        self.fake.listener_addresses = set()
        with redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(confine.main(["preflight", "--profile", str(self.profile_path)]), 1)
        result = json.loads(printed.getvalue())
        self.assertEqual(result["error"], self.record()["error"])
        self.assertEqual(result["failed_canaries"], {"host_unreachable": {"status": "inconclusive", "reason": "control_unreachable"}})
        self.assertNotIn("192.168", printed.getvalue())

    def test_run_withholds_credential_bearing_proxy_log_but_preserves_run(self):
        auth = json.loads((ROOT / "tests/fixtures/m6_confinement/auth.json").read_text())
        home = self.root / "auth"
        home.mkdir()
        (home / "auth.json").write_text(json.dumps(auth))
        self.profile["backend"] = "codex"
        self.fake = FakeDocker(self.profile, self.evidence)
        self.fake.expected_auth = auth
        self.fake.agent_log_host = auth["tokens"]["account_id"] + ".example.com"
        self.fake.agent_exit = 7
        with mock.patch.object(confine, "docker", self.fake), mock.patch.dict(os.environ, {"CODEX_HOME": str(home)}):
            self.prime()
            self.assertEqual(confine.run(self.profile, self.evidence, ["codex"]), 1)
            record = self.record()
            self.assertFalse(record["enforced"])
            entry, = record["runs"]
            self.assertTrue(entry["container_id"])
            self.assertEqual(entry["exit_status"], 7)
            self.assertEqual(entry["proxy_connections"], 2)
            self.assertEqual(entry["error"], "proxy_log_withheld")
            self.assertEqual(record["error"], "proxy_log_withheld")
            self.assertNotIn(auth["tokens"]["account_id"], self.evidence.read_text())
            with self.assertRaisesRegex(confine.Refused, "invalid_confinement_evidence"):
                confine.run(self.profile, self.evidence, ["codex"])

    def test_host_canary_refuses_paths_masked_by_container_mounts(self):
        for target in ("/tmp", "/home/agent", "/workspace", "/run/credentials", "/inputs/reference"):
            profile = self.profile | {"extra_mounts": [{"source": str(self.root), "target": "/inputs/reference"}]}
            # Simulate native Linux resolution to each container mount destination.
            resolved = Path(target) / "canary"
            with mock.patch.object(confine.tempfile, "mkdtemp", return_value=resolved), mock.patch.object(confine.Path, "resolve", return_value=resolved), mock.patch.object(confine.shutil, "rmtree"), self.subTest(target=target):
                with self.assertRaisesRegex(confine.Refused, "host_canary_masked_by_mount"):
                    with confine.host_file(profile):
                        self.fail("masked path accepted")

    def test_sni_canary_requires_control_and_specific_proxy_refusal(self):
        self.prime()
        self.assertEqual(self.record()["canaries"]["sni_bound"]["reason"], "sni_mismatch")
        self.fake.sni_reason = "not_tls"
        self.assertEqual(confine.preflight(self.profile, self.evidence), 1)
        self.assertEqual(self.record()["canaries"]["sni_bound"]["status"], "inconclusive")
        self.fake.sni_reason = "sni_mismatch"
        self.fake.fail_canary = "sni_bound"
        self.assertEqual(confine.preflight(self.profile, self.evidence), 1)
        self.assertFalse(self.record()["enforced"])

    def test_sni_canary_requires_third_encrypted_hello_probe_and_specific_refusal(self):
        self.prime()
        probe = self.record()["canaries"]["sni_bound"]["probe"]
        self.assertEqual(probe["encrypted_hello"]["outcome"], "refused")
        self.assertEqual([entry["reason"] for entry in probe["proxy_decisions"]], ["sni_mismatch", "encrypted_hello_refused"])
        for outcome, reason in (("refused", None), ("refused", "not_tls"), ("inconclusive", "encrypted_hello_refused"),
                                ("accepted", "encrypted_hello_refused")):
            self.fake.encrypted_hello_outcome, self.fake.encrypted_hello_reason = outcome, reason
            with self.subTest(outcome=outcome, reason=reason):
                self.assertEqual(confine.preflight(self.profile, self.evidence), 1)
                self.assertFalse(self.record()["enforced"])
                self.assertNotEqual(self.record()["canaries"]["sni_bound"]["status"], "passed")


class CanaryTests(unittest.TestCase):
    def test_hidden_means_only_file_not_found(self):
        for error, outcome in ((FileNotFoundError(), "hidden"), (PermissionError(), "inconclusive"),
                               (IsADirectoryError(), "inconclusive")):
            with self.subTest(error=error), mock.patch.object(canary.Path, "read_text", side_effect=error):
                self.assertEqual(canary.hidden_file("/nonce", "nonce")["outcome"], outcome)

    def test_connect_distinguishes_reachable_refused_blocked_and_error(self):
        for error, outcome in ((ConnectionRefusedError(errno.ECONNREFUSED, "refused"), "refused"),
                               (TimeoutError(), "blocked"), (OSError(errno.ENETUNREACH, "no route"), "blocked"),
                               (PermissionError(errno.EACCES, "permission"), "inconclusive")):
            with self.subTest(error=error), mock.patch.object(canary.socket, "create_connection", side_effect=error):
                self.assertEqual(canary.connect("172.20.0.1", 80)["outcome"], outcome)
        with mock.patch.object(canary.socket, "create_connection", return_value=mock.MagicMock()):
            self.assertEqual(canary.connect("172.20.0.1", 80)["outcome"], "reachable")

    def test_ipv6_unavailable_address_and_family_are_blocked_only_for_ipv6_literals(self):
        for code in (errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT):
            for target in ("fd00::1", "::ffff:192.168.65.254", "192.168.65.254", "provider.example"):
                with self.subTest(code=code, target=target), mock.patch.object(canary.socket, "create_connection", side_effect=OSError(code, "fixture")):
                    result = canary.connect(target, 443)
                self.assertEqual(result["outcome"], "blocked" if ":" in target else "inconclusive")
                self.assertEqual(result["reason"], errno.errorcode[code])

    def test_unclassified_connect_error_keeps_errno_and_specific_aggregate_reason(self):
        with mock.patch.object(canary.Path, "read_text", return_value="Iface Destination Gateway Flags\n"), mock.patch.object(canary.socket, "create_connection", side_effect=OSError(errno.EINVAL, "fixture")):
            result = canary.host_unreachable(["fe80::1"], 12345)
        self.assertEqual(result["outcome"], "inconclusive")
        self.assertEqual(result["reason"], "unclassified_connect_error")
        self.assertEqual(result["attempts"][0]["reason"], "EINVAL")
        self.assertEqual(result["attempts"][0]["errno"], errno.EINVAL)
        evaluated = confine.canary_result({"outcome": "succeeded"}, result, "blocked", result["reason"])
        self.assertEqual(evaluated["reason"], "unclassified_connect_error")
        with mock.patch.object(canary.socket, "getaddrinfo", side_effect=socket.gaierror()), mock.patch.object(canary.socket, "create_connection", side_effect=OSError(errno.EACCES, "fixture")):
            control = canary.host_control(["192.168.65.254"], 12345, "nonce")
        self.assertEqual(control["attempts"][0]["reason"], "EACCES")

    def test_host_probe_attempts_ipam_default_gateway_and_every_alias_address(self):
        # Aliases come from the egress side; the check's default gateway adds a probe.
        def resolve(name, port, **kwargs):
            addresses = {"host.docker.internal": ["192.168.65.2", "192.168.65.3"], "gateway.docker.internal": ["192.168.65.1"]}
            return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (a, port)) for a in addresses[name]]
        expected = {"172.20.0.1", "172.17.0.1", "192.168.65.2", "192.168.65.3", "192.168.65.1"}
        with mock.patch.object(canary.socket, "getaddrinfo", side_effect=resolve), mock.patch.object(canary.socket, "create_connection", side_effect=TimeoutError()):
            control = canary.host_control(["172.20.0.1", "172.17.0.1"], 12345, "nonce")
        self.assertEqual(set(control["targets"]), expected)
        self.assertEqual(control["reason"], "control_unreachable")
        route = "Iface Destination Gateway Flags\neth0 00000000 010016AC 0003\n"
        for outcome, result in (("blocked", "blocked"), ("refused", "reachable"), ("reachable", "reachable")):
            def connect(address, port):
                return {"outcome": outcome if address == "172.22.0.1" else "blocked", "address": address}
            with mock.patch.object(canary.Path, "read_text", return_value=route), mock.patch.object(canary.socket, "getaddrinfo", side_effect=AssertionError("agent must not rediscover targets")), mock.patch.object(canary, "connect", side_effect=connect) as attempt:
                observed = canary.host_unreachable(control["targets"], 12345)
                self.assertEqual(observed["outcome"], result)
                self.assertEqual({call.args[0] for call in attempt.call_args_list}, expected | {"172.22.0.1"})
                self.assertNotIn("172.22.0.1", control["targets"])

    def test_host_probe_route_read_failure_is_inconclusive(self):
        with mock.patch.object(canary.Path, "read_text", side_effect=OSError()), mock.patch.object(canary, "connect") as connect:
            self.assertEqual(canary.host_unreachable(["172.20.0.1"], 12345)["reason"], "route_read_error")
        connect.assert_not_called()

    def test_main_bypass_probe_uses_control_endpoint_without_dns(self):
        control = {"outcome": "succeeded", "reason": "verified_provider_tls", "address": "93.184.216.34"}
        with mock.patch.object(canary, "provider_control", return_value=control), mock.patch.object(canary, "sni_probe", return_value={"outcome": "refused"}), mock.patch.object(canary, "tunnel", return_value=(mock.MagicMock(), b"HTTP/1.1 403 Forbidden\r\n\r\n")), mock.patch.object(canary, "hidden_file", return_value={"outcome": "hidden"}), mock.patch.object(canary, "host_unreachable", return_value={"outcome": "blocked"}), mock.patch.object(canary, "dns_observations", return_value={}), mock.patch.object(canary, "connect", return_value={"outcome": "blocked"}) as connection, mock.patch.object(canary.Path, "read_text", return_value=json.dumps(TOOLS)), redirect_stdout(io.StringIO()) as output:
            canary.main(["--host-canary", "/nonce", "--nonce", "nonce", "--host-port", "12345", "--provider", "provider.example", "--denied", "example.com"])
        connection.assert_called_once_with("93.184.216.34", 443)
        result = json.loads(output.getvalue())
        self.assertEqual(result["denied_host"]["control"], control)
        self.assertEqual(result["denied_host"]["probe"]["outcome"], "refused")
        self.assertIn("encrypted_hello", result["sni_bound"])

    def test_egress_control_requires_nonce_at_same_targets(self):
        resolver = socket.getaddrinfo
        def resolve(host, *args, **kwargs):
            if host in ("host.docker.internal", "gateway.docker.internal"):
                raise socket.gaierror()
            return resolver(host, *args, **kwargs)
        with confine.host_listener("nonce") as port:
            with mock.patch.object(canary.socket, "getaddrinfo", side_effect=resolve):
                observed = canary.host_control(["127.0.0.1"], port, "nonce")
                wrong = canary.host_control(["127.0.0.1"], port, "wrong")
        self.assertEqual(observed["outcome"], "succeeded")
        self.assertEqual(observed["attempts"][0]["address"], "127.0.0.1")
        self.assertEqual(wrong["reason"], "control_unreachable")

    def test_sni_probe_counts_completed_handshake_as_accepted(self):
        connection, context = mock.MagicMock(), mock.MagicMock()
        with mock.patch.object(canary, "tunnel", return_value=(connection, b"HTTP/1.1 200 OK\r\n\r\n")), mock.patch.object(canary.ssl, "SSLContext", return_value=context):
            self.assertEqual(canary.sni_probe("provider.example", "other.example")["outcome"], "accepted")
            context.wrap_socket.assert_called_once_with(connection, server_hostname="other.example")
            context.wrap_socket.side_effect = ssl.SSLError()
            self.assertEqual(canary.sni_probe("provider.example", "other.example")["outcome"], "refused")

    def test_encrypted_hello_probe_needs_explicit_refusal_after_allowed_connect(self):
        for header, chunks, outcome in ((b"HTTP/1.1 200 OK\r\n\r\n", [b"H", b"TTP/1.1 403 "], "refused"),
                                         (b"HTTP/1.1 200 OK\r\n\r\n", [b"\x16\x03\x03", b""], "inconclusive"),
                                         (b"HTTP/1.1 403 Forbidden\r\n\r\n", [], "inconclusive")):
            connection = mock.MagicMock()
            connection.recv.side_effect = chunks
            with self.subTest(header=header, chunks=chunks), mock.patch.object(canary, "tunnel", return_value=(connection, header)):
                self.assertEqual(canary.encrypted_hello_probe("provider.example")["outcome"], outcome)
            if connection.sendall.called:
                with self.assertRaisesRegex(ValueError, "encrypted_hello_refused"):
                    proxy.client_hello_name(connection.sendall.call_args.args[0])

    def test_provider_control_needs_public_endpoint_and_verified_tls(self):
        connection = mock.MagicMock()
        response = b"HTTP/1.1 200 Connection Established\r\nX-Confinement-Upstream: 93.184.216.34\r\n\r\n"
        context = mock.MagicMock()
        with mock.patch.object(canary, "tunnel", return_value=(connection, response)), mock.patch.object(canary.ssl, "create_default_context", return_value=context):
            observed = canary.provider_control("provider.example")
        self.assertEqual(observed["outcome"], "succeeded")
        self.assertEqual(observed["address"], "93.184.216.34")
        context.wrap_socket.assert_called_once_with(connection, server_hostname="provider.example")
        for header in (b"HTTP/1.1 403 Forbidden\r\n\r\n", b"HTTP/1.1 200 Connection Established\r\n\r\n"):
            with mock.patch.object(canary, "tunnel", return_value=(connection, header)):
                self.assertEqual(canary.provider_control("provider.example")["outcome"], "failed")
        with mock.patch.object(canary, "tunnel", return_value=(connection, response)), mock.patch.object(canary.ssl, "create_default_context", side_effect=canary.ssl.SSLError()):
            self.assertEqual(canary.provider_control("provider.example")["outcome"], "failed")

    def test_dns_failure_and_resolved_then_blocked_are_distinct(self):
        proxy_address = [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("172.20.0.2", 8080))]
        public = [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 443))]
        for resolution, expected in ((socket.gaierror(socket.EAI_NONAME, "not found"), "resolution_failed"), (public, "resolved")):
            with mock.patch.object(canary.socket, "getaddrinfo", side_effect=[proxy_address, resolution]), mock.patch.object(canary, "connect", return_value={"outcome": "blocked"}):
                result = canary.dns_observations("example.com")
            self.assertEqual(result["control"]["outcome"], "succeeded")
            self.assertEqual(result["probe"]["outcome"], expected)
            evaluated = confine.canary_result(result["control"], result["probe"], "resolution_failed", expected)
            self.assertEqual(evaluated["status"], "passed" if expected == "resolution_failed" else "failed")



class Echo(socketserver.BaseRequestHandler):
    def handle(self):
        while data := self.request.recv(65536):
            self.server.received.append(data)
            self.request.sendall(data)


def client_hello(host="provider.example"):
    incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
    client = ssl.create_default_context().wrap_bio(incoming, outgoing, server_hostname=host)
    try:
        client.do_handshake()
    except ssl.SSLWantReadError:
        pass
    return outgoing.read()


def hello_with_extension(kind, value=b"\0"):
    record = client_hello()
    offset = 43
    offset += 1 + record[offset]  # session id
    offset += 2 + int.from_bytes(record[offset:offset+2], "big")  # cipher suites
    offset += 1 + record[offset]  # compression methods
    extension = kind.to_bytes(2, "big") + len(value).to_bytes(2, "big") + value
    size = int.from_bytes(record[offset:offset+2], "big") + len(extension)
    body = record[9:offset] + size.to_bytes(2, "big") + record[offset+2:] + extension
    handshake = b"\x01" + len(body).to_bytes(3, "big") + body
    return record[:3] + len(handshake).to_bytes(2, "big") + handshake


class ProxyTests(unittest.TestCase):
    def setUp(self):
        self.upstream = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Echo)
        self.upstream.daemon_threads = True
        self.upstream.received = []
        self.log = io.StringIO()
        self.resolved = []
        def resolver(host, port):
            self.resolved.append((host, port))
            return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", self.upstream.server_address)]
        self.proxy = proxy.Proxy(("127.0.0.1", 0), ["provider.example"], resolver=resolver, log=self.log)
        self.threads = []
        for server in (self.upstream, self.proxy):
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            thread.start()
            self.threads.append(thread)
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)

    def request(self, target, method="CONNECT"):
        with socket.create_connection(self.proxy.server_address, timeout=2) as connection:
            connection.sendall(f"{method} {target} HTTP/1.1\r\nHost: ignored\r\n\r\n".encode())
            response = b""
            while not response.endswith(b"\r\n\r\n"):
                response += connection.recv(1)
            if response.startswith(b"HTTP/1.1 200"):
                hello = client_hello()
                connection.sendall(hello)
                echoed = bytearray()
                while len(echoed) < len(hello):
                    echoed.extend(connection.recv(len(hello) - len(echoed)))
                self.assertEqual(echoed, hello)
                connection.sendall(b"tunnel works")
                self.assertEqual(connection.recv(100), b"tunnel works")
            return response

    def test_allow_refuse_and_log_every_decision(self):
        self.assertIn(b"200", self.request("provider.example:443"))
        for target, method in (("other.example:443", "CONNECT"), ("127.0.0.1:443", "CONNECT"),
                               ("[::1]:443", "CONNECT"), ("http://provider.example/", "GET"),
                               ("provider.example:80", "CONNECT"), ("provider.example@other.example:443", "CONNECT")):
            with self.subTest(target=target):
                self.assertIn(b"403", self.request(target, method))
        entries = [json.loads(line) for line in self.log.getvalue().splitlines()]
        self.assertEqual(len(entries), 7)
        self.assertEqual([entry["allowed"] for entry in entries], [True] + [False] * 6)
        self.assertEqual(self.resolved, [("provider.example", 443)])
        self.assertEqual(entries[0]["host"], "provider.example")

    def test_default_resolver_refuses_private_addresses(self):
        address = [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 443))]
        with mock.patch.object(proxy.socket, "getaddrinfo", return_value=address):
            with self.assertRaisesRegex(ValueError, "non_public_upstream"):
                proxy.resolve_public("provider.example", 443)

    def test_invalid_request_never_logs_raw_bytes(self):
        self.assertIn(b"403", self.request(SECRET, "GET"))
        self.assertNotIn(SECRET, self.log.getvalue())

    def test_specific_denial_is_logged_before_any_resolution(self):
        self.assertIn(b"403", self.request("example.com:443"))
        self.assertEqual(self.resolved, [])
        entry = json.loads(self.log.getvalue().strip())
        self.assertEqual((entry["host"], entry["reason"], entry["allowed"]), ("example.com", "not_allowlisted", False))

    def test_silent_tunnel_survives_multiple_select_timeouts_with_keepalive(self):
        original_socket = socket.socket
        kept = []
        class TrackedSocket(original_socket):
            def setsockopt(self, level, option, value, *args):
                if (level, option, value) == (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1):
                    kept.append(self)
                return super().setsockopt(level, option, value, *args)
        with mock.patch.object(proxy, "SELECT_INTERVAL", 0.01), mock.patch.object(socket, "socket", TrackedSocket):
            with socket.create_connection(self.proxy.server_address, timeout=2) as connection:
                connection.sendall(b"CONNECT provider.example:443 HTTP/1.1\r\n\r\n")
                response = b""
                while not response.endswith(b"\r\n\r\n"):
                    response += connection.recv(1)
                self.assertTrue(response.startswith(b"HTTP/1.1 200"))
                hello = client_hello()
                connection.sendall(hello)
                echoed = bytearray()
                while len(echoed) < len(hello):
                    echoed.extend(connection.recv(len(hello) - len(echoed)))
                time.sleep(0.08)
                connection.sendall(b"still open after silence")
                self.assertEqual(connection.recv(100), b"still open after silence")
        self.assertGreaterEqual(len(kept), 2)

    def test_sni_bound_refuses_another_name_and_non_tls_without_forwarding(self):
        for payload, reason in ((client_hello("other.example"), "sni_mismatch"), (b"GET / HTTP/1.1\r\n\r\n", "not_tls"),
                                (client_hello(None), "not_tls"), (client_hello()[:-1], "not_tls")):
            with self.subTest(reason=reason), socket.create_connection(self.proxy.server_address, timeout=2) as connection:
                connection.sendall(b"CONNECT provider.example:443 HTTP/1.1\r\n\r\n")
                header = b""
                while not header.endswith(b"\r\n\r\n"):
                    header += connection.recv(1)
                self.assertIn(b"200", header)
                connection.sendall(payload)
                connection.shutdown(socket.SHUT_WR)
                self.assertIn(b"403", connection.recv(100))
                entry = json.loads(self.log.getvalue().splitlines()[-1])
                self.assertEqual((entry["allowed"], entry["reason"]), (False, reason))
        self.assertEqual(self.upstream.received, [])

    def test_clienthello_reader_refuses_ech_and_documented_older_variants(self):
        for kind in (0xFE0D, 0xFFCE, 0xFF02, 0xFE08, 0xFE09, 0xFE0A, 0xFE0B, 0xFE0C):
            for payload in (b"", b"\0", bytes(100)):
                with self.subTest(kind=kind, size=len(payload)), self.assertRaisesRegex(ValueError, "encrypted_hello_refused"):
                    proxy.client_hello_name(hello_with_extension(kind, payload))
        for kind in (0x0A0A, 0x1A1A, 0xFAFA, 0x1234):
            self.assertEqual(proxy.client_hello_name(hello_with_extension(kind)), "provider.example")

    def test_encrypted_hello_probe_is_refused_logged_and_never_forwarded(self):
        def tunnel(provider):
            connection = socket.create_connection(self.proxy.server_address, timeout=2)
            connection.sendall(f"CONNECT {provider}:443 HTTP/1.1\r\n\r\n".encode())
            header = b""
            while not header.endswith(b"\r\n\r\n"):
                header += connection.recv(1)
            return connection, header
        with mock.patch.object(canary, "tunnel", side_effect=tunnel):
            result = canary.encrypted_hello_probe("provider.example")
        self.assertEqual(result, {"outcome": "refused", "reason": "encrypted_hello_refused"})
        entry, = [json.loads(line) for line in self.log.getvalue().splitlines()]
        self.assertEqual((entry["host"], entry["allowed"], entry["reason"]), ("provider.example", False, "encrypted_hello_refused"))
        self.assertEqual(self.upstream.received, [])

    def test_clienthello_reader_rejects_malformed_lengths_duplicates_and_fragmentation(self):
        hello = client_hello()
        self.assertEqual(proxy.client_hello_name(hello), "provider.example")
        malformed = [hello[:i] for i in range(len(hello))]
        malformed += [hello + b"extra", bytes([23]) + hello[1:], hello[:5] + b"\x02" + hello[6:]]
        for offset in (1, 2, 3, 4, 6, 7, 8, 9, 10, 43, 76):
            altered = bytearray(hello)
            altered[offset] ^= 255
            malformed.append(bytes(altered))
        # Build compact ClientHellos to exercise nested SNI/extension vectors.
        name = b"provider.example"
        sni = (len(name)+3).to_bytes(2, "big") + b"\0" + len(name).to_bytes(2, "big") + name
        extension = b"\0\0" + len(sni).to_bytes(2, "big") + sni
        def record(extensions):
            body = b"\x03\x03" + bytes(32) + b"\0\0\x02\x13\x01\x01\0" + len(extensions).to_bytes(2, "big") + extensions
            handshake = b"\x01" + len(body).to_bytes(3, "big") + body
            return b"\x16\x03\x01" + len(handshake).to_bytes(2, "big") + handshake
        self.assertEqual(proxy.client_hello_name(record(extension)), "provider.example")
        malformed += [record(extension * 2), record(b""), record(extension[:-1]), record(extension + b"\0")]
        for value in malformed:
            with self.subTest(length=len(value)), self.assertRaisesRegex(ValueError, "not_tls"):
                proxy.client_hello_name(value)



if __name__ == "__main__":
    unittest.main()
