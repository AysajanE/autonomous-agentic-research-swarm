# Tool-agent confinement

`scripts/confine.py` is a standalone Docker backend for agents that need tools.
It does not change the supervisor or authorize a scientific gate. Its generic v1
schemas affect only callers that explicitly adopt this backend. The lane does
not authorize a contracts changelog edit.

**Builder status: no canary in this module has been run against a live engine by
the builder.** Tests use a stub Docker boundary and local sockets. Image building,
provider access, model calls and target-host confinement remain operator checks.
A run without valid enforced evidence must be labelled `audited` or `unconfined`
by its caller and can satisfy no gate. A label never waives isolation.

## Behavioural evidence rule

`enforced: true` may rest only on behaviour that was observed, never on a
configuration value that was read back. Every canary is a pair: a **control**
that shows the probe can succeed when the path is open, and the **probe** that
must fail when the path is closed. A canary whose control did not succeed is
recorded `inconclusive` and counts as a failure. Each canary records `control`,
`probe`, and the observed `reason`; the schema requires all three, plus `status`.
Only `passed` canaries permit enforcement. Missing observations never pass.

| Canary | Control (open path) | Probe (closed path) | Outcomes |
| --- | --- | --- | --- |
| `host_hidden` | The host reads a fresh nonce file outside every mount, mode 0644 in a 0755 directory. | The container tries to read the same absolute path. | Only `FileNotFoundError` gives `hidden` and passes; a readable file fails; permission or other read errors are inconclusive. |
| `host_unreachable` | An all-interface host listener on an ephemeral port returns the per-run nonce to a host-side connection. | Connect to that port at every internal IPAM gateway, any default-route gateway, and every resolved address of `host.docker.internal` and `gateway.docker.internal`. | Every attempt must time out or report no route. A connection or `ECONNREFUSED` fails: both prove reachability. Other errors, no targets, or failed control are inconclusive. Alias resolution and each address attempt are retained. |
| `denied_host` | CONNECT to the first allowed provider completes verified TLS. | CONNECT to a known public name (`example.com`, or another listed public canary name if already allowed) outside the allowlist. | Pass requires HTTP 403 and exactly one corresponding new proxy log entry with `not_allowlisted`. Any other refusal or missing log is inconclusive. A correct proxy refuses before DNS; the denied request does not leave the proxy. |
| `direct_blocked` | Verified TLS through the proxy proves its public upstream IP is open. | Direct TCP to that same numeric IP and port 443, bypassing the proxy. | Timeout/no route passes; a connection or refusal fails; resolution cannot masquerade as blocking. Failed control or other errors are inconclusive. |
| `provider_connected` | The same provider TLS control. | The same direct-IP probe. | Retains the positive-provider requirement as a paired check. Shares evidence with `direct_blocked`; it is not an independent experiment. |
| `dns_closed` | Resolve the internal `egress-proxy` service name. | Resolve the denied public name inside the container. | Resolution failure passes; a resolved public address fails even if its subsequent connection is blocked. Resolution errors and resolve-then-connect results are distinct observations. Failed internal resolution is inconclusive. |

Mount and topology inspections are necessary prerequisites, recorded under
`requirements`, not behavioural canaries. All six pairs must pass **and** both
prerequisites must hold. The image must also report all five installed tool
versions. No configuration option can replace the host-connect or DNS probes.

## Boundary and trust

The agent sees trusted image files, private runtime files, writable `/workspace`,
and declared read-only inputs under `/inputs/`. No operator home, configuration,
hooks, MCP settings, memory or Docker socket is inherited. Mount inspection
rejects undeclared binds/volumes; recursive bind mounts are disabled. Input trees
containing sockets, devices or FIFOs are refused. A resolved workspace or extra
mount source may not be the kernel checkout, an ancestor, or any descendant
(including `.git` and `scripts`). Home directories, their ancestors and `/` are
also protected. Do not concurrently replace inputs or put host services in them.

Containers drop all capabilities, prohibit new privileges, use Docker's default
seccomp profile and a read-only root, with bounded tmpfs mounts for `/tmp` and
`/home/agent`, closed stdin, a timeout and memory/swap/CPU/process limits. The
only writable host bind is the workspace. Claude and the proxy use uid/gid
10001. Codex uses the caller's non-root uid/gid so it can read its private auth
copy on native Linux; its home tmpfs uses that ownership too. A root caller is
refused for Codex. Workspace permissions and Docker uid mapping require live
confirmation.

Codex receives only a copy of `CODEX_HOME/auth.json` (default source
`~/.codex/auth.json`) in a read-only bind at `/run/credentials`. The host copy is
0600 inside a 0700 directory and is removed after success or failure. No other
operator file is copied. Claude receives exactly one of
`CLAUDE_CODE_OAUTH_TOKEN` or, otherwise, `ANTHROPIC_API_KEY`; missing both means
`no_container_credential`. Other host environment variables never enter the
agent. Image-defined environment remains part of the trusted image.

**Docker Engine server 28.0.0 or newer is required.** Older engines can echo
`gateway_mode_ipv4=isolated` without enforcing it, exposing host services bound
to all interfaces. Strictly parsed older versions produce `engine_too_old`;
unparseable versions produce `engine_version_unparseable`. The option check
remains necessary, together with internal bridge mode and disabled IPv6, but is
never sufficient. The host listener tests actual behaviour before every agent
run. Only the proxy joins both the internal and external networks; agents join
only the internal network, with no published ports.

Both cases of the HTTP/HTTPS proxy variables point to
`http://egress-proxy:8080`, with empty `NO_PROXY`. Agents use loopback-only DNS
upstream configuration; the behavioural DNS check must confirm public resolution
fails while Docker's internal service alias resolves. The proxy accepts only
HTTP/1.1 CONNECT to exact allowed DNS names on port 443, refuses IP literals,
plain HTTP and non-public upstream addresses, and logs each decision without
headers or tunnel bytes. It resolves once and connects to those addresses.
Both tunnel sockets enable TCP keepalive; an idle select timeout continues the
tunnel. The run timeout and container removal bound silent connections.

The daemon, host kernel, image, operator-controlled profile and evidence are
trusted. This is not protection against malicious host administrators, image
code, kernel escapes or forged evidence. The provider sees content the agent
sends, including workspace content. CONNECT constrains destination names and
port, not application behaviour or provider retention. The operator selects
only the backend's required provider hosts, individually, without wildcards.

## State and evidence integrity

There is **no default state directory**. Supply `--state-dir` or
`SWARM_CONFINE_HOME`; otherwise commands refuse with `state_dir_required` even
when `--evidence` is provided. The directory must already exist, belong to the
caller, be mode 0700, have no symlink components, and lie outside every git work
tree and agent-visible mount. Failures have separate codes:
`state_dir_missing`, `state_dir_wrong_owner`, `state_dir_wrong_mode`,
`state_dir_symlink`, `state_dir_not_directory`, `state_dir_unreadable`, and
`state_dir_inside_git_worktree`. Use canonical paths (on macOS, `/private/tmp`
rather than the `/tmp` symlink). Nothing is created in the caller's home by
default. `--evidence` may select a filename directly within this directory;
otherwise it is `confinement_evidence.json` there.

The directory is opened once, validated by its descriptor, and subsequent state
reads, credential copies, output writes, locks and evidence replacements use
relative descriptor operations without following links. Replacing its pathname
cannot redirect a credential write; a changed binding is refused before a
container creation. Do not rename state directories while operating. Output and
evidence files are 0600. A temporary lock serializes commands sharing state,
including `plan`; do not run two profiles against the same workspace.

Credential patterns are values under known token keys, plus other string values
of at least 20 characters with no whitespace. Short auth labels (for example
`api` or `anthropic`) are not patterns. Captured stdout/stderr are redacted;
structural evidence is **never rewritten**, including profile hashes, image
identities, networks, allowlists, tool versions, proxy hosts and canary results.
A credential occurring anywhere in structural evidence causes
`redaction_would_alter_evidence`, with no evidence write. Fixed error codes avoid
raw exception, Docker stderr, environment or argv disclosure.

Evidence is atomically replaced. Before a new preflight replaces evidence that
contains runs, the exact old bytes are preserved in a timestamped sibling file;
`previous_evidence.file` and `.sha256` bind that history from the new record.
Failure before initial engine/image facts are established writes nothing and
leaves earlier evidence untouched. Successful runs append container id, exit
status, actual mounts, timestamps, output filenames and new proxy decisions.
Timeout status is 124 when the host runner times out. Cleanup failures invalidate
evidence. Output and log size are not bounded; allocate enough operator storage.
An interrupted runner may leave a lock or Docker resources; inspect before
removing stale locks or orphaned containers.

## Build and live operator sequence

Build from the repository root using the [image instructions](../containers/agent/README.md).
The operator chooses exact package versions in `CODEX_VERSION` and
`CLAUDE_VERSION`; none are selected by this repository. Building requires network
access and is never a test action. The image records actual installed versions.

Copy [the sample profile](../tests/fixtures/m6_confinement/profile.json) outside
the checkout. Choose a dedicated existing workspace and any read-only input
paths, its backend/provider allowlist and limits, then supply that backend's
credential. Make the workspace writable by the container uid with an appropriate
ACL; do not relax an entire home directory. These are the exact commands after
preparing `/private/tmp/confinement-profile.json` and selecting CLI versions:

```sh
docker build --file containers/agent/Dockerfile --build-arg CODEX_VERSION="$CODEX_VERSION" --build-arg CLAUDE_VERSION="$CLAUDE_VERSION" --tag agent-tools:local .
export SWARM_CONFINE_HOME="$(mktemp -d /private/tmp/swarm-confine.XXXXXXXX)"
chmod 700 "$SWARM_CONFINE_HOME"
python3.11 scripts/confine.py plan --profile /private/tmp/confinement-profile.json -- claude --print 'Read the brief in /workspace.'
python3.11 scripts/confine.py preflight --profile /private/tmp/confinement-profile.json
python3.11 -c 'import json,os,pathlib; r=json.loads((pathlib.Path(os.environ["SWARM_CONFINE_HOME"])/"confinement_evidence.json").read_text()); assert r["enforced"] is True; assert all(c["status"] == "passed" and c["control"]["outcome"] == "succeeded" for c in r["canaries"].values()); print(json.dumps(r["canaries"],indent=2))'
python3.11 scripts/confine.py run --profile /private/tmp/confinement-profile.json -- claude --print 'Read the brief in /workspace.'
python3.11 scripts/confine.py teardown --profile /private/tmp/confinement-profile.json
```

Stop on any nonzero preflight result. For Codex select `backend: codex`, its
provider hosts and replace the two agent argv tails with `-- codex exec 'Read the
brief in /workspace.'`. `run` refuses missing, false, future, stale or differently
bound evidence; its default maximum age is one hour. Every run repeats the live
canaries and inspects actual agent mounts/networks before starting by immutable
image id. Preflight sends no workspace content to a model.

A passing evidence record has `enforced: true`, the canonical `profile_hash`,
matching image id/digest, an accepted `engine_version`, all five `tools` versions,
`requirements: {"topology": true, "mounts_expected": true}`, and every canary's
successful control and expected probe outcome from the table. For example:

```json
"denied_host": {
  "control": {"outcome": "succeeded", "reason": "verified_provider_tls", "address": "<public-upstream-IP>"},
  "probe": {"outcome": "refused", "proxy_decisions": [{"host": "example.com", "port": 443, "allowed": false, "reason": "not_allowlisted", "time": 0}]},
  "reason": "not_allowlisted",
  "status": "passed"
}
```

This excerpt is illustrative, not an executed result. Host evidence retains every
attempt, and DNS evidence distinguishes resolution failure from a resolved but
blocked connection. `runs` is initially empty and gains actual invocation records
only after `run`. Evidence is owner-controlled, not signed attestation.

## Remaining live confirmations

The operator must confirm Engine version and networking on the target local
host, IPv6 disabling, isolated bridges, IPAM and host-alias coverage, canonical
mount paths, and denial of host services, other bridges and metadata endpoints.
A remote daemon or Docker Desktop filesystem/uid mapping needs particular care;
the host-side controls must test the intended host. Confirm the proxy can resolve
public provider addresses and verify TLS, with every required authentication,
API, streaming and WebSocket hostname individually allowed on port 443.

The Python TLS control cannot establish either CLI's proxy behaviour. Run an
actual tool-using call for each selected CLI, verify that unlisted endpoints and
proxy bypass fail, and confirm operation with the bounded resources/read-only
root. Codex must work with only its read-only auth file: auth refresh or session
writes may fail, which is a blocker rather than permission to mount more home
content. Claude's selected environment credential must work without the host
keychain. Confirm package installation, uid permissions, timeout termination,
cleanup and long silent provider responses. None of these live results is
claimed by the offline suite.

## Sample plan output

The following is literal output for the fixture profile with workspace
`/private/tmp/m6-confinement-plan-example/workspace`, state directory
`/private/tmp/m6-confinement-plan-example/state`, and agent argv
`claude --print 'Read the brief in /workspace.'`. The sole local image inspection
was stubbed to `sha256:` plus 64 `a` characters; no Docker command was executed.
`plan` prints all Docker commands, with explicit placeholders for the host nonce
file, nonce, ephemeral listener port and IPAM gateways that only live preflight
can determine. Those operands are concrete at execution. It does not create
containers, networks or credential copies; it briefly takes the state lock.

```sh
docker version --format '{{.Server.Version}}'
docker image inspect agent-tools:local
docker network create --driver bridge --internal --opt com.docker.network.bridge.gateway_mode_ipv4=isolated confine-1fe2c97975ddee5f6410-internal
docker network create --driver bridge confine-1fe2c97975ddee5f6410-egress
docker create --name confine-1fe2c97975ddee5f6410-proxy --network confine-1fe2c97975ddee5f6410-internal --user 10001:10001 --cap-drop=ALL --security-opt=no-new-privileges --read-only --tmpfs /tmp:rw,nosuid,nodev,noexec,size=256m,mode=1777 --tmpfs /home/agent:rw,nosuid,nodev,noexec,size=64m,uid=10001,gid=10001,mode=700 --memory 1024m --memory-swap 1024m --pids-limit 128 --cpus 1 --log-driver=json-file --env HOME=/home/agent --network-alias egress-proxy --entrypoint python3 sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa -u /opt/egress/proxy.py --allow api.anthropic.com
docker network connect confine-1fe2c97975ddee5f6410-egress confine-1fe2c97975ddee5f6410-proxy
docker start confine-1fe2c97975ddee5f6410-proxy
docker version --format '{{.Server.Version}}'
docker network inspect confine-1fe2c97975ddee5f6410-internal
docker network inspect confine-1fe2c97975ddee5f6410-egress
docker inspect confine-1fe2c97975ddee5f6410-proxy
docker network inspect confine-1fe2c97975ddee5f6410-internal
docker logs confine-1fe2c97975ddee5f6410-proxy
CLAUDE_CODE_OAUTH_TOKEN='<elided>' docker create --name confine-1fe2c97975ddee5f6410-check --network confine-1fe2c97975ddee5f6410-internal --user 10001:10001 --cap-drop=ALL --security-opt=no-new-privileges --read-only --tmpfs /tmp:rw,nosuid,nodev,noexec,size=256m,mode=1777 --tmpfs /home/agent:rw,nosuid,nodev,noexec,size=64m,uid=10001,gid=10001,mode=700 --memory 1024m --memory-swap 1024m --pids-limit 128 --cpus 1 --log-driver=none --env HOME=/home/agent --dns 127.0.0.1 --workdir /workspace --mount type=bind,src=/private/tmp/m6-confinement-plan-example/workspace,dst=/workspace,bind-recursive=disabled --env HTTP_PROXY=http://egress-proxy:8080 --env HTTPS_PROXY=http://egress-proxy:8080 --env http_proxy=http://egress-proxy:8080 --env https_proxy=http://egress-proxy:8080 --env NO_PROXY= --env no_proxy= --env CLAUDE_CODE_OAUTH_TOKEN --entrypoint python3 sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa /opt/agent-canary.py --host-canary '<host-canary-path>' --nonce '<run-nonce>' --host-port '<host-listener-port>' --provider api.anthropic.com --denied example.com --gateway '<each-IPAM-gateway>'
docker inspect confine-1fe2c97975ddee5f6410-check
docker start --attach confine-1fe2c97975ddee5f6410-check
docker logs confine-1fe2c97975ddee5f6410-proxy
docker rm --force confine-1fe2c97975ddee5f6410-check
docker image inspect agent-tools:local
docker version --format '{{.Server.Version}}'
docker network inspect confine-1fe2c97975ddee5f6410-internal
docker network inspect confine-1fe2c97975ddee5f6410-egress
docker inspect confine-1fe2c97975ddee5f6410-proxy
docker network inspect confine-1fe2c97975ddee5f6410-internal
docker logs confine-1fe2c97975ddee5f6410-proxy
CLAUDE_CODE_OAUTH_TOKEN='<elided>' docker create --name confine-1fe2c97975ddee5f6410-check --network confine-1fe2c97975ddee5f6410-internal --user 10001:10001 --cap-drop=ALL --security-opt=no-new-privileges --read-only --tmpfs /tmp:rw,nosuid,nodev,noexec,size=256m,mode=1777 --tmpfs /home/agent:rw,nosuid,nodev,noexec,size=64m,uid=10001,gid=10001,mode=700 --memory 1024m --memory-swap 1024m --pids-limit 128 --cpus 1 --log-driver=none --env HOME=/home/agent --dns 127.0.0.1 --workdir /workspace --mount type=bind,src=/private/tmp/m6-confinement-plan-example/workspace,dst=/workspace,bind-recursive=disabled --env HTTP_PROXY=http://egress-proxy:8080 --env HTTPS_PROXY=http://egress-proxy:8080 --env http_proxy=http://egress-proxy:8080 --env https_proxy=http://egress-proxy:8080 --env NO_PROXY= --env no_proxy= --env CLAUDE_CODE_OAUTH_TOKEN --entrypoint python3 sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa /opt/agent-canary.py --host-canary '<host-canary-path>' --nonce '<run-nonce>' --host-port '<host-listener-port>' --provider api.anthropic.com --denied example.com --gateway '<each-IPAM-gateway>'
docker inspect confine-1fe2c97975ddee5f6410-check
docker start --attach confine-1fe2c97975ddee5f6410-check
docker logs confine-1fe2c97975ddee5f6410-proxy
docker rm --force confine-1fe2c97975ddee5f6410-check
docker logs confine-1fe2c97975ddee5f6410-proxy
CLAUDE_CODE_OAUTH_TOKEN='<elided>' docker create --name confine-1fe2c97975ddee5f6410-agent --network confine-1fe2c97975ddee5f6410-internal --user 10001:10001 --cap-drop=ALL --security-opt=no-new-privileges --read-only --tmpfs /tmp:rw,nosuid,nodev,noexec,size=256m,mode=1777 --tmpfs /home/agent:rw,nosuid,nodev,noexec,size=64m,uid=10001,gid=10001,mode=700 --memory 1024m --memory-swap 1024m --pids-limit 128 --cpus 1 --log-driver=none --env HOME=/home/agent --dns 127.0.0.1 --workdir /workspace --mount type=bind,src=/private/tmp/m6-confinement-plan-example/workspace,dst=/workspace,bind-recursive=disabled --env HTTP_PROXY=http://egress-proxy:8080 --env HTTPS_PROXY=http://egress-proxy:8080 --env http_proxy=http://egress-proxy:8080 --env https_proxy=http://egress-proxy:8080 --env NO_PROXY= --env no_proxy= --env CLAUDE_CODE_OAUTH_TOKEN --entrypoint claude sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa --print 'Read the brief in /workspace.'
docker inspect confine-1fe2c97975ddee5f6410-agent
docker start --attach confine-1fe2c97975ddee5f6410-agent
docker inspect confine-1fe2c97975ddee5f6410-agent
docker rm --force confine-1fe2c97975ddee5f6410-agent
docker logs confine-1fe2c97975ddee5f6410-proxy
docker rm --force confine-1fe2c97975ddee5f6410-proxy
docker network rm confine-1fe2c97975ddee5f6410-internal
docker network rm confine-1fe2c97975ddee5f6410-egress
```
