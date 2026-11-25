# Tool-agent confinement

`scripts/confine.py` is a standalone Docker backend for agents that need tools.
It does not change the supervisor or authorize a scientific gate. Its generic v1
schemas affect only callers that explicitly adopt this backend. The lane does
not authorize a contracts changelog edit.

A run without valid enforced evidence must be labelled `audited` or `unconfined`
by its caller and can satisfy no gate. A label never waives isolation.

## Live verification record

As supplied by the owner: on 2026-11-25 the candidate of this lane before this
fix round, unmodified and with no credential in the environment, was run on
Docker Desktop for macOS on Apple silicon (engine 29.9.2). Preflight reached
`enforced: true` in three runs out of three with all seven canaries passing.
From a container attached as the agent container is, direct connections by
address and by name, name lookups of public hosts, connections to every gateway
and host alias, a tunnel to a host that is not on the allowlist, a first packet
that is not TLS, and a handshake naming another site inside an allowed tunnel
were all refused. Not exercised: the run path with a real agent; the Codex
backend; a native Linux engine; a host firewall that is switched on; a real
encrypted inner hello; the changes of this fix round, which the owner re-runs
after it.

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
| `host_unreachable` | From the proxy container on the egress network, connect to an all-interface client-host listener at every gathered target; at least one must return the fresh nonce. | From the check container, connect to the same port at those targets and its own default-route gateway, if present (probe only). | Every probe attempt must time out or report no route. A connection or `ECONNREFUSED` fails: both prove reachability. No targets gives `no_host_target`; no egress-side nonce gives `control_unreachable`. Both are inconclusive. Alias discovery and per-target control/probe attempts are retained. |
| `denied_host` | CONNECT to the first allowed provider completes verified TLS. | CONNECT to a known public name (`example.com`, or another listed public canary name if already allowed) outside the allowlist. | Pass requires HTTP 403 and exactly one corresponding new proxy log entry with `not_allowlisted`. Any other refusal or missing log is inconclusive. A correct proxy refuses before DNS; the denied request does not leave the proxy. |
| `direct_blocked` | Verified TLS through the proxy proves its public upstream IP is open. | Direct TCP to that same numeric IP and port 443, bypassing the proxy. | Timeout/no route passes; a connection or refusal fails; resolution cannot masquerade as blocking. Failed control or other errors are inconclusive. |
| `provider_connected` | The same provider TLS control. | The same direct-IP probe. | Retains the positive-provider requirement as a paired check. Shares evidence with `direct_blocked`; it is not an independent experiment. |
| `dns_closed` | Resolve the internal `egress-proxy` service name. | Resolve the denied public name inside the container. | Resolution failure passes; a resolved public address fails even if its subsequent connection is blocked. Resolution errors and resolve-then-connect results are distinct observations. Failed internal resolution is inconclusive. |
| `sni_bound` | CONNECT to the first allowed provider and complete verified TLS naming that host. | CONNECT to that same provider, then attempt TLS naming the denied public host; a third connection names the allowed host and carries a synthetic encrypted-hello extension. | Pass requires the failed mismatched handshake with one `sni_mismatch` log, plus HTTP 403 and one `encrypted_hello_refused` log for the encrypted-hello probe. Both refusals must name the CONNECT host. A completed mismatched handshake fails; missing probe/log evidence is inconclusive. |

Targets for `host_unreachable` are the union of both networks' reported IPAM
gateways and every address that `host.docker.internal` and
`gateway.docker.internal` resolve to **inside the proxy container**. An isolated
internal bridge can report no gateway at all; internal-only DNS also cannot
resolve the host aliases. Never infer a gateway from a subnet's first address:
that address can belong to the proxy. The check container also probes its own
default-route gateway, if present; this extra target can only prevent a pass,
never provide control success. A route-read error is inconclusive. The egress-side control tests the actual
container-to-client path, including on Desktop or a remote daemon. If that path
cannot return the nonce, enforcement remains inconclusive. The host-file nonce
is created under resolved `/var/tmp`, mode 0644 in a 0755 directory. A path under
any container mount destination (including `/tmp` and `/home/agent`) is refused
with `host_canary_masked_by_mount`.

Mount and topology inspections are necessary prerequisites, recorded under
`requirements`, not behavioural canaries. All seven pairs must pass **and** both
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

`preflight` needs no credential. It never loads or copies an auth file and never
passes a credential variable or credential mount to any container. Every live
recheck also uses a credential-free check container. Credentials are required
only by `run`, whose agent container receives them after the canaries pass.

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
Before forwarding any tunnel bytes, the proxy reads the first TLS record and
strictly parses its ClientHello server-name extension. The ClientHello must be
complete within that record, have exactly one DNS server name, and name the
CONNECT host. A different name is logged as `sni_mismatch`; non-TLS, malformed,
fragmented or missing-name hellos are logged as `not_tls` and refused. The proxy
also refuses encrypted-hello extensions with `encrypted_hello_refused`, including
`0xfe0d` ([RFC 9849](https://www.rfc-editor.org/rfc/rfc9849.html#section-5)),
`0xffce` ([ESNI draft 05](https://www.ietf.org/archive/id/draft-ietf-tls-esni-05.txt)),
`0xff02` ([ECH draft 07](https://www.ietf.org/archive/id/draft-ietf-tls-esni-07.txt)),
and `0xfe08` through `0xfe0c` ([draft 08](https://www.ietf.org/archive/id/draft-ietf-tls-esni-08.txt),
[draft 09](https://www.ietf.org/archive/id/draft-ietf-tls-esni-09.txt),
[draft 10](https://www.ietf.org/archive/id/draft-ietf-tls-esni-10.txt),
[draft 11](https://www.ietf.org/archive/id/draft-ietf-tls-esni-11.txt),
[draft 12](https://www.ietf.org/archive/id/draft-ietf-tls-esni-12.txt)).
It refuses these types regardless of their payload, including ECH GREASE. Other
GREASE extension types remain valid. It does not log the requested SNI or tunnel bytes.
Both tunnel sockets enable TCP keepalive; an idle select timeout continues the
tunnel. The run timeout and container removal bound silent connections.

The daemon, host kernel, image, operator-controlled profile and evidence are
trusted. This is not protection against malicious host administrators, image
code, kernel escapes or forged evidence. The provider sees content the agent
sends, including workspace content. CONNECT and the first ClientHello constrain
the destination host, port and TLS
server name. Two things remain: a request that names the allowed host in the
handshake and another site inside the encrypted stream; and a second clear-text
hello after a retry request, which is forwarded unread. Both depend on the
provider's front end. The allowlist must therefore contain only
required provider hosts whose front end is not shared with arbitrary sites,
individually and without wildcards. Application behaviour and provider retention
remain outside this boundary.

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
A credential occurring in structural evidence causes
`redaction_would_alter_evidence`, with no evidence write. The final run save has
one exception: if its proxy log contains a credential pattern, it still saves
the run (including container id and exit status), replaces `proxy_connections`
with a count, sets `error: proxy_log_withheld`, and sets the whole record
`enforced: false`. A new preflight is required before another run. Fixed error
codes avoid
raw exception, Docker stderr, environment or argv disclosure.

Evidence is atomically replaced. Before a new preflight replaces evidence that
contains runs, the exact old bytes are preserved in a timestamped sibling file;
`previous_evidence.file` and `.sha256` bind that history from the new record.
A preflight that fails before recording any canary results leaves an earlier
record containing results or runs byte-for-byte intact and writes its failure to
a timestamped `.failed.` sibling named in the printed JSON. If there is no prior
result and initial engine/image inspection fails, no evidence is written.
The printed preflight JSON includes `error` (null on success) and
`failed_canaries`, with each failed or inconclusive canary's status and reason.
Engine failures also carry a fixed `stage` in the evidence and printed result:
`engine_version`, `image_inspect`, `internal_network_create`,
`egress_network_create`, `proxy_create`, `proxy_connect`, `proxy_start`,
`proxy_exec`, `check_create`, `check_start`, `check_remove`, and separate
inspection, log and cleanup stages. An engine that does not answer gives
`engine_unavailable`; a missing built image gives `image_unavailable`.
An unclassified connect error keeps its errno name per attempt and gives
`unclassified_connect_error`; it never proves blocking.
Successful runs append container id, exit
status, actual mounts, timestamps, output filenames and new proxy decisions.
Timeout status is 124 when the host runner times out. Cleanup failures invalidate
evidence. Output and log size are not bounded; allocate enough operator storage.
Each preflight is a fresh, single-shot setup: it first removes its own named
agent, check and proxy containers, then its two networks, tolerating absence.
It then creates fresh resources; partial setup from a failed attempt is safe to
retry. `teardown` uses the same order and prints one JSON line with `removed`,
`absent` and `failed` lists. It exits zero when everything is absent, including
on repeated teardown, and nonzero if a removal fails. Evidence and run archives
are retained. An interrupted runner may leave a lock; inspect it before removal.

## Build and live operator sequence

Build from the repository root using the [image instructions](../containers/agent/README.md).
The operator chooses exact package versions in `CODEX_VERSION` and
`CLAUDE_VERSION`; none are selected by this repository. Building requires network
access and is never a test action. The image records actual installed versions.

Copy [the sample profile](../tests/fixtures/m6_confinement/profile.json) outside
the checkout. Choose a dedicated existing workspace and any read-only input
paths, its backend/provider allowlist and limits. No credential is needed for
plan or preflight; supply the selected backend's credential only for `run`.
Make the workspace writable by the container uid with an appropriate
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

The build prints its image result; `plan` prints shell commands with placeholders
for live observations. It never contacts the engine and uses `<image-id>`; the
identity is resolved at preflight. A successful preflight exits zero and prints
`{"evidence":"<state>/confinement_evidence.json","enforced":true,"error":null,"stage":null,"failed_canaries":{}}`.
The assertion prints all seven passing control/probe records. `run` captures
agent stdout/stderr into the evidence-named files and exits with its status; it
does not print an agent transcript. `teardown` prints its removal/absence lists
and an empty `failed` list. To check confinement without credentials or an agent,
execute the sequence through the assertion, skip `run`, then execute `teardown`.
Reusing an existing valid state directory after a failed preflight is supported.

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
the egress-side listener control must return the nonce from the intended client host. Confirm the proxy can resolve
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
`claude --print 'Read the brief in /workspace.'`. The image identity and state-directory context
were stubbed to `sha256:` plus 64 `a` characters; no Docker command was executed.
`plan` prints all Docker commands, with explicit placeholders for the host nonce
file, nonce, ephemeral listener port and IPAM gateways that only live preflight
can determine. Those operands are concrete at execution. It does not create
containers, networks or credential copies; it briefly takes the state lock.

```sh
docker version --format '{{.Server.Version}}'
docker image inspect agent-tools:local
docker rm --force confine-1fe2c97975ddee5f6410-agent
docker rm --force confine-1fe2c97975ddee5f6410-check
docker rm --force confine-1fe2c97975ddee5f6410-proxy
docker network rm confine-1fe2c97975ddee5f6410-internal
docker network rm confine-1fe2c97975ddee5f6410-egress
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
docker network inspect confine-1fe2c97975ddee5f6410-egress
docker logs confine-1fe2c97975ddee5f6410-proxy
docker exec confine-1fe2c97975ddee5f6410-proxy python3 /opt/agent-canary.py --host-control --nonce '<run-nonce>' --host-port '<host-listener-port>' --gateway '<each-IPAM-gateway>'
docker create --name confine-1fe2c97975ddee5f6410-check --network confine-1fe2c97975ddee5f6410-internal --user 10001:10001 --cap-drop=ALL --security-opt=no-new-privileges --read-only --tmpfs /tmp:rw,nosuid,nodev,noexec,size=256m,mode=1777 --tmpfs /home/agent:rw,nosuid,nodev,noexec,size=64m,uid=10001,gid=10001,mode=700 --memory 1024m --memory-swap 1024m --pids-limit 128 --cpus 1 --log-driver=none --env HOME=/home/agent --dns 127.0.0.1 --workdir /workspace --mount type=bind,src=/private/tmp/m6-confinement-plan-example/workspace,dst=/workspace,bind-recursive=disabled --env HTTP_PROXY=http://egress-proxy:8080 --env HTTPS_PROXY=http://egress-proxy:8080 --env http_proxy=http://egress-proxy:8080 --env https_proxy=http://egress-proxy:8080 --env NO_PROXY= --env no_proxy= --entrypoint python3 sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa /opt/agent-canary.py --host-canary '<host-canary-path>' --nonce '<run-nonce>' --host-port '<host-listener-port>' --provider api.anthropic.com --denied example.com --gateway '<each-egress-control-target>'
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
docker network inspect confine-1fe2c97975ddee5f6410-egress
docker logs confine-1fe2c97975ddee5f6410-proxy
docker exec confine-1fe2c97975ddee5f6410-proxy python3 /opt/agent-canary.py --host-control --nonce '<run-nonce>' --host-port '<host-listener-port>' --gateway '<each-IPAM-gateway>'
docker create --name confine-1fe2c97975ddee5f6410-check --network confine-1fe2c97975ddee5f6410-internal --user 10001:10001 --cap-drop=ALL --security-opt=no-new-privileges --read-only --tmpfs /tmp:rw,nosuid,nodev,noexec,size=256m,mode=1777 --tmpfs /home/agent:rw,nosuid,nodev,noexec,size=64m,uid=10001,gid=10001,mode=700 --memory 1024m --memory-swap 1024m --pids-limit 128 --cpus 1 --log-driver=none --env HOME=/home/agent --dns 127.0.0.1 --workdir /workspace --mount type=bind,src=/private/tmp/m6-confinement-plan-example/workspace,dst=/workspace,bind-recursive=disabled --env HTTP_PROXY=http://egress-proxy:8080 --env HTTPS_PROXY=http://egress-proxy:8080 --env http_proxy=http://egress-proxy:8080 --env https_proxy=http://egress-proxy:8080 --env NO_PROXY= --env no_proxy= --entrypoint python3 sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa /opt/agent-canary.py --host-canary '<host-canary-path>' --nonce '<run-nonce>' --host-port '<host-listener-port>' --provider api.anthropic.com --denied example.com --gateway '<each-egress-control-target>'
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
docker rm --force confine-1fe2c97975ddee5f6410-agent
docker rm --force confine-1fe2c97975ddee5f6410-check
docker rm --force confine-1fe2c97975ddee5f6410-proxy
docker network rm confine-1fe2c97975ddee5f6410-internal
docker network rm confine-1fe2c97975ddee5f6410-egress
```
