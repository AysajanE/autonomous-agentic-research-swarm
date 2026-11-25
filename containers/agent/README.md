# Tool-agent image

Build from the repository root. This is an attended operator action with network
access; tests and `make gate` never build an image. Set `CODEX_VERSION` and
`CLAUDE_VERSION` to the exact package versions the operator selected:

```sh
docker build --file containers/agent/Dockerfile \
  --build-arg CODEX_VERSION="$CODEX_VERSION" \
  --build-arg CLAUDE_VERSION="$CLAUDE_VERSION" \
  --tag agent-tools:local .
```

Missing version arguments fail the build. No tool version is selected by this
repository. Python 3.11, git, Node and the two CLIs are installed; their reported
versions are saved in `/opt/agent-tools.json`. The default user is uid/gid 10001,
with an empty `/home/agent`. No operator configuration, credentials, MCP settings,
hooks or memory are copied into the image. Keep secrets out of the build context.

The same trusted image runs the egress proxy and trusted preflight canaries.
Agent containers have a writable home tmpfs, a temporary-files tmpfs and the
workspace bind. Codex receives only a temporary read-only auth copy (host mode
0600 inside mode 0700) and runs as the caller's non-root uid/gid so it can read
that copy. Claude receives one environment credential and uses uid/gid 10001.
The proxy also uses uid/gid 10001. Confirm uid mapping on the target engine.

Runtime requires Docker Engine server 28.0.0 or newer and an existing, caller-owned
0700 state directory supplied by `--state-dir` or `SWARM_CONFINE_HOME`, outside
git worktrees and agent-visible mounts. An echoed isolated-network option is
insufficient: every run requires the behavioural control/probe pairs.

See [the confinement guide](../../docs/confinement.md) for profiles, evidence,
networking assumptions and live validation. Rebuild and rerun preflight after
changing the image. A successful build alone proves no confinement property.
