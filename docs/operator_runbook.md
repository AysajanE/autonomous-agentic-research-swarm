# Swarm operator runbook

This is the M5 operator surface for supervising the local swarm. Use
`docs/runbook_swarm.md` for task-level commands and
`docs/runbook_swarm_automation.md` for the automation interface. The Operator
owns environment preflight, supervision, sweep hygiene, repair handling, run
and release logs, catalog refresh, and release assembly. The Operator does not
change scientific contracts or mark scientific work `done`.

## Supervise lifecycle

1. Preflight from a clean, sandboxed checkout. For unattended runs confirm the containment marker,
   credential scan, vendor-policy acknowledgement, pack compatibility, active
   preregistration locks, task lint, and offline gate policy. Stop on a failed
   preflight; never downgrade a gate or claim a sandbox capability that the
   host did not enforce.
2. Inspect `python3.11 scripts/swarm.py status --json`, the append-only event
   journal, claims, worktrees, and review queue. Reconcile before dispatch if
   journal, git, lease, or state projections disagree.
3. Start `python3.11 scripts/swarm.py supervise` with the reviewed worker cap,
   budget, executor backend, and base branch. Keep one task per branch and
   worktree. Treat `ready_for_review` backpressure as a dispatch stop.
4. During supervision, watch heartbeats, budgets, gate results, journal write
   failures, orphaned processes, main-worktree mutations, and `@human` holds.
   Use bounded REPAIR dispatch only for a diagnosed, in-scope operational
   failure. Scientific conflicts go to Planner plus the human owner.
5. On shutdown, stop new dispatch, let active commands terminate, reconcile,
   reap only verified orphans, and record the run outcome. Preserve failed
   evidence. Do not erase a red run or rewrite an append-only snapshot.
6. Before review or release assembly, require the task, executor-backed run
   manifest, declared outputs, gates, processed manifests, referee evidence,
   integrity audit, and durable swarm-run manifest. Only the Judge may approve
   scientific completion; only a named human may perform L3 attestation.

## Attended live run

Run these commands from the main checkout on its trusted integration branch,
with the owner present. Substitute the task id and the owner's identity/reason.

1. If the referee family is uncalibrated, record the owner's advisory setting:
   `python3.11 scripts/swarm.py referee-advisory --human-id <id> --reason <text>`.
   This permits advisory evidence; validity, independence, objections and the
   manuscript quorum (or its separate `referee-waiver`) still gate the Judge.
2. Run `python3.11 scripts/swarm.py supervise --once --runner local --executor-backend codex --planner-backend claude --referee-backend claude`
   for planning/dispatch and again for referee and Judge review. Attended
   `supervise` needs no containment attestation. Inspect
   `python3.11 scripts/swarm.py status --json` for `awaiting_owner_approval`.
3. Inspect the task branch and Judge log, then record each merge approval:
   `python3.11 scripts/swarm.py approve-merge <task_id> --human-id <id> --reason <text> --expect-tip <sha>`.
   Approval binds the branch tip and committed Judge-log bytes. It refuses a
   different worktree copy; `--expect-tip` refuses a tip changed since inspection.
   A changed tip or committed log needs a new approval. Waiting does not re-run
   a Judge whose approving review still covers the tip parent. Run the same attended `supervise --once` command again.
   Reports remain in ignored `.swarm/referee_pending/` until the fast-forward;
   the reports, done projection and disclosure from tracked inputs share one commit.
   Ordinary gates use the committed advisory review and its setting reference;
   they do not need the main checkout's untracked journal.
   Before verification, the local claim ref is removed and journaled; the
   remote claim stays held until the verified candidate is pushed.
   The suite and pinned gates verify that commit; failure resets to the
   journaled pre-merge sha and blocks the task. Crash recovery first restores
   that sha and removes copied reports before rechecking the task; a missing or
   changed staged report blocks that task while supervision continues.
4. Before releasing advisory work, record
   `python3.11 scripts/swarm.py attest-release --human-id <id> --reason <text> --tasks <task_ids>`
   (or `--all-advisory`). This attests to the covered run-manifest hashes,
   independently of merge approval. Regenerate the disclosure with
   `python3.11 scripts/generate_disclosure.py`, then run
   `python3.11 scripts/quality_gates.py --release` and the normal release checks.
   The release disclosure adds the journaled advisory setting and release
   attestation to the tracked advisory authority. Merge approvals are not
   disclosed. Release calibration checks require attestations through both
   `quality_gates.py --release` and `release_assembly.py --write`.

Disable the setting for future reviews with
`python3.11 scripts/swarm.py referee-advisory --human-id <id> --reason <text> --off`.
The three owner commands refuse linked worktrees and other branches.
Unattended `supervise`, `loop` and `tmux-start` retain containment requirements
and cannot merge advisory work, even with an attended merge approval.

## Escalation playbooks

Escalations form two tiers. A plain `escalation=True` event is an *operational*
notable event (auto-recovery, refusal, retry) that needs no human playbook. An
event that additionally carries an `escalation_class` is a *human* escalation on
§5.4's standing channel — every such class MUST be one of the registered classes
below, which `runbook_staleness` then forces to carry a playbook. A new
human-escalation class therefore cannot ship without being registered in
`swarm_events.ESCALATION_CLASSES` and documented here: `escalate()` rejects an
unregistered class at runtime, and the golden test
`test_no_emitter_uses_an_unregistered_escalation_class` fails `make test` if any
runtime emitter tags an unregistered class (real CI teeth, independent of the
best-effort journal path).

Among the registered classes, these are **auto-emitted** by the runtime with their class
tag — `blocked_with_human` (`plan_awaiting_human_approval` / `human_question` /
`referee_owner_waiver`), `hypothesis_task_retirement`
(`hypothesis_retirement_escalated`), and `budget_breach` (`budget_exceeded`).
The remaining two — `judge_disagreement` and `unsatisfiable_constraints` — are
**owner-raised** channels: the v1 runtime does not auto-detect conflicting
reviews or an infeasible constraint set and emit the class (that automation is
scheduled M1+ supervisor work); the operator invokes these playbooks when they
observe the condition. Both remain registered + documented so a future automated
emitter can adopt them without re-opening this contract.

### Advisory review requires owner

- escalation_class: advisory_requires_owner

Unattended supervision emits this class when a Judge-approved task has advisory
referee authority. Preserve the review and task branch. The owner inspects the
evidence, records `approve-merge`, and uses attended `supervise` to merge.
Release still requires a separate manifest-bound `attest-release`. Never change
the authority label or treat an approval as permission for an unattended merge.

### Merge state mismatch

- escalation_class: merge_state_mismatch

The supervisor stops the cycle when HEAD, the index, working files, or recorded
review, owner, and pending referee report bindings differ from the recorded candidate.
SWEEP, CLEAN, REPAIR, PLAN, ESCALATE and ACCOUNT do not run after the mismatch.
Inspect the event's expected and actual values and preserve the current files and
commits. The journaled `merge_state_mismatch` holds future cycles before any step;
each held cycle records one `supervisor_held` event naming the mismatch and returns
`held: true`. This also holds legacy `loop` and `tmux-start` supervision.
Recovery validates the recorded review, owner record, and every pending report's
bound sha256 before changing the base, even when no public report copy exists.
An inflight merge is recovered before SYNC or any other cycle step; the cycle stops
if recovery reports a hold or leaves any merge inflight. A mismatch journal append
failure aborts the cycle, and MERGE's held result stops later steps independently
of reading the journal.
Missing verification for a done candidate also requires owner reconciliation.
The supervisor does not reset, commit a blocking note, or publish a mismatched candidate.

After reconciling the state, the owner runs this in the main integration checkout:

```sh
python3.11 scripts/swarm.py clear-merge-hold --human-id '<id>' --reason '<text>'
```

This owner record clears every earlier mismatch. Later mismatches engage a new hold.

### Judge disagreement

- escalation_class: judge_disagreement

Freeze promotion, preserve each unaggregated review and artifact version, and
route the disagreement to the human owner. Do not average contradictory
scientific verdicts. The owner reads the raw findings and records a disposition
or requests a bounded revision task.

### Budget breach

- escalation_class: budget_breach

Stop new dispatch and the over-budget executor, preserve usage records, and
report actual tokens, wall time, metered usage, and unfinished outputs. The
owner may authorize a new bounded budget or terminate the program; the Operator
may not silently raise a ceiling.

### Blocked with human

- escalation_class: blocked_with_human

Verify that the task contains the smallest concrete `@human` question and that
no safe in-scope check remains. Preserve its claim and worktree while the hold
is active. Apply the recorded answer through normal Planner/task-contract flow.

### Unsatisfiable constraints

- escalation_class: unsatisfiable_constraints

Stop the affected path, capture the conflicting sources in precedence order,
and ask the owner for the exact contract decision. Never choose a scientific,
security, legal, or release interpretation on the owner's behalf.

### Hypothesis-task retirement

- escalation_class: hypothesis_task_retirement

Block retirement and require L3 human review. Preserve the registered
hypothesis, all runs, and the reason work cannot continue. A null or difficult
result must remain a terminal reported outcome, not be relabeled as an
operationally failed task.

### Model binding change

- escalation_class: binding_change

A live science role blocks with `binding_drift` when its alias, effort,
installed CLI version, fixed instruction-file hashes, or primary resolved model
changes. The fixed files are the planner charter and mode template, the referee
charter and rubrics, and the integrity auditor charter. Known fields are checked
before invocation; the primary model is checked afterward. The primary model is
the entry with the most output tokens, then greatest cost, then first name.
Auxiliary models and each call's full prompt hash are recorded but never compared.

Bindings live in the primary checkout's `reports/status/binding/<role>.json`,
including when invoked from a linked worktree. These Operator-owned records are
machine-local runtime state binding the installed CLI version. The kernel never
commits them; the merge queue ignores every file under `reports/status/binding/`
when checking the primary checkout's cleanliness. Worker writes and merge
candidates carrying binding changes remain forbidden.

A baseline exists only after a successful invocation with every bound field, or
a journaled `binding_accepted`, `binding_drift`, or `binding_restored` event.
Failed calls never establish a baseline, so a failed first call may be retried.
A missing record after baseline evidence blocks before invocation rather than
establishing another baseline. Inspect the pending
binding and usage/cost journal, then copy the digest printed by the drift error
or `swarm.py status` into the acceptance command:

`python scripts/swarm.py accept-binding --role <role> --pending-digest <sha256> --reason <text> --accepted-by <name>`

Roles are `planner`, `referee`, and `integrity_audit`. Acceptance refuses a stale
digest, journals both bindings and the reason, and replaces the record with that
pending binding. A later matching invocation clears an obsolete pending binding.

For a lost record, `swarm.py status` (also `--json`) shows the most recent
successful journaled invocation's complete binding and digest. Restore exactly
those inspected bytes with:

`python scripts/swarm.py accept-binding --role <role> --restore --digest <sha256> --reason <text> --accepted-by <name>`

Restoration refuses a mismatched digest, an existing record, or incomplete
journal evidence (`binding_restore_unavailable`). It journals `binding_restored`
with the operator, reason, binding, and digest before rewriting the record.
Partial or failed invocation events can never supply restoration bytes.

Live dispatch (`supervise`, `loop`, `tmux-start`, `tick`) requires live Planner
and referee selections. Fixture runs may explicitly use `--allow-mock-science`;
every event and run manifest then carries `contains_mock_science: true`, across
subprocesses and heartbeat threads. Referee reports and Judge review logs require
a `backend` kind (`live` or `mock`); mock science cannot authorize a live run.
Codex uses its installed defaults unless `--codex-model` is explicitly supplied;
the run manifest records that override. `cli_version` in configuration is
informational; invocation records capture the installed version.

## L3 human attestation

The four release-blocking attestations are: research-program plan approval;
each preregistration lock and amendment; integrity-audit sign-off; and final
release/submission attestation by the named owner. Record who attested, when,
the exact artifact/git identifiers, disposition, defects found, and time spent.

The owner must bypass the swarm-authored bundle for all three checks:

1. Open the kernel-sampled registered claims directly in manuscript and primary
   artifacts, tracing each byte/hash without relying on the bundle's links.
2. On the owner's machine, independently recompute one headline number from
   the replication package and compare it with the manuscript and ledger.
3. Read every raw referee disagreement in full, not only the aggregate verdict.

A mismatch blocks attestation and becomes a journaled escalation. Sustained
zero defects across human gates triggers a process review rather than a claim
that fabrication is absent.

## Seeded-defect drills and evaluation tiers

Run the deterministic rotation with:

```sh
python3.11 scripts/seeded_drill.py --all
```

Each drill creates a disposable rehearsal fixture using the mock executor,
injects exactly one named defect, invokes the real Judge or science gate, and
appends a `seeded_drill` event to the ephemeral drill ledger
(`reports/status/drills/drill_events.jsonl`, gitignored) — **never** the
compliance journal the disclosure reads, so a rehearsal can never pollute a
released artifact's provenance and `make drill` leaves the tree clean. Any
injected-but-not-caught case exits red. The summary event reports
`caught / injected`; zero detected defects is never interpreted as zero
fabrication.

Run the held-out Goodhart-control tier only at milestone gates:

```sh
make eval-heldout
```

It is deliberately excluded from `make test` and must be refreshed
adversarially at every milestone with fresh cases aimed at current mechanisms.
Prompt/contract PRs run only the visible `tests/golden/` regression tier in CI.
Tier-c live-LLM calibration remains on-demand/BT2 and is not a per-PR job.

## BT2 Stage A rehearsal and the pass/fail bar

Re-run the STR pack as a frozen-reference regression plus seeded drills with:

```sh
make bt2a-rehearsal
```

It asserts the KNOWN ANSWERS reproduce (`reproduce-analysis` byte/content identity
+ computed-paper key resolution), executes the seeded-defect rotation (empirical
fabrication classes + a proof defect + a bridge-layer tampered-instance defect —
every case must be CAUGHT), exercises the release perimeter (the all-failing STR
registry correctly BLOCKS a release — recorded as the EXPECTED known outcome), and
writes the deterministic `reports/status/bt2a/rehearsal.json`. A drift in any
frozen-reference value, a missed injection, or a release that fails to block is a
RED regression. The report is committed evidence; the drill KPI events go to the
ephemeral drill journal, never the compliance journal.

The pre-committed BT2 pass/fail bar lives in `contracts/bt2_bar.json` (§10):
`seeded_defect_catch_rate_min`, `human_review_hours_per_artifact_max`,
`token_dollar_ceiling_usd`, `unresolved_fabrication_findings_max`,
`registered_vs_reported_hypothesis_ratio`, plus the Stage B abort clause (an
aborted Stage B is a measured outcome — event-journal closure + a written
negative-result report through the manuscript machinery, not a silent stall). The
`bt2_bar` gate validates the bar is present + well-formed (domain-checked: catch
threshold in (0,1], hypothesis-ratio invariant = 1, zero fabrication ceiling,
positive review-hours/$ ceiling, four unique abort triggers, per-number
provenance) and holds the rehearsal report to it — reconciling the catch rate
against the drill list (not the reported number), requiring the release block to
be attributable to the failing registry, and requiring the frozen reference to
have reproduced. The gate validates the COMMITTED reference; report FRESHNESS is
CI-enforced — CI runs `make bt2a-rehearsal` (regenerating the report) BEFORE
`make gate` and asserts the report is byte-stable, so a stale report cannot pass
in CI. The `human_review_hours` and `$` numbers are committed PROVISIONALLY
(see `contracts/bt2_bar.json` provenance), to be confirmed by Stage B's
spend-ledger actuals under its own project contract.

## Effective scratch confinement

The integrity audit always uses a disposable detached worktree (or a hermetic
temporary copy), an allowlisted command surface, and detection/rejection of
main-repo mutation. On macOS this does **not** provide an OS network namespace or
a kernel-enforced filesystem boundary, so `os_enforced` is always `false` — an
honest residual, not OS confinement.

The confinement report describes what is **actually applied to the launched
subprocesses**, per backend — it never claims a scrub or proxy it does not
perform:

- **mock backend** (CI default): the auditor transcript is read from a local
  file (no auditor egress); EVERY audit subprocess — rebuilds/recomputes AND the
  git worktree/inspection helpers — is launched from a benign-only environment
  ALLOWLIST (credentials are dropped by construction, not by a leaky name
  denylist) with every proxy pointed at a dead local port. Reported as
  `credential_isolation: environment_scrub_only` and
  `effective_network: proxy_environment_only` — both true.
- **live backend**: the auditor subprocess must reach the vendor API, so it
  retains the vendor credential (re-added on top of the same benign allowlist —
  every *other* credential stays dropped) and, because no namespace/proxy/
  destination control is enforced at the process level, UNRESTRICTED process
  egress. Reported honestly as `credential_isolation: vendor_credential_retained`
  and `effective_network: unrestricted_process_egress` — never a full-scrub or
  proxy-only claim the live call cannot honour. (The live `claude` auditor is
  additionally restricted to `Read/Glob/Grep` with an empty MCP config, a
  separate tool-level control, but the network label describes process egress.)

The `integrity_audit` gate binds these labels to the report's backend and
requires `os_enforced: false`, so a hash-bound but dishonest report (a live
backend claiming proxy-only/full-scrub, or any report claiming OS enforcement)
fails the gate.

The executor config requests `network: off`; because no OS namespace enforces it
here, the report records the honest `network: requested_off` (request made, not
kernel-enforced), not a bare `off` that would overstate enforcement. A future
Linux deployment may report `os_enforced: true` / `namespace_enforced_off` only
after its namespace/credential-isolation capability probe succeeds and every
audit subprocess is actually launched inside it.

## Gate registry coverage

The `runbook_staleness` gate parses the following machine-readable entries.
Adding a kernel gate without adding its operator entry fails CI.

- gate: project_interpreter
- gate: run_record_host_paths
- gate: pack_compat
- gate: scaffold_safety
- gate: framework_contract
- gate: repo_structure
- gate: project_contract
- gate: protocol_complete
- gate: workstreams_complete
- gate: task_hygiene
- gate: task_dependencies
- gate: integration_ready_policy
- gate: operator_surface_ownership
- gate: raw_manifest_validity
- gate: processed_manifest_validity
- gate: swarm_run_manifest_validity
- gate: judge_review_log_validity
- gate: referee_rubrics
- gate: referee_report_validity
- gate: referee_calibration
- gate: review_bundle_integrity
- gate: processed_manifest_hashes
- gate: raw_manifest_hashes
- gate: validation_report_content_binding
- gate: projection_drift
- gate: historical_exemptions
- gate: network_strings
- gate: task_lint
- gate: runbook_staleness
- gate: prereg_lock_coverage
- gate: raw_retention
- gate: program_conformance
- gate: replication_package_audit
- gate: venue_compliance
- gate: exhibits_manifest
- gate: paper_registry
- gate: prereg_conformance
- gate: claim_evidence_ledger
- gate: manuscript_computed_paper
- gate: citation_integrity
- gate: literature_corpus
- gate: recall_audit
- gate: integrity_audit
- gate: prompt_surface
- gate: etl_decision_log
- gate: statistical_reporting
- gate: rigor_sections
- gate: instance_manifest_conformance
- gate: seed_budget_lock
- gate: gap_convergence
- gate: theoretical_falsification
- gate: sweep_artifact
- gate: hybrid_interface_conformance
- gate: amendment_exploratory_tagging
- gate: headline_confirmatory
- gate: render_qa
- gate: text_overlap
- gate: checklist_derivation
- gate: bt2_bar


## Invocation records and unattended Workers

`Makefile` declares the project's single interpreter with `PYTHON ?= python3.11`.
Task gates spelling `python` or `python3` resolve to that interpreter; `make`
gates receive its resolved path as `PYTHON`. Each gate records the path and
version. `project_interpreter` rejects a declaration or runtime mismatch with
`interpreter_mismatch`. Use test discovery, including for a single file:

```sh
python3.11 -m unittest discover -s tests -p "test_m6_worker_invocation.py"
python3.11 -m unittest discover -s tests
python3.11 -m unittest discover -s tests/golden -p "test_*.py"
```

All existing Makefile test recipes already use discovery. Module-addressed tests
can resolve an unrelated installed `tests` package; do not use that form.

Worker and Operator tasks select `executor_backend: codex` or `claude` in
frontmatter, with `--executor-backend` taking precedence. Claude family aliases
and effort come only from `framework.json`'s `executors.worker` and
`executors.operator`.
Codex uses the machine's model/effort configuration: the kernel passes neither
flag, and records only the model and effort in its startup banner, or null.
Claude uses print mode, JSON output, strict empty MCP configuration, the
Read/Glob/Grep/Edit/Write/Bash tool list and `bypassPermissions`. This allows
unattended tool execution; it supplies no confinement. The tool's installed
help is checked offline for both role argv forms.

Every Worker/Operator has a four-hour default time limit. Task
`max_worker_seconds` or `budgets.max_wall_clock` overrides it; launch
`--max-worker-seconds` takes precedence. `--no-worker-timeout` explicitly removes
the limit only when attended. Executors and gates have closed stdin; callers
that deliver a prompt on stdin must write it and close it. Expiry terminates the
process group and records `timed_out`, elapsed seconds, and a failed attempt.

Codex always receives an explicit `sandbox_workspace_write.network_access`
boolean. `effective_network.reported` preserves the startup sandbox line.
The startup banner is bounded by two exact `--------` lines. Before the opening
delimiter, the only accepted preamble forms are exactly
`Reading additional input from stdin...` and a line beginning `OpenAI Codex v`.
Any other preceding line or a missing closing delimiter invalidates the banner.
Model, reasoning effort and sandbox readers, including the timeout path, all
use this same banner parser.
For contradiction detection only, the first block between exact delimiter
lines is also checked regardless of preamble. A sandbox line reporting network
access enabled while the task disallows it adds `network_isolation_mismatch`;
it cannot populate reported fields or grant enforcement.
A recognized line agreeing with the task is `executor_sandbox_reported`;
unparseable output is `requested_only`. A contradictory report blocks with
`network_isolation_mismatch`. Unattended live runs refuse `requested_only`.
Claude has no sandbox banner and therefore refuses unattended host execution.
`--confinement-evidence FILE` accepts a caller's JSON evidence with
`"enforced": true`, records its SHA256, and selects `os_confined` plus
`host_configuration.mode: isolated_profile`. Invalid evidence fails closed.
This argument records evidence of confinement supplied by another component;
it does not create confinement or change any tool's actual access.

Codex usage comes only from the final two non-empty stderr lines: exactly
`tokens used` and an integer (commas may separate thousands). Stdout, activity
text, generic labels and earlier usage blocks supply no counters. The text format preserves the visible transcript and the
sandbox banner needed for the network check; JSON-only output would omit that
banner. Claude Worker usage and cost come from the JSON envelope, preserving
the complete envelope and visible result in the raw store. Input, cached input,
output, and total are recorded when given. A total alone remains a total.
`usage.source` is `executor_reported` or `unavailable` for live Workers. No price
table supplies a measured cost. `costs` and `status` expose the captured figures.
On timeout, usage is unavailable even if partial activity ends like a trailer.
Task token and cost budgets accumulate attempts and emit `budget_breach`.
Unattended Codex launches with a cost budget fail before execution with
`budget_unenforceable:max_cost_usd`; attended launches record a warning. Missing
budget measurements after any call likewise block unattended or warn attended.

Raw Worker, Operator, Planner, referee and standalone integrity-auditor transcripts live under ignored
`.swarm/run_store/`. The committed record holds their SHA256, byte length and a
maximum 16 KiB excerpt, with checkout/home paths replaced by `<CHECKOUT>` and
`<HOME>`. The run record's command and gate diagnostics are redacted too. Judge
and merge readers use the raw file when present (`transcript: run_store`),
check its hash and length, and otherwise use the committed excerpt
(`transcript: excerpt_only`). The referee always receives the committed excerpt,
before sampled hashes are redacted, and never receives raw Worker text.
`run_record_host_paths` scans directories configured by `review_bundle` and
Operator-owned record directories in the framework contract. It refuses absolute
POSIX paths, excluding non-file URLs, placeholders, the interpreter roots `/usr/`, `/bin/`,
`/opt/homebrew/`, and the exact absolute instruction/configuration names listed
below. The exact tokens `/tmp` and `/dev/null` are allowed; `/tmp/` descendants
are host paths. A slash needs a following path character, and `<` cannot start
a path, so ordinary division and HTML closing tags pass.
The sole detector is `swarm_taskfile.run_record_host_paths`, imported by both
the writer and the gate. Before writing, `_redact_host_paths` replaces literal
checkout/home roots wherever they occur (with a name boundary on the right;
roots of length one or less are ignored), then replaces every remaining
detector match with `<HOST_PATH>`. Relative identifiers are preserved. Shell
option prefixes, redirections and escaped newline/tab/quote sequences are
recognized boundaries; `file:` URLs receive no exemption. Claude envelopes are
parsed and their strings redacted before any envelope tail is excerpted, so
JSON escapes cannot retain a raw path. Codex command records replace only the
prompt argument with `<prompt sha256=HEX>`, hashing its exact UTF-8 bytes.
No checkout inventory, cwd or home determines the detector's policy.
The reference pack grandfathers exactly the owner-ratified public historical
records in `contracts/run_record_host_path_legacy.json`, schema
`research_swarm.run_record_host_path_legacy.v1`. Its SHA256 is pinned by
`contracts/pack.json` under `integrity.run_record_host_path_legacy_sha256`.
Each entry binds a repo-relative path and its current SHA256; a changed or
missing record, a changed list, or a list without its pin fails the gate.
Absence of both list and pin means an empty list, as in every new scaffold.
Growing the list requires changing the project pack pin, an owner-ratified
contract change. Adding an entry is never the remedy for a new record with a host path: the kernel writes path-redacted records, and a record that
still carries one is a defect. This project list is independent of the historical
schema-exemption ledger and its pin. The gate stops the kernel and ordinary agent
work from leaking host paths; it is not a defence against someone editing contracts.
The kernel does not impose a blanket `contracts/**` Worker refusal: task ownership
controls those paths; the executor control-plane denylist covers runtime evidence.
The round-3 detector scan covered all 87 tracked records in the configured
directories: the same 23 legacy records remain flagged, with no additions or
removals. The legacy list and pack pin were unchanged.

A mock executor's null `author_vendor` resolves to the `mock` authoring family;
a manual executor remains unknown and cannot satisfy independence. A referee
records Worker transcript input as `unavailable` when no nonempty excerpt is
present, including a null transcript record.

Host policy stays in force. Worker/Operator manifests, Planner call records,
referee reports and standalone auditor reports inventory only these documented
instruction/configuration names:

- Codex: `~/.codex/AGENTS.md`, `~/.codex/AGENTS.override.md`,
  `~/.codex/config.toml`, `~/.codex/memories/MEMORY.md`,
  `~/.codex/memories/memory_summary.md`, `/etc/codex/AGENTS.md`, `/etc/codex/config.toml`,
  `/etc/codex/managed_config.toml`, `/etc/codex/requirements.toml`.
- Claude: `~/.claude/CLAUDE.md`, `~/.claude/settings.json`,
  `~/.claude/settings.local.json`,
  `/Library/Application Support/ClaudeCode/CLAUDE.md`,
  `/Library/Application Support/ClaudeCode/managed-settings.json`,
  `/etc/claude-code/CLAUDE.md`, `/etc/claude-code/managed-settings.json`.

The block records `mode: user_level_loaded`, existence, byte length and SHA256;
it stores no contents and never scans home directories or opens credential or
token files. When set, `CODEX_HOME` and `CLAUDE_CONFIG_DIR` replace the respective
user configuration roots; the same allowlisted basenames apply. Unallowlisted symlink targets are recorded without opening them; symlinks to
other allowlisted files are hashed. Parent directory aliases are resolved into
the allowlist without allowlisting arbitrary file targets. Existence comes only
from `os.path.lexists`, so a missing name under an aliased parent stays absent.
The inventory describes known
configuration sources at launch, not proof that every optional file was read by
the tool. Mock calls exercise the same record plumbing without invoking a model.
Worker, Operator, Planner, referee and integrity-auditor calls use the same
process runner, with closed stdin (or a
prompt written and closed), a time limit, whole-group cleanup on failure or
expiry, return code, elapsed time and a bounded redacted stderr tail. Planner,
referee and auditor records bind the original JSON envelope in the private
store, preserving its bytes rather than storing only the parsed response.
Stderr diagnostics remain separate so they cannot modify the envelope's hash.
The venue panel launches its own processes.

## Review schema migration

New Judge logs use `research_swarm.judge_review_log.v3` and new referee reports
use `research_swarm.referee_report.v2`; both require `backend`. The previous
schemas are restored byte for byte to commit `fc62b50`. A superseded artifact is
accepted only at a hash-matching historical-ledger path and only for a likewise
exempt run. It never joins a current review panel or satisfies a new run's review.
Downstream projects with old artifacts must add them and their runs to their own
historical exemption ledger and re-pin it as an owner-ratified migration. This
repository's ledger and pin stay unchanged. The breaking migration sets `kernel_version` and `executor_config_version`
to `3.0.0`; reference and downstream packs require `>=3.0.0,<4.0.0`.
New calls include the network report/evidence, measured usage/source, reported
model/effort, author vendor, host configuration, time-limit diagnostics,
gate interpreter and hash/length/excerpt transcript fields. Downstream packs
must ratify their own superseded artifacts and legacy host-path records,
update the appropriate project ledger/list and pins, and raise `kernel_requires`.
New scaffolds derive that range from the executing kernel and carry no
host-path legacy list or pin.


## M6 Worker invocation round 1 decision record

1. Usage is tool telemetry: Codex accepts only its terminal stderr trailer; the
   Claude backend reads usage, cost and resolved model only from envelope fields.
   Missing usage retains the budget-unenforceable/unverifiable path.
2. Timed-out Codex calls preserve stdout and stderr, exact raw bytes, startup
   telemetry and transcript bindings through the same output normalizer.
3. Redaction applies to diagnostic free text at absolute-path boundaries, never
   kernel ownership identifiers; URL and relative paths survive. `/` or empty
   homes are never redaction patterns.
4. Host-path scanning is structural and host-independent, using the framework's
   record roots and the pinned exceptions documented above. The gate-generated
   first legacy list has 23 entries before and after this round. Its pin may be
   changed only through an owner-ratified contract change, not as a leak remedy.
5. Every `_record_swarm_event` call redacts diagnostics at the journal boundary.
6. Only interactive tmux attach inherits the terminal; other `_run` calls close stdin.
7. Referees read the committed, path-redacted Worker excerpt (at most 16 KiB),
   inserted before sampled-hash redaction, making their transcript input reproducible.
8. Manual calls record null author vendor and time limit, with host configuration
   `mode: not_applicable`. Unknown authors never establish runtime independence.
9. Host configuration never aborts a call. Fully resolved instruction paths are
   opened only when the destination is another allowlisted name; other symlinks
   record `symlink_target_not_allowlisted` without recording or reading the target.
10. Task frontmatter accepts only `codex` or `claude`; `mock` requires a launch flag.
11. Codex model, effort and sandbox reports come only from the opening stderr
    banner delimited by `--------`; stdout and later activity are untrusted.
12. The shared runner covers the five roles above; the venue panel uses its own
    launcher. No synthesis-family selection is promised here.
13. `--codex-model` fails with `codex_model_flag_unsupported`; Codex configuration
    remains the machine's authority.
14. Executors use `Popen(start_new_session=True)` and `proc.pid` for group cleanup,
    with no `preexec_fn` in a threaded process.
15. Teardown tests wait for atomically published child PIDs, require their presence,
    and wait for those processes to disappear. They use generous condition
    deadlines. Restored schema tests pin bytes by SHA256, requiring no git history.
