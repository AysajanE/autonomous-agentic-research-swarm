# Program execution layer

This lane supplies a scheduler candidate with offline controls for Python 3.11 and POSIX.
It is separate from `swarm.py supervise`. It grants no scientific approval and
never lands a branch. The runtime must permit Git, process groups and `ps`.

## Composition

`program_graph.py` and `workstream_brief.py` validate the trusted mode floor,
derive dependencies and bindings, and lint/render the full briefs and charters.
The four runtime modules compose those inputs:

1. **Scheduler** (`workstream_scheduler.py`): pin the program, dispatch disjoint
   ready work, collect committed outputs, apply verification and binding barriers,
   and retain state across a scheduler restart.
2. **Session** (`workstream_session.py`): acquire a program/node claim, supervise
   one process group, ingest progress and reported usage, checkpoint and resume.
3. **Store** (`artifact_store.py`): transfer immutable file references and their
   author/input records between isolated worktrees.
4. **Integration** (`program_integration.py`): admit real branch diffs, assemble
   interface-first candidates and run their acceptance commands.

A workstream begins at the frozen base commit. Its inputs are copied from the
store into ignored `.swarm/inputs/<artifact_id>/artifact` paths. Inputs never
arrive by merging a producer branch. The agent commits its own work, checkpoints
its declared outputs and exits. The scheduler checks cleanliness, files outputs
with the session's author record and consumed edges after its lease is released, and retains their exact
references. A verifier uses another backend according to the **store's** author
records. Its verdict must cover exactly its targets and the hashes collected at
producer completion. Agreement releases verified dependencies; disagreement and
abstention retain the barrier and escalate. Synthesis uses the Principal's binding
without a fallback family. Integration admits finished branches and calls
`assemble`; admission uses fully qualified branch refs and each admitted tip must
equal its producer's collected commit. A later phase starts at that candidate commit.

## Configuration and commands

The schemas are `scheduler_run_v1.json`, `scheduler_state_v1.json`, and
`verification_verdict_v1.json` under `contracts/schemas/`, with version names
`research_swarm.scheduler_run.v1`, `research_swarm.scheduler_state.v1`, and
`research_swarm.verification_verdict.v1`.

A run configuration contains:

| Field | Meaning |
| --- | --- |
| `program` | Graph path inside `repo`. Its template must be the repository's mode template. |
| `repo`, `base_ref` | Main repository checkout and initial commit ref; the resolved commit is frozen on first run. |
| `state_dir`, `store`, `worktree_parent` | Three disjoint, explicit directories outside all registered repository checkouts. The store also refuses other Git worktrees. |
| `workspace` | Optional `worktree`, `branch`, `integration_worktree`, `integration_branch` templates. Defaults: `ws-{program_id}-{node_id}`, `ws/{program_id}/{node_id}`, `int-{program_id}-{node_id}`, `integration/{program_id}/{node_id}`. Worktree names must be single safe components and branches must remain in their program's `ws/` or `integration/` namespace. |
| `launch_profiles` | Map `<role>:<family>` to a profile file. Every supplied profile is validated; missing bindings are refused at node preflight. No live profiles ship here. |
| `charters` | Role to readable charter file. Relative profile/charter paths resolve against `repo`. |
| `session_protocol` | Defaults to `contracts/execution/session/protocol.md`; its sibling manifest must match its name and hash. |
| `confinement_evidence` | Profile name to evidence file. Confined nodes need configured evidence; the session checks its content and enforcement. |
| `limits` | Lease TTL (integer, at least 2 seconds; default 60), stall clock (1800), checkpoint clock (900, null disables), TERM grace (5), probe refresh (30). Positive durations are seconds. Parallelism, review depth and attempts come from graph `limits`. |
| `lease_remote` | Null by default for local claims, never an implicit push. Only an explicitly named remote enables remote claim transport. |
| `integration_ignore_paths` | Scope exemptions passed verbatim to admission; empty by default. |
| `probes` | Optional `review_queue` and `external_spend`, described below. None are shipped for the live kernel. |
| `strict` | Defaults true. Missing limited-session usage and failed required probes hold dispatch. |

```text
python3.11 -B scripts/workstream_scheduler.py validate-run --config FILE
python3.11 -B scripts/workstream_scheduler.py run --config FILE
python3.11 -B scripts/workstream_scheduler.py status --state-dir DIR
python3.11 -B scripts/workstream_scheduler.py report --state-dir DIR
python3.11 -B scripts/workstream_scheduler.py accept-program-change --config FILE --approved-by NAME --reason TEXT
python3.11 -B scripts/workstream_scheduler.py accept-binding --config FILE --role ROLE --family FAMILY --accepted-by NAME --reason TEXT
```

Validation creates nothing. `validate-run` reports brief lint failures as validation
errors. `run` validates briefs too, but isolates lint diagnostics to each node's
preflight so independent valid nodes can complete. Structural graph failures
refuse the whole run. Returns: 0 for all nodes complete, 2 for a run-level refusal,
3 for orderly stop or a quiescent incomplete program. Probe-dependent holds can
wait for a later successful probe instead of returning immediately.

State outside the checkout:

```text
scheduler.json          atomic, fsynced snapshot after transitions
scheduler.lock          exclusive POSIX writer lock
events.jsonl           append_event(..., journal_path=Path("events.jsonl"))
escalations.jsonl      append-only escalation:true records
binding_observed.json first reported resolution for each role:family
 sessions/              session records, ledgers and attempt evidence
 integration/           requests, admissions and assembly records
```

Escalation classes are restricted to the existing registry. Budget and binding
changes use `budget_breach` and `binding_change`; other reasons have no invented
class. The scheduler does not call `swarm_events.escalate` or deliver messages.

Pins include graph, routing policy, trusted template, every brief, protocol,
profiles, charters, confinement evidence and normalized configuration. A change
requires explicit re-pinning. Re-pinning refuses changes to a running, collecting
or completed node's definition or brief, or its frozen routing binding. Resumable
sessions and sessions retaining a lease also protect their node, brief and
session pins (`node_session_active`), including removal of a blocked lease holder.
It journals
the approving name and reason. The scheduler never treats that name as an identity
attestation.

## Node states

| State | Meaning / next action |
| --- | --- |
| `pending` | Dependency/artifact barriers or dispatch holds prevent starting. |
| `running` | Session allocated and durably linked; starting, executing, or waiting to recover its lease. |
| `collecting` | Session completed; check branch cleanliness, file outputs and apply a valid verdict. Restart repeats collection. |
| `complete` | Output references retained, or integration candidate recorded. This is operational completion, not Judge approval. |
| `failed` | Attempts exhausted, envelope breach, dirty work, collection/verdict failure, safe launch failure after one retry, or a resumable attempt waiting for a probe-dependent budget hold. An orderly stop is recorded here with `interrupted`, while the session itself is `interrupted`. |
| `stalled` | Activity/checkpoint clock expired; session kills its process group and escalates. No automatic resume. |
| `blocked` | Principal unavailable, human block, lost lease, uncertain cleanup, permanent resume budget hold, or failed integration. |
| `refused` | Node preflight/materialization rejected execution; no fallback family. |

## Dispatch, holds and deadlines

After an event, `ready_nodes` supplies graph order. The scheduler stably orders
kinds as verification, integration, synthesis, workstream, then considers every
candidate. A newly started node immediately occupies capacity and scope. An uncertain
process group with a retained lease keeps those reservations even if its node is
blocked. Thus two
ready overlapping nodes cannot start together. Integration runs deterministically
without a model session.

| Hold reason | Meaning |
| --- | --- |
| `spend_ceiling` | Reported cumulative session spend or tokens reached the program limit. One program `budget_breach` escalation. Running sessions retain their own envelopes. |
| `spend_unverifiable` | A finished attempt lacks a metric required by the program envelope. Always recorded; strict mode holds and escalates. |
| `capacity` | Graph `limits.max_parallel` sessions already occupy slots. |
| `scope_conflict` | Allowed prefixes overlap a running/collecting node; hold names that node. |
| `review_backpressure` | Available artifacts awaiting their attached verification, plus the probe count, reached graph `max_awaiting_review`. Applies only to workstreams. |
| `probe_failed` | Strict mode could not obtain the required review or external-spend value. Names the probe. |
| `lease_held` | Recovery is waiting until an authoritative claim expiry. |
| `binding_drift` | Readiness barrier: an input comes from a session with a different reported binding. Names the artifact. |
| `verification_required` | Readiness barrier: an input received `disagree` or `cannot_verify`. Names the artifact. |

Totals sum each session once, including its attempts, plus the external-spend
probe. Both spend and token limits stop new dispatch at equality. Sessions enforce
their own envelopes on excess, according to their reported usage. Unknown usage
stays unknown; it is never presented as measured zero even though known figures
are summed separately.

Automatic retries and restart resumptions recheck the same budget holds before
each launch. A hold that a configured probe can clear retains the resumable
session; a permanent hold blocks it with the hold code. Probe refresh waits occur
only when the matching configured probe can clear every hold on a node and the
internal spend/token or review total alone remains below its limit.

One caller thread owns scheduler and session state. Waiter callbacks only enqueue
exit notifications. The loop blocks on `Queue.get`, bounded by the earliest
session `next_deadline`, a claim expiry under recovery, or a probe refresh while a
hold depends on a probe. There is no scheduler sleep or independent scan interval.
The session implementation itself includes an adaptive exchange scan in its
`next_deadline`; this is required for portable progress/usage ingestion.

A probe is `{argv: [...], pointer: "/json/pointer", measure: "length"|"number"}`.
It runs without a shell, outside the checkout, with bounded execution. Pointer
escapes `~0` and `~1` and array indices work. Invalid JSON, failed commands, missing
pointers and nonfinite/negative values record `probe_failed`. In non-strict mode
the last good value remains recorded and does not impose a failure hold.

The wiring lane must provide two real probes: (1) the kernel's count awaiting
review, excluding artifacts already counted by this scheduler; (2) kernel spend
not already counted in this scheduler's sessions. This avoids double counting.
No real tool or kernel probe configuration is included in these fixtures.

## Refusal and failure codes

Run-level refusals create no workspaces or processes:

| Code | Cause |
| --- | --- |
| `posix_required` | Unsupported operating system. |
| `invalid_config` | Run schema violation. |
| `invalid_repository`, `invalid_repository_path` | Wrong Git top or a repository path escapes the checkout. |
| `state_dir_inside_checkout`, `store_inside_checkout`, `worktree_parent_inside_checkout` | Runtime directory inside a registered checkout. |
| `overlapping_roots` | Runtime directories contain one another. |
| `invalid_workspace_template` | Unsafe, duplicate or namespace-escaping names. |
| `graph_invalid` | Structural/floor/routing validation failed, including a negative envelope. Original graph diagnostics are retained. |
| `integration_outputs_unsupported` | Deterministic integration declares file outputs; current store author metadata requires a session/model author. Candidate commits are supported. |
| `invalid_profile`, `charter_missing` | Supplied profile invalid or declared charter unreadable. |
| `protocol_hash_mismatch`, `confinement_evidence_missing` | Protocol manifest mismatch or missing configured evidence. |
| `input_path_outside_inputs` | A graph requests materialization outside `.swarm/inputs/`. Safe explicit destinations are still rejected by the graph's current closed schema. |
| `scheduler_held` | Another process owns the state-directory lock. |
| `program_changed` | Pins differ from the prior snapshot. |
| `completed_node_changed` | Attempt to re-pin a protected node or routing binding. |
| `node_session_active` | Attempt to change a resumable or lease-holding node's definition, brief or session pins, or remove it. |
| `binding_conflict_missing` | No observed drift exists for the requested acceptance key. |
| `git_error`, `scheduler_error` | Git, I/O or malformed-command failure without a more specific code. |

Node codes:

| Code | Cause |
| --- | --- |
| `brief_hash_mismatch` | Brief changed after pinning. |
| `brief_lint_failed` | Brief fails fixed-section lint. |
| `no_launch_profile`, `profile_backend_mismatch` | Exact role/family launch profile absent or backend disagrees. |
| `principal_unavailable` | Principal profile absent; node becomes blocked, no fallback. |
| `no_charter` | Role has no configured charter. |
| `verifier_not_independent` | Matching program/producer store filings are absent or include the verifier backend. |
| `confinement_evidence_missing` | Confined profile has no evidence configured. Session creation separately checks enforcement. |
| `external_input_missing` | Required external filing/hash/bytes absent under this program and artifact id. |
| `input_hash_mismatch` | Recorded input fails verification before workspace creation or while copying. |
| `workspace_mismatch` | Existing workspace/branch is unowned, or belongs to another branch or Git object store. |
| `dispatch_failed` | Unclassified workspace/render/launch I/O failure. |
| `uncommitted_changes` | Workspace dirty, including untracked nonignored files, or wrong branch at collection. |
| `verdict_invalid` | Malformed verdict, duplicate/missing/extra target, or wrong verified hash. |
| `collection_failed` | Unclassified output collection failure. |
| `failed`, `interrupted`, `incomplete` | Session outcome; automatic resume while attempts remain. |
| `stalled`, `blocked`, `envelope_breached`, `lease_lost` | Strict session outcome; escalation and no automatic resume. |
| `process_group_not_gone`, `process_inspection_unavailable` | A real unconfirmed group blocks launch. Inspection failure before any group exists receives one safe retry. |
| `artifact_read_timeout` | Session checkpoint rehashing exceeded its drain bound; journal the error, handle a settled attempt, or block and reserve an unsettled one. |
| `exchange_prepare_failed`, `launcher_process_group_required` | Stable launch failures from the integrated session module; one safe retry without consuming a dispatched attempt. |
| `integration_interrupted` | Partial assembly has no durable successful record; current integration API cannot resume it. |
| `tip_moved_after_collection` | Admission resolved a branch tip different from its producer's collected commit. |
| `integration_failed` | Assembly/admission exception without a more specific code, or escalation wrapper carrying exact admission failures. |

Other codes are propagated intact from the read-only modules: the complete store
set is in [artifact_store.md](artifact_store.md), integration codes in
[program_integration.md](program_integration.md), and session creation/lease/resume
codes in [workstream_session.md](workstream_session.md). These include
`confinement_required`, `envelope_unenforceable`, `exchange_dir_not_ignored`,
`lease_held`, `attempts_exhausted`, and `invalid_spec`. An invalid/moved interface,
scope violation/collision, dirty acceptance candidate, acceptance failure or merge
conflict blocks integration and records no successful candidate. No conflict is
resolved here and failed acceptance is not retried.

## Binding and restart

Sessions carry requested role, family alias, effort and backend from `node_binding`.
Tool-reported resolution remains nullable. The first reported resolution is kept
in `binding_observed.json`; a later changed resolution escalates `binding_drift`
and flags that session's artifacts. Other branches continue. `accept-binding`
journals the explicit acceptance, replaces the observed value and clears flags
only for sessions reporting that exact model and effort. Distinct conflicts are
retained per role/family in observation order; each invocation accepts the most
recent remaining value, leaving other values flagged for separate acceptance.
All affected session bindings and stored verdicts are validated before acceptance
writes. A verdict is reapplied from its stored reference only for a complete
verifier with that reference; a failed or interrupted verifier only loses its drift
flag. The workspace is never reread. Acceptance does not
retroactively claim that a particular model was independently observed.

`SIGTERM`/`SIGINT` enqueue stop. No further dispatch occurs after stop is handled;
owned sessions terminate as interrupted and release their claims when cleanup is
confirmed. Each session's poll, termination and recovery errors are journaled as
`dispatch_error` with node, session and code. Settled sessions follow normal end
handling; unsettled sessions block and escalate while retaining their lease,
capacity and scope reservation. Siblings continue. Stop attempts every owned
running session before reporting its collected errors. Failed launches and prior
blocked sessions retain their state; stop never terminates a session this scheduler
has neither started nor recovered. Only a running node with a created session is
released and reset to pending.
Restart loads running sessions, calls `recover`, then resumes within
the attempt and budget limits. An interrupted final attempt escalates once on
restart. A created session starts only after budget, capacity and scope checks;
otherwise its lease is released and its node returns to pending. All session
reservations are loaded before making that decision. Closed attempts are not journaled again, and the
event-only report ignores duplicate attempt endings. A live claim is waited on until its recorded expiry. Uncertain
process-group cleanup blocks rather than launching a duplicate. A collecting node
is collected again; repeated filing retains the same content reference (the store
may append an additional identical filing record). Interrupted sessions retain
checkpointed steps. Completed external integration records can be reused after a crash;
workspace attestations are never trusted.
Partial assembly requires an owner because the merged integration API has no
resume/active-process identity API. Synchronous admission/assembly and probes can
delay handling a stop event, session polling and lease renewal; their execution
bounds belong to those modules. Long calls can therefore lose a running session's
lease. This is an unresolved operational gap before live use; an independently
supervised asynchronous adapter needs owner review.

## Separation from the supervisor

Only the repository's object/ref/worktree metadata is shared. The scheduler writes
its own external state, its own `ws/` and `integration/` branches, isolated
worktree files, and claims under `refs/swarm/claims/<program_id>/<node_id>`.
These branches contain no `T###` task token; `parse_task_id_from_branch` recognizes
none of them. It never writes the main checkout's files, changes the base branch,
uses `.orchestrator/` or `reports/status/`, or appends to the kernel journal.
Agents commit only in their worktrees; integration creates merge commits only in
its candidate. No push occurs except explicitly configured claim transport.

One known interaction remains: `swarm.py::_step_reap` releases **all expired**
claims under the shared `refs/swarm/claims/` prefix, including these program
claims. Renewal and lost-lease handling are necessary even before wiring.

## Wiring handoff (names checked in this checkout)

All named functions below were found under the requested names. No missing
function-name handoff was found. The gate registry is the `functions` map inside
`_collect_gate_results` in `scripts/quality_gates.py`, together with `_ALL_GATE_NAMES`.

| Existing file / function | Required wiring |
| --- | --- |
| `scripts/swarm.py::_step_tick`, `cmd_tick` | Delegate dispatch when a program graph exists. Expose review depth and external spend as the two probes above. Do not run task and program dispatch concurrently for the same program. |
| `scripts/swarm.py::_step_merge` | Accept non-fast-forward candidates only with successful `program_integration.admit` evidence; consume `merge_order`. Preserve clean-base and Judge authority. |
| `scripts/swarm.py::build_parser`, `_execute_task` | Add a Claude-family executor backend. Existing `codex`/`mock` run-task execution cannot launch Principal or `opus` nodes. |
| `scripts/swarm.py::cmd_run_task`, `_render_executor_prompt`, `_lease_heartbeat` | Use the rendered brief as prompt and the session's exchange directory. Use `--repair-context` as resume channel; share an explicit lease that `_lease_heartbeat` already renews, without two owners renewing the same claim. |
| `scripts/swarm_taskfile.py::lint_task_files` | Support `checkpoint_contract` and token/spend budgets without a wall-clock tier. |
| `contracts/framework.json::complexity_tier_ceilings`; `scripts/swarm.py::_step_plan` | Retire wall-clock research tiers and the `timebox_exceeded` planning trigger for program sessions; retain operational stall/attempt protection. |
| `scripts/quality_gates.py::check_program_conformance`, `_collect_gate_results`, `_ALL_GATE_NAMES` | Read the floor from the trusted program graph and register graph/store gates. This lane imports neither this module nor `swarm.py`. |
| `scripts/swarm_events.py::ESCALATION_CLASSES`; `docs/operator_runbook.md` | Add registered classes and owner playbooks for stalled sessions, scope collisions, artifact hash mismatches and verification disagreements. Until then, records carry reasons without invented classes. |
| `contracts/framework.json` | Declare scheduler limits and one shared routing-policy source; current graph and run configuration own these limits. |
| `contracts/kernel_interface.json` | Mark the program claim namespace as implemented: actual session keys are `<program_id>/<node_id>`, rather than the reserved `<program>/T###` placeholder. |
| `contracts/schemas/swarm_run_manifest_v2.json`; `scripts/swarm.py::cmd_run_task` | Retain artifact references and session id in task run manifests, with reported resolution and usage. |
| `scripts/swarm.py::cmd_status` | Include external scheduler snapshots, holds, binding flags, escalations and candidates instead of inspecting only the main checkout. |

## Agreement and gaps with the merged lanes

- Graph `limits` owns `max_parallel`, `max_awaiting_review`, `max_attempts`; the
  run configuration owns operational clocks. Graph schema currently has no
  `max_artifact_bytes`; the scheduler forwards it if a future graph supports it,
  otherwise the session default applies. The forwarding test injects it after
  validation and is not evidence that today's graph accepts that field.
- The closed input schema has no `materialize_as`. Unsafe explicit destinations
  receive a scheduler refusal; other explicit destinations still fail graph
  validation. Generated store calls use only safe input destinations.
- `validate_graph(check_briefs=True)` mixes lint and structural diagnostics.
  Node-local lint refusal is the brief's required exception to the graph lane's
  documented whole-graph rejection rule.
- `prepare_inputs` returns id/hash/path, without the full reference or edge. The
  scheduler retains these explicitly in each session's `spec.inputs`.
- `collect_outputs` returns a list; the scheduler indexes references by artifact
  id. `put` deduplicates objects but appends filings; repeat collection is
  content-idempotent, not journal-line-idempotent.
- Session creation acquires the lease. Its store sink signature is
  `(path, artifact_id, sha256)` and exit callback is `(session_id, returncode)`.
  The scheduler follows these signatures without changing them.
- `Session.create` always appends its installed, manifest-pinned protocol. The
  configured protocol is also rendered as the requested extra block; with the
  default this repeats the same protocol. An alternate protocol does not replace
  the installed session protocol.
- The scheduler's retained-group guard now distinguishes a cleared `pgid`
  after the real session kills and waits for an invalid launcher from a real
  unconfirmed group. A historical PID alone no longer blocks its safe retry;
  legacy records lacking the field remain conservative. The invalid-launcher
  test first failed on the earlier guard, then passed after this correction.
- The hardened session module and native process-control module are integrated
  at base `59aba98`. Preparation/inspection errors, malformed launcher groups,
  last-defence terminal states, retained leases and evidence limits are exercised
  through real sessions. Failed-launch audit records in a real session are
  distinct from the scheduler's count of dispatched attempts.
- Integration has no partial-assembly resume API. A successful externally saved candidate can
  be recovered; an interrupted assembly without that record is blocked. This is
  a remaining gap against arbitrary scheduler-kill durability.
- Store authors require non-null session/role/family/backend strings; there is no
  deterministic integration-output author contract. This lane refuses integration
  file outputs instead of leaving their consumers pending silently. Candidate
  branch/commit outputs work without a session.
- Admission/assembly and probes are synchronous in this candidate. Long calls can
  delay session deadlines and renewals. An asynchronous adapter with durable
  process ownership is an owner handoff, rather than a claim of uninterrupted
  supervision during those calls.
- `lint_brief` has no repository argument and reads the installed routing alias
  vocabulary; alternate repositories must keep it aligned with their policy.
- The existing gate rule requires `python`/`python3` followed by a repository
  script, or `make`; inline `-c`, module `-m`, quoted final tokens and versioned
  interpreter names are rejected. Fixtures use `python acceptance.py`.
- The existing escalation registry has no stall/hash/scope/verification classes.
  Reasons are recorded unclassified until the wiring lane extends the runbook.

## Enforcement controls and evidence boundary

Each property below names a test in `tests/test_m10_scheduler.py`. These are
implemented controls, not live research acceptance. Process inspection and
cleanup use the integrated native module; no scheduler test invokes `ps`.

| Implemented control | Test exercising it |
| --- | --- |
| All modes complete, three-way overlap, candidate contents, unchanged main/base/status surfaces, namespaced claims, event-only report | `test_end_to_end_empirical`, `test_end_to_end_modeling`, `test_end_to_end_hybrid` |
| Exit callback wakes when session deadlines are a minute away | `test_exit_wakes_with_long_timers` |
| Lint rejection precedes workspace/claim/process; independent sibling continues | `test_brief_lint_refuses_before_workspace_or_lease` |
| Overlapping scopes serialize while disjoint work overlaps | `test_scope_overlap_serializes_while_disjoint_overlaps` |
| Program spend/token ceilings stop dispatch while siblings finish | `test_spend_ceiling_stops_dispatch`, `test_token_ceiling_stops_dispatch` |
| Missing usage holds strict dispatch | `test_spend_unverifiable_strict` |
| Corrupt stored bytes refuse a consumer | `test_hash_mismatch_refuses_consumer` |
| Absent/wrong external filing refuses | `test_external_input_missing_or_wrong_bytes` |
| Hash-derived bytes cross separate worktrees without tracked input changes | `test_across_worktrees_by_hash_and_reference` |
| Killed attempt resumes with first checkpoint step executed once | `test_killed_session_resumes_checkpoint_once` |
| Stall kills parent/child, escalates, preserves independent work | `test_stall_reaps_child_and_escalates_siblings_finish` |
| Scheduler SIGKILL recovery uses its durable checkpoint | `test_scheduler_sigkill_restart_uses_checkpoint` |
| Verification drains review backpressure | `test_review_backpressure_drains_verification` |
| Review-count/failed probe holds and refreshes; spend probe adds to totals | `test_probe_count_and_strict_failure_hold_then_refresh`, `test_external_spend_probe_contributes` |
| Disagree/abstain hold; wrong hash fails; agree releases | `test_verdict_disagree_holds_synthesis`, `test_verdict_cannot_verify`, `test_verdict_wrong_hash_invalid`, the three end-to-end tests |
| Independence reads stored authors, not graph claims | `test_independence_uses_store_author_record` |
| Principal has no fallback | `test_principal_unavailable_has_no_fallback` |
| Requested bindings, reported drift/acceptance and null unknowns | `test_binding_requested_and_reported_and_acceptance`, `test_unreported_binding_stays_null` |
| Real scope violation blocks admission; dirty acceptance blocks without retry; second phase uses candidate | `test_integration_scope_violation_blocks_candidate`, `test_acceptance_dirty_candidate_is_blocked_without_retry`, the three end-to-end tests |
| Dirty session branch fails | `test_uncommitted_changes_fails` |
| Pending change can be re-pinned; completed node cannot | `test_program_pins_pending_accept_completed_refuse` |
| Orderly stop releases leases and later resumes | `test_orderly_stop_releases_and_restart_completes` |
| Input paths cannot replace attestations; runtime stores stay outside checkout | `test_input_destinations_cannot_replace_attestations`, `test_state_store_worktrees_outside_checkout` |
| Scope predicates agree; created branches evade task parsing | `test_scope_predicates_agree_and_branch_namespace` |
| Real preparation/inspection failures get one safe retry without a dispatched attempt; malformed launcher children are killed | `test_launch_session_errors_retry_once_without_attempt`, `test_launch_inspection_error_retries_once_without_attempt`, `test_real_launcher_without_process_group_retries_once` |
| Real unconfirmed group/lease retains capacity and scope without retry; real last-defence outcomes retain stricter states | `test_uncertain_process_group_never_retries`, `test_hardened_terminal_states_do_not_resume` |
| Default evidence bound omitted; forwarded graph bound enforced by a real agent/session | `test_artifact_limit_passes_to_session_spec` (graph extension injected after validation) |
| Workspace integration attestations cannot certify a candidate; durable external integration records are reused | `test_integration_recovery_rejects_workspace_attestation`, `test_integration_durable_external_record_reused` |
| Concurrency/share and pending nodes derived from events alone | `test_report_metrics_from_events_only` |
| Poll/cleanup errors preserve sibling attempts, reservations and escalation; stop attempts all sessions; recovery errors identify the session | `test_run_cleanup_error_keeps_reservation_and_sibling_attempt`, `test_run_poll_artifact_timeout_preserves_sibling_attempt`, `test_stop_attempts_all_sessions_after_cleanup_error`, `test_recover_error_is_journaled_with_session` |
| Retry and restart obey spend ceilings and strict missing usage | `test_resume_obeys_program_spend_ceiling`, `test_resume_obeys_strict_missing_usage_hold`, `test_restart_under_reached_ceiling_resumes_nothing` |
| Integration binds collected commits and full branch refs; collection waits for lease release; accepted verdict uses stored bytes | `test_integration_rejects_tip_moved_after_collection`, `test_integration_same_named_tag_cannot_shadow_branch`, `test_collect_waits_for_released_session_lease`, `test_accept_verifier_binding_uses_stored_verdict` |
| Serial stop/restart stays serial in reporting; duplicate endings ignored | `test_serial_stop_restart_report_does_not_duplicate_attempt`, `test_report_ignores_already_closed_attempt` |
| Resumable pins and blocked lease holders cannot be redefined or removed | `test_repin_refuses_resumable_brief_and_profile_change`, `test_repin_refuses_removal_of_blocked_lease_holder` |
| Binding acceptance releases only the exact reported resolution | `test_accept_binding_clears_only_accepted_resolution` |
| Internal spend at ceiling cannot enter an unproductive probe wait | `test_session_spend_alone_does_not_wait_for_probe` |
| Failed/interrupted verifiers without verdicts can accept binding; invalid stored verdicts leave acceptance files untouched | `test_accept_failed_verifier_binding_without_verdict`, `test_accept_interrupted_verifier_binding_without_verdict`, `test_accept_verifier_binding_validates_before_writing` |
| Exhausted orderly interruptions escalate once on restart | `test_final_attempt_interruption_escalates_on_restart` |
| Stop preserves failed launches and unowned blocked sessions across restart | `test_failed_launch_survives_stop_and_restart`, `test_stop_does_not_terminate_prior_blocked_session` |
| Created-session recovery respects budgets, capacity and scope | `test_created_session_after_sigkill_obeys_reached_ceiling`, `test_created_session_recovery_obeys_capacity`, `test_created_session_recovery_obeys_scope` |

| Recorded only | Interpretation |
| --- | --- |
| Requested family and tool-reported resolved model/effort | Nothing independently verifies which model ran. |
| Reported tokens and spend | Arithmetic/limits use reports; truthful provider accounting is external. |
| Confinement evidence, checkpoint summaries, approving/accepting names | Provenance declarations, not independent identity or scientific proof. |

| Deferred | Due point |
| --- | --- |
| Probes against the live kernel; one-task-per-node launch through `run-task` | Wiring lane. |
| Move a failing workstream to a stronger family | Wiring lane with the routing contract and binding amendment. |
| Labels on filed artifacts | Fabrication-firewall gate wiring. |
| Agent-owned sub-lane scheduling | Not planned here: agent runtime owns it, under the parent session envelope. |
| Partial integration restart, deterministic integration file authors, and asynchronous admission/assembly/probe supervision | Interface follow-up before claiming arbitrary-kill durability for assembly/output-producing integration. |
| Unattended confinement and live acceptance | Deployment/live proving run under owner authority. |

## Lane verification record

Reproduction commands (set `PYTHONDONTWRITEBYTECODE=1` to keep bytecode out of the
checkout):

```text
make gate
python3.11 -m unittest discover -s tests -p "test_m10_scheduler.py"
python3.11 -m unittest discover -s tests
```

The six required rejecting controls are lint, overlapping scopes, spend,
hash mismatch, kill/resume and stall; the exact test for each appears above.
Every fixture agent has a 90-second hard alarm. Ordinary attempt and progress
clocks are 60 seconds, claim TTL is 60 seconds, fixture gate waits have a
45-second deadline, and test condition waits have a 35-second deadline. Only the
stall control deliberately uses shorter progress clocks. Cleanup terminates
in-process sessions, waits for CLI processes, then signals and checks every
recorded agent/child PID through native inspection.

### Completion changes

- `test_end_to_end_empirical`, `test_end_to_end_modeling`,
  `test_end_to_end_hybrid`: alpha, beta and theta wait at a gate until all three
  start stamps are observed by deadline. No end stamp may precede release. Both
  the event report and the independent start/end intervals must prove concurrency
  of at least three; parallel share must remain positive.
- `test_scope_overlap_serializes_while_disjoint_overlaps`: a gate holds alpha
  and beta until both start, while gamma must remain unstarted. After release,
  shared-scope beta/gamma intervals are disjoint and alpha/beta overlap.
- `test_spend_ceiling_stops_dispatch`, `test_token_ceiling_stops_dispatch`:
  separate gates start alpha and theta together, release alpha to establish the
  ceiling, prove theta still runs while beta is held, then let theta finish.
- `test_review_backpressure_drains_verification`: hold the real verifier at a
  gate, observe beta's review hold and absence, then release verification and
  check beta starts after its end stamp. No concurrency/ordering test uses a
  fixed pause, including the fixture's former default pause.
- `test_launch_session_errors_retry_once_without_attempt`: real start and resume
  preparation wrap an injected filesystem write failure as
  `exchange_prepare_failed`; each gets exactly two preparation calls, no new
  session attempt, no new dispatched attempt, one escalation and a released lease.
- `test_launch_inspection_error_retries_once_without_attempt` (added): inject a
  native inspection denial, check the real Session's stable code, exactly one
  retry, no attempt/process and lease release.
- `test_real_launcher_without_process_group_retries_once` (added): a malformed
  launcher starts real children in the supervisor group. The real session kills
  each, raises `launcher_process_group_required`, and the scheduler retries once,
  counts no dispatched attempt and releases the claim. Session audit attempts
  remain recorded.
- `test_uncertain_process_group_never_retries`: a real failed settlement with
  a still-live local group keeps its real claim. Real release/resume refuse
  `process_group_not_gone`; dispatch retains capacity and overlapping scope even
  when the node is blocked. Ordinary failed outcomes with held claims cannot
  resume automatically. Group cleanup and lease release are then confirmed.
- `test_hardened_terminal_states_do_not_resume`: stop real gated processes and
  inject an unexpected checkpoint-reader exception into last-defence settlement.
  `stalled`, `blocked`, `envelope_breached`, `lease_lost` survive with the input
  error recorded; the scheduler maps each correctly and never resumes it.
- `test_artifact_limit_passes_to_session_spec`: real default-bound session
  completes; a forwarded one-byte limit rejects the real agent's evidence,
  leaves its obligation unmet, fails after one attempt and files no output.

No stand-in session object remains. Boundary fault injections remain for a
filesystem write failure, native inspection denial, unexpected reader exception
and an alternate launch error while a real group survives. These faults cannot
be forced safely/portably from normal successful agents. The alternate error is
intentionally injected because real resume checks the surviving group first and
naturally raises `process_group_not_gone`, not a launcher error. The artifact-limit
test retains only an in-memory graph extension because the read-only graph schema
has no `max_artifact_bytes` field; this does not prove that validated graph files
can configure the limit today.

### Prior completion evidence (before review round 1)

The prior completion candidate passed twenty consecutive runs: **42 tests per
run, 840 test executions, no skips**. Both concurrency assertions passed for all
sixty fixture-program executions. Each report's largest concurrency was three.
The first three consecutive counts were **42/42, 42/42, 42/42**.

| Run | Passed / total | Wall seconds | Empirical parallel share | Modeling parallel share | Hybrid parallel share |
| --- | --- | --- | --- | --- | --- |
| 1 | 42 / 42 | 156.169 | 0.359578 | 0.346442 | 0.384250 |
| 2 | 42 / 42 | 160.220 | 0.354023 | 0.353748 | 0.397183 |
| 3 | 42 / 42 | 158.534 | 0.366197 | 0.381958 | 0.363852 |
| 4 | 42 / 42 | 146.144 | 0.370376 | 0.394652 | 0.368382 |
| 5 | 42 / 42 | 144.493 | 0.364949 | 0.369733 | 0.343638 |
| 6 | 42 / 42 | 135.242 | 0.361612 | 0.366190 | 0.374518 |
| 7 | 42 / 42 | 135.822 | 0.374350 | 0.358766 | 0.342415 |
| 8 | 42 / 42 | 132.250 | 0.376296 | 0.335610 | 0.351895 |
| 9 | 42 / 42 | 118.395 | 0.360410 | 0.361239 | 0.356157 |
| 10 | 42 / 42 | 121.858 | 0.391412 | 0.359489 | 0.373155 |
| 11 | 42 / 42 | 118.599 | 0.361520 | 0.363955 | 0.360339 |
| 12 | 42 / 42 | 119.258 | 0.356486 | 0.373138 | 0.369047 |
| 13 | 42 / 42 | 123.281 | 0.376151 | 0.356258 | 0.368786 |
| 14 | 42 / 42 | 134.695 | 0.355022 | 0.386280 | 0.373941 |
| 15 | 42 / 42 | 124.885 | 0.359602 | 0.355231 | 0.360080 |
| 16 | 42 / 42 | 121.780 | 0.354619 | 0.389224 | 0.358439 |
| 17 | 42 / 42 | 122.689 | 0.361799 | 0.362622 | 0.373085 |
| 18 | 42 / 42 | 126.249 | 0.371915 | 0.378081 | 0.367497 |
| 19 | 42 / 42 | 130.330 | 0.355567 | 0.380730 | 0.402627 |
| 20 | 42 / 42 | 137.393 | 0.495103 | 0.334147 | 0.343710 |

One run averaged 133.414 seconds; the range was 118.395–160.220 seconds. Total repeat wall time was 2668.286 seconds.

Full discovery on the corrected candidate passed: **1,736 tests in 1,084.614
seconds; 1,732 passed and four skipped**, with no failures/errors. The skips were:

- `test_round1_real_setuid_top_group`: sandbox denied `/usr/bin/top`.
- `test_round1_real_setuid_member_poll_terminate_poll`: the same setuid denial
  inside the agent group.
- `LiveComparatorTests` setup: PATH `lake` was not a directly named installed
  toolchain; the live comparator was skipped.
- `test_pending_paper_preview_still_skips_referee_release_gate`: canonical paper
  is materialized, so this conditional pending-paper case does not apply.

No lane test failed or skipped because of process inspection. All runs passed
cleanup assertions for every recorded stub/child PID; no owned fixture stub
survived cleanup. The integrated session and process-control modules were not
edited. The gate run reported 57 gates, all `ok=True`; no package-manifest
regeneration was required. AST parsing passed for the three changed Python files.

The initial new malformed-launcher regression failed on the previous scheduler
(only one child launched instead of the required safe retry). The cleared-`pgid`
guard correction made that regression pass; all broad results above are from the
corrected, frozen source. The earlier pre-fix full discovery's only failure was
that same regression. An isolated real-live-group regression also passed after
the guard fix, proving that the safe retry did not weaken retained exclusion.

Raw per-run logs and metrics are in
`/private/tmp/m10-scheduler-final-run-01.log` through `-20.log`,
`/private/tmp/m10-scheduler-final-repeats.json`, and
`/private/tmp/m10-scheduler-final-discovery.log`. Source hashes for the scheduler,
three schemas, test file and all fixtures are recorded in
`/private/tmp/m10-scheduler-final-candidate.json` and remained unchanged throughout
all twenty runs and final full discovery. The durable summary is this document;
the temporary logs are local supporting evidence, not published artifacts.

Continuation edits were limited to `scripts/workstream_scheduler.py`,
`tests/test_m10_scheduler.py`, `tests/fixtures/m10_scheduler/agent.py`, and this
document. No new source file was created during continuation. The 35-file inventory
below belongs to the preserved original candidate. No commit, push, live model,
network service or Docker execution was performed by the lane fixtures. No
`xv plan` or `xv review` was run in this Companion thread; the Claude owner reviews
this candidate.

Atomic rename, fsync and POSIX locking are local-filesystem requirements. Tool
model identity and usage remain reports rather than independent attestations.
No live model, network service or Docker is involved. All changes are uncommitted.

## Created file inventory

```text
scripts/workstream_scheduler.py
contracts/schemas/scheduler_run_v1.json
contracts/schemas/scheduler_state_v1.json
contracts/schemas/verification_verdict_v1.json
docs/execution_layer.md
tests/test_m10_scheduler.py
tests/fixtures/m10_scheduler/acceptance.py
tests/fixtures/m10_scheduler/agent.py
tests/fixtures/m10_scheduler/empirical/briefs/alpha.md
tests/fixtures/m10_scheduler/empirical/briefs/beta.md
tests/fixtures/m10_scheduler/empirical/briefs/gamma.md
tests/fixtures/m10_scheduler/empirical/briefs/omega.md
tests/fixtures/m10_scheduler/empirical/briefs/synthesis.md
tests/fixtures/m10_scheduler/empirical/briefs/theta.md
tests/fixtures/m10_scheduler/empirical/briefs/verify.md
tests/fixtures/m10_scheduler/empirical/program.json
tests/fixtures/m10_scheduler/empirical/template.yaml
tests/fixtures/m10_scheduler/hybrid/briefs/alpha.md
tests/fixtures/m10_scheduler/hybrid/briefs/beta.md
tests/fixtures/m10_scheduler/hybrid/briefs/gamma.md
tests/fixtures/m10_scheduler/hybrid/briefs/omega.md
tests/fixtures/m10_scheduler/hybrid/briefs/synthesis.md
tests/fixtures/m10_scheduler/hybrid/briefs/theta.md
tests/fixtures/m10_scheduler/hybrid/briefs/verify.md
tests/fixtures/m10_scheduler/hybrid/program.json
tests/fixtures/m10_scheduler/hybrid/template.yaml
tests/fixtures/m10_scheduler/modeling/briefs/alpha.md
tests/fixtures/m10_scheduler/modeling/briefs/beta.md
tests/fixtures/m10_scheduler/modeling/briefs/gamma.md
tests/fixtures/m10_scheduler/modeling/briefs/omega.md
tests/fixtures/m10_scheduler/modeling/briefs/synthesis.md
tests/fixtures/m10_scheduler/modeling/briefs/theta.md
tests/fixtures/m10_scheduler/modeling/briefs/verify.md
tests/fixtures/m10_scheduler/modeling/program.json
tests/fixtures/m10_scheduler/modeling/template.yaml
```

## Review round 1

This continuation modifies only `scripts/workstream_scheduler.py`,
`tests/test_m10_scheduler.py` and this document. It creates no additional lane
files, changes no schema or fixture, and leaves the inherited candidate uncommitted.
The two read-only session/process-control modules remain unchanged.

| Item | Change | Regression tests |
| --- | --- | --- |
| 1 (P1) | Isolate session errors, journal node/session/code, preserve unsettled reservations and escalations, and attempt every owned session on stop. | `test_run_cleanup_error_keeps_reservation_and_sibling_attempt`, `test_run_poll_artifact_timeout_preserves_sibling_attempt`, `test_stop_attempts_all_sessions_after_cleanup_error`, `test_recover_error_is_journaled_with_session` |
| 2 (P1) | Recheck program budgets before every automatic resume, including restart; retain probe-clearable holds and block permanent ones. | `test_resume_obeys_program_spend_ceiling`, `test_resume_obeys_strict_missing_usage_hold`, `test_restart_under_reached_ceiling_resumes_nothing` |
| 3 (P2) | Admit full branch refs only at the collected commit, wait for lease release before collection, and reapply accepted verification from stored bytes. | `test_integration_rejects_tip_moved_after_collection`, `test_integration_same_named_tag_cannot_shadow_branch`, `test_collect_waits_for_released_session_lease`, `test_accept_verifier_binding_uses_stored_verdict` |
| 4 (P2) | Do not re-emit a closed attempt during recovery; ignore duplicate endings when reporting. | `test_serial_stop_restart_report_does_not_duplicate_attempt`, `test_report_ignores_already_closed_attempt` |
| 5 (P2) | Protect resumable session definitions, briefs and pins, using their frozen attempt limit; protect blocked lease holders against removal. | `test_repin_refuses_resumable_brief_and_profile_change`, `test_repin_refuses_removal_of_blocked_lease_holder` |
| 6 (P3) | Clear drift flags only for the exact accepted reported model and effort. | `test_accept_binding_clears_only_accepted_resolution` |
| 7 (P3) | Wait only for configured probes that can clear the holds; internal totals at their limit return 3. | `test_session_spend_alone_does_not_wait_for_probe` |

All 17 added regression cases reject the saved original scheduler implementation.
The two item-1 `run()` cases use real short-lived agent processes and the real
session module. Only the native termination boundary or checkpoint-rehash boundary
is fault-injected. These errors cannot be produced safely and portably by a normal
successful agent. The termination failure retains a real claim and blocks a third
node's overlapping scope while its sibling completes on its original attempt.
The timeout case exercises the real session's last-defence settlement and proves
that its sibling completes without losing an attempt. No ordering or concurrency
test adds a fixed sleep. The full lane grows from 42 to 59 tests.

Full discovery on the frozen round-1 source reported **1,753 tests in 1,225.625
seconds, OK (skipped=4)**, with no failures or errors. The four skips were the
two real setuid `/usr/bin/top` controls (`test_round1_real_setuid_top_group` and
`test_round1_real_setuid_member_poll_terminate_poll`, sandbox execution denied),
the live comparator class (`lake` on PATH was not a directly named installed
toolchain), and `test_pending_paper_preview_still_skips_referee_release_gate`
(canonical paper already materialized). No scheduler lane case was skipped.

### Round-1 repeat evidence

The final frozen scheduler and lane tests passed **twenty consecutive runs,
59 tests per run, 1,180 test executions, no failures, errors or skips**. The first
three consecutive counts were **59/59, 59/59, 59/59**. Both Python source hashes
were checked after every run and remained unchanged. Every one of the sixty
fixture-mode runs reported largest concurrency three and positive parallel share;
both the scheduler report and the agents' own stamps passed their overlap checks.

| Run | Passed / total | Wall seconds | Empirical parallel share | Modeling parallel share | Hybrid parallel share |
| --- | --- | --- | --- | --- | --- |
| 1 | 59 / 59 | 269.891 | 0.356888 | 0.360294 | 0.426943 |
| 2 | 59 / 59 | 213.465 | 0.345911 | 0.366794 | 0.341983 |
| 3 | 59 / 59 | 228.361 | 0.674095 | 0.347019 | 0.320172 |
| 4 | 59 / 59 | 195.923 | 0.349860 | 0.370301 | 0.350126 |
| 5 | 59 / 59 | 176.376 | 0.394116 | 0.407706 | 0.329704 |
| 6 | 59 / 59 | 209.947 | 0.365220 | 0.364766 | 0.357370 |
| 7 | 59 / 59 | 174.380 | 0.420298 | 0.371099 | 0.360578 |
| 8 | 59 / 59 | 193.059 | 0.366643 | 0.372160 | 0.343524 |
| 9 | 59 / 59 | 169.243 | 0.380309 | 0.337999 | 0.354472 |
| 10 | 59 / 59 | 202.247 | 0.370300 | 0.359689 | 0.371129 |
| 11 | 59 / 59 | 172.524 | 0.354274 | 0.356575 | 0.355592 |
| 12 | 59 / 59 | 145.612 | 0.369278 | 0.369117 | 0.366795 |
| 13 | 59 / 59 | 152.250 | 0.364160 | 0.361901 | 0.355194 |
| 14 | 59 / 59 | 163.174 | 0.360272 | 0.386371 | 0.358360 |
| 15 | 59 / 59 | 171.846 | 0.364465 | 0.389734 | 0.300476 |
| 16 | 59 / 59 | 147.482 | 0.355826 | 0.403566 | 0.376020 |
| 17 | 59 / 59 | 149.060 | 0.361825 | 0.364759 | 0.354291 |
| 18 | 59 / 59 | 139.480 | 0.349446 | 0.358973 | 0.364381 |
| 19 | 59 / 59 | 141.289 | 0.358379 | 0.363776 | 0.365065 |
| 20 | 59 / 59 | 143.306 | 0.362152 | 0.369658 | 0.347590 |

One run averaged 177.946 seconds; the range was
139.480–269.891 seconds. Total repeat wall time was
3558.915 seconds. Wall times include the test interpreter's startup and
shutdown. Each run used `PYTHONDONTWRITEBYTECODE=1 python3.11 -m unittest discover
-s tests -p "test_m10_scheduler.py"`.

Every completed run passed its cleanup checks for all recorded fixture-agent,
launcher and child PIDs. No owned fixture stub survived cleanup. The session and
process-control files retain their original SHA256 hashes; their implementation
was not edited. The two changed Python files parse successfully, and the final
source pins are:

- `scripts/workstream_scheduler.py`: `95ac6778af93e8376f452722bf33d8509d2647fa510df64138fc1621ea755f50`
- `tests/test_m10_scheduler.py`: `551c0bc0512ea9d197e4f8b5983cde388bbec17a81ea70a77178c439e4b719da`

The round adds no new live-acceptance claim. Native termination and artifact-read
faults are injected at the boundaries described above; the existing in-memory
artifact-limit extension remains as previously accepted. The existing synchronous
integration/probe and partial-assembly recovery limitations remain documented in
Agreement and gaps. No new blocker or open owner question was found. The lane's
source changes remain uncommitted. No push, live model tool call, live-kernel probe
or Docker execution was performed by this lane.

## Review round 2

This continuation changes only `scripts/workstream_scheduler.py`,
`tests/test_m10_scheduler.py` and this document. No file, dependency, schema,
fixture or configuration surface is added. The session and process-control
modules remain unchanged, and all lane work remains uncommitted.

| Item | Change | Regression tests |
| --- | --- | --- |
| 1 (P2) | Validate affected bindings and stored verdicts before acceptance writes. Reapply a verdict only for a complete verifier with its stored reference; failed/interrupted verifiers only clear drift flags. | `test_accept_failed_verifier_binding_without_verdict`, `test_accept_interrupted_verifier_binding_without_verdict`, `test_accept_verifier_binding_validates_before_writing` |
| 2 (P2) | Recover exhausted interrupted nodes through normal end handling, producing one durable escalation without another attempt. | `test_final_attempt_interruption_escalates_on_restart` |
| 3 (P3) | Reset created sessions only for running nodes. Track sessions started/recovered by this scheduler; stop leaves failed launches and prior blocked sessions alone. | `test_failed_launch_survives_stop_and_restart`, `test_stop_does_not_terminate_prior_blocked_session` |
| 4 (P3) | Retain distinct binding conflicts in observation order across CLI invocations; acceptance releases one exact value and preserves the others. Older single-value snapshots remain readable. | `test_accept_binding_clears_only_accepted_resolution` (accept C, then B, across separate CLI processes; effort ordering differs from observation ordering) |
| 5 (P3) | Load all reservations before recovery. Check budget, capacity and scope before starting created sessions; release held sessions and return their nodes to pending. | `test_created_session_after_sigkill_obeys_reached_ceiling`, `test_created_session_recovery_obeys_capacity`, `test_created_session_recovery_obeys_scope` |
| 6 (P3) | Replace the journal-only recovery assertion with two real sessions after scheduler SIGKILL: a recovery error blocks/escalates and retains exclusion, a sibling completes, and later stop preserves the unowned reservation. | `test_recover_error_is_journaled_with_session` |

The lane now has 68 tests: nine added and two strengthened in this round.
All session-involving regressions use real sessions and short-lived processes;
launch-preparation and recovery failures are injected at their specific session
boundaries. The recovery test leaves the real orphan and its claim in place.
The created-session crash test pauses immediately after real `Session.create`,
before its scheduler link is saved, records the real sibling's reported spend,
then kills the scheduler. Restart discovers the orphan allocation and launches
no new agent at the reached internal ceiling. Capacity/scope tests retain a real
sibling session under a live supervisor. No ordering or concurrency assertion
uses a fixed sleep.

### Round-2 verification

All eleven final new/strengthened regressions reject the saved inherited scheduler
(eleven assertion failures, no test errors; 39.856 seconds). The same eleven pass
against the fixed scheduler (36.367 seconds). The first full lane run passes
68 tests in 243.937 seconds, with largest concurrency three in every fixture mode
and reported parallel shares empirical 0.383771, modeling 0.379587 and hybrid
0.331665.

`PYTHONDONTWRITEBYTECODE=1 python3.11 -m unittest discover -s tests` passes
**1,762 tests in 1,231.716 seconds, OK (skipped=4)**. No scheduler test is skipped.
The skips are the two real setuid `/usr/bin/top` controls (sandbox execution
denied), the live comparator (`lake` is not a directly named installed toolchain),
and `test_pending_paper_preview_still_skips_referee_release_gate` (canonical paper
already materialized). Full-suite evidence remains bound to the unchanged source
hashes reported with the repeat evidence below.


### Round-2 repeat evidence

The frozen scheduler and lane tests pass **twenty consecutive runs, 68 tests per
run, 1,360 test executions, no failures, errors or skips**. The first three
consecutive counts are **68/68, 68/68, 68/68**. Each run uses
`PYTHONDONTWRITEBYTECODE=1 python3.11 -m unittest discover -s tests -p "test_m10_scheduler.py"`.
Source hashes for the scheduler, tests, session and process-control modules are
checked before and after every run and remain unchanged.

| Run | Passed / total | Wall seconds | Empirical parallel share | Modeling parallel share | Hybrid parallel share |
| --- | --- | --- | --- | --- | --- |
| 1 | 68 / 68 | 249.481 | 0.359992 | 0.355802 | 0.344986 |
| 2 | 68 / 68 | 206.242 | 0.385479 | 0.357535 | 0.279041 |
| 3 | 68 / 68 | 193.876 | 0.331087 | 0.361004 | 0.362681 |
| 4 | 68 / 68 | 183.208 | 0.341460 | 0.355785 | 0.354008 |
| 5 | 68 / 68 | 191.820 | 0.328353 | 0.364787 | 0.331778 |
| 6 | 68 / 68 | 176.095 | 0.356846 | 0.332095 | 0.379474 |
| 7 | 68 / 68 | 172.148 | 0.357140 | 0.357082 | 0.359239 |
| 8 | 68 / 68 | 174.083 | 0.342601 | 0.359577 | 0.360179 |
| 9 | 68 / 68 | 178.847 | 0.371580 | 0.350432 | 0.398301 |
| 10 | 68 / 68 | 173.762 | 0.369487 | 0.359618 | 0.352705 |
| 11 | 68 / 68 | 193.411 | 0.342586 | 0.381554 | 0.410075 |
| 12 | 68 / 68 | 172.634 | 0.345894 | 0.356081 | 0.335010 |
| 13 | 68 / 68 | 177.267 | 0.370497 | 0.365485 | 0.354967 |
| 14 | 68 / 68 | 175.511 | 0.365277 | 0.354370 | 0.376301 |
| 15 | 68 / 68 | 175.211 | 0.366093 | 0.355875 | 0.361872 |
| 16 | 68 / 68 | 173.566 | 0.371532 | 0.355900 | 0.362748 |
| 17 | 68 / 68 | 181.121 | 0.349742 | 0.355157 | 0.363025 |
| 18 | 68 / 68 | 197.761 | 0.365096 | 0.342307 | 0.373008 |
| 19 | 68 / 68 | 236.608 | 0.347888 | 0.416285 | 0.338732 |
| 20 | 68 / 68 | 191.998 | 0.350915 | 0.360675 | 0.337410 |

One run averages 188.732 seconds; the range is
172.148-249.481 seconds. Total repeat wall time is
3774.650 seconds. Every fixture-mode run reaches largest concurrency
three, with positive parallel share; both the event report and the agents' own
stamps pass their overlap assertions.

`PYTHONDONTWRITEBYTECODE=1 make gate` passes all **57 printed gates with
`ok=True`**. No package-manifest regeneration is needed. Both changed Python
files parse successfully. Every completed test passes cleanup checks for its
recorded fixture-agent, launcher and child PIDs; no test-owned stub survives.
The sandbox refuses a separate `ps` listing; each test checks recorded PIDs
through the native process-control module.

The source pins are:

- `scripts/workstream_scheduler.py`: `52a23402bd501d8a038f8373801af68e4d9e5fb8f5ced6d3f848c73db224b653`
- `tests/test_m10_scheduler.py`: `c25b59d3d02bc2700467bb0dcc84d8370ed4ec0b0b9d66ef72337076997c1710`
- `scripts/workstream_session.py`: `0dc0ae7ab5b7573541df51478befef0bee948780b63340e3142e83ecf57c81d1`
- `scripts/process_control.py`: `8be653e913659f954e16cac79f5f59fa4306929360131e15f9ce02fd97cb2472`

Evidence: the local `unittest` logs, `gate.log`, `reject-baseline.log` and
`repeat.json` are under `/private/tmp/m10-round2.WZXSA8/`; reproduction
commands and the measured summaries are recorded here.

This round adds no files and modifies only the scheduler, its lane tests and this
document. Schemas, fixtures, dependencies, the session module, process-control
module and package manifest remain unchanged. No required offline command is
omitted; the four full-suite skips are listed above. Existing integration/probe
and live-acceptance limitations in Agreement and gaps remain. There is no new
blocker or open owner question. The lane remains uncommitted for the Claude
owner's review; no xv plan or review, push, live model call, live-kernel probe or
Docker execution is performed by this lane.
