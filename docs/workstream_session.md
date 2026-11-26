# Workstream sessions

`scripts/workstream_session.py` supervises one workstream in a supplied workspace.
It uses Python 3.11 and POSIX process groups, git claim refs, and an injectable
launcher. It does not select workstreams, run acceptance gates, commit, or verify
which model actually ran. The caller owns all state changes; a waiter thread only
waits for process exit and notifies the caller. The scheduler can call `start`,
`poll`, `next_deadline` and `handle_exit`, or use `run_to_completion`.

## Decision record

- **No loop's length is set by the agent.** Every read of an agent-writable file
  is bounded per call by bytes and by time, and every loop over such reads has a
  budget that the supervisor sets. A file's size as reported by the file system
  is never a loop bound.
- **A failing supervisor step kills first.** While an attempt is open, any
  exception raised anywhere inside `poll`, `terminate`, the exit handler,
  `resume` or `recover` leads first to the bounded kill-and-wait of the agent's
  process group, then to journaling, and only then is the original exception
  re-raised to the caller. No write to the state directory stands between an
  exception and the kill. Recovery retains its identity/host signal restriction;
  an unconfirmed group is inspected without signalling it. A refused takeover
  never journals over or settles the other holder's open attempt.

The owner's process-control review decisions are part of this contract:

| Item | Decision and regression |
|---|---|
| 1 | Permission is never absence. Group listing, unreadable live markers and owned-group signalling follow [process control](process_control.md#decision-record). `test_round1_permission_member_poll_terminate_poll_releases` exercises poll/terminate/poll and lease release; `test_round1_recover_unreadable_recycled_pid_checks_expiry` exercises the expiry check. |
| 2 | `_owns_attempt`, set at launch and after successful recovery acquisition, gates error settlement even before the PID save. Loaded observers never acquire authority from a saved held bit. `test_round1_refused_takeover_before_pid_save_preserves_holder` verifies unchanged bytes, unchanged claim and successful holder renewal. |
| 3 | Pending stops retain their escalation payload through failed kills. Write the escalation and event after cleanup and before finishing, including retry and exit/error paths. `test_round1_pending_stop_retries_escalation_before_finish` checks both journals and ordering. |
| 4 | Only progress, usage and snapshot reader failures retain deduplication keys (two polled paths plus five snapshot names). Other failures increment the rejection count without retaining agent-chosen paths. `test_round1_artifact_failure_keys_are_constant` rejects 100 distinct paths with zero stored keys. |
| 5 | The waiter uses non-reaping `waitid`; reap only after group cleanup. An already reaped leader gives no authority over unrecognised members. `test_round1_leader_stays_waitable_until_descendant_killed` and `test_round1_reaped_leader_never_adopts_unrecognised_members` verify both sides. |
| 6 | Linux state Z with more than one thread is live; `test_round1_zombie_leader_with_live_threads_is_live` covers it in a fixture. |
| 7 | Resume requires every previous local group to be confirmed gone, and refuses unknown foreign groups. Recovery recognises any recorded member, including a descendant after leader exit. `test_round1_resume_refuses_live_legacy_group` and `test_round1_recover_recognises_recorded_descendant` exercise these rules. |
| 8 | Supervisor death compares platform, PID and start stamp only. A group change proves no death. `test_round1_supervisor_group_change_is_not_death` keeps the claim held. |
| 9 | Remaining inspection permission errors become `process_inspection_unavailable`; denied signalling with live members becomes `process_group_not_gone`. The CLI prints the stable code as JSON and exits nonzero. `test_round1_cli_permission_error_is_stable_json` and the native signal-failure test cover this. |

`start`, `poll`, `handle_exit`, `terminate`, `resume` and `recover` share the outer
exception guard. Resume input-preparation failures raise the stable
`supervisor_input_error` code (preserving existing `SessionError` codes), without
consuming an attempt. `create` has no agent yet; `load`, `ledger`, `next_deadline`,
profile validation and redaction are observers. `release` refuses a live or
uninspectable group; for ended local attempts it rechecks missing `group_gone`
flags. The blocking runner has the same guard around its deadline/wait loop;
the CLI delegates supervision to these guarded calls.

## State transitions

| From | Trigger | To |
|---|---|---|
| absent | Valid specification; lease acquired when requested | `created` |
| absent | Creation validation fails | Refusal; no launch |
| absent | Confinement validation, process inspection or lease acquisition fails after state allocation | `refused`; no launch |
| `created` | `start()` | `running`, attempt 1 |
| `running` | Launch fails | `failed` |
| `running` | Exit 0, accepted `done`, all obligation checkpoints still match | `complete` |
| `running` | Exit 0 without `done` or with missing/changed obligation evidence | `incomplete` |
| `running` | Nonzero nonsignal exit | `failed` |
| `running` | Signal death not requested by the supervisor | `interrupted` |
| `running` | Owner `terminate(reason)` | `interrupted`, reason recorded |
| `running` | Profile's optional attempt limit | `interrupted`, `max_attempt_seconds` |
| `running` | Accepted `blocked` with a question | `blocked`; `blocked_with_human` escalation |
| `running` | Reported tokens or spend exceed an envelope limit | `envelope_breached`; `budget_breach` escalation |
| `running` | Activity or checkpoint clock expires | `stalled`; escalation names the clock |
| `running` | Lease renewal fails or claim disappears/is superseded | `lease_lost` |
| `created` or resumable | Prelaunch claim compare-and-swap fails | `lease_lost`; workspace untouched, no launch |
| Running input handling | Unexpected exchange-input exception | `failed`, reason `supervisor_input_error`; owned/confirmed process group terminated first |
| Settlement as `stalled`, `blocked`, `envelope_breached` or `lease_lost` | Unexpected input error | Retain intended state and resume gates; record input error beside it |
| `created` or resumable | Exchange preparation fails | Raise `exchange_prepare_failed`; no attempt consumed or prior exit rewritten |
| `running` with lost supervisor | Successful `recover()` and conditional orphan termination | `interrupted` |
| `failed`, `interrupted`, `incomplete` | `resume()`, attempts remain | `running`, next attempt |
| `stalled`, `blocked` | `resume(operator_note=...)`, attempts remain | `running`, next attempt; note recorded |
| `envelope_breached` | `resume(envelope=...)` exceeds usage already recorded, attempts remain | `running`, next attempt |
| Any state | Invalid operation or failed precondition | Refusal; no launch |

A settled attempt releases its lease only after its process group is confirmed gone.
Inspection or cleanup failure raises its stable code and retains the lease.
`release()` is idempotent. Ended local groups without `group_gone` are inspected
again; absent groups get the flag, and a live group raises `process_group_not_gone`.
`stalled` never resumes automatically. `complete`, `lease_lost`, and `refused` have
no resume transition. Budget and blocked conditions take precedence over ordinary
exit classification. A blocked entry stops the process even if it would otherwise
keep running. An optional attempt limit is an operational safety cap, not a
wall-clock research tier.

## Exchange and ledger

**The exchange directory is hostile input.** The agent can replace any name at
any moment with a symlink, link loop, FIFO, directory, device, oversized file,
arbitrary bytes or any JSON value. Every read of an agent-writable path goes
through `Session._read_workspace`, including artifact hashing and resume/finish
rehashing. No other code path opens an exchange path by name for reading; the
source regression `test_workspace_reads_are_centralized` checks this rule.
The helper opens with `O_NOFOLLOW | O_NONBLOCK`, traverses parents through
no-follow directory descriptors, checks `fstat` for a regular file, bounds every
read, and records every failure with a named rejection and exception class.
Artifact resolution additionally rejects `RuntimeError` and `OSError`; internal
symlinks remain valid only when their resolved target is inside the workspace.
Caller-selected confinement evidence also uses this reader, including when its
path names an exchange file. Its hash and parsed evidence come from the same bytes.

Progress reads use a window of at most 4 MiB starting at the recorded byte offset
on each poll; the file has no cumulative size cap. A line over 64 KiB is rejected
once and skipped through its newline, including across windows. Exit handling,
termination and recovery confirm group cleanup before draining, snapshot the
progress size once, and read no bytes beyond that snapshot. A drain is capped by
`spec.limits.max_drain_bytes` (positive integer, default **16 MiB**) and
`spec.limits.max_drain_seconds` (positive finite number, default **5 seconds**).
Due lease renewals run between windows. Exhaustion records one
`progress_drain_budget_exhausted` rejection with `bytes_left_unread`; classification
uses the entries accepted so far. Unfinished final lines do not cause a retry loop.
Usage and local snapshots
are capped at 4 MiB. Artifact hashes stream from a no-follow descriptor in chunks
of at most 1 MiB, with a default limit of **16 GiB per artifact**. Set the positive
integer `spec.limits.max_artifact_bytes` higher for larger research outputs;
`artifact_max_artifact_bytes_exceeded` names the limit to raise. All reads also
use `max_drain_seconds` as their per-call time cap. Progress parsing and artifact
validation share one such deadline per window; a checkpoint rehash pass shares
one deadline across all files. The five-name snapshot loop shares one deadline
and reads at most 20 MiB. Hash streaming checks bytes and time between 1 MiB
chunks; timeout is `<kind>_read_timeout`. Polled `progress`, `usage` and `snapshot`
failures are journaled once per filename, reason, device and inode until the
object changes or a read succeeds. Artifact failures always produce a rejection
for each progress line citing them, without storing a deduplication key.

Immutable supervisor inputs are checked against their written hashes before
snapshotting. Before launch, the old `.swarm/session` object is renamed under a
unique `.swarm/.session-retired-*` name through directory descriptors, without
following links; a fresh directory replaces it. The retired tree is then removed
through no-follow directory descriptors, including nested objects, without
traversing symlink targets. Removal shares the supervisor's `max_drain_seconds`
deadline and `max_drain_bytes` budget for enumerated name bytes; it cannot loop
over an agent-sized directory indefinitely. Preparation/removal failure raises
`exchange_prepare_failed` without settling or consuming an attempt. Supervisor
writes use `O_CREAT | O_EXCL | O_NOFOLLOW` and mode 0600 through no-follow directory
descriptors. There are no supervisor temporary files there; stdin is staged outside
the workspace. Caller-supplied confinement evidence paths are resolved first,
then classified against the resolved workspace and read through the helper.

The public supervision guards cover input handling, lease operations, state
writes and escalations: terminate and wait for the owned/confirmed agent group
first, then attempt journaling and settlement, then re-raise the original error.
Each cleanup step is separately guarded so state-directory write failures cannot
prevent signalling or replace the original exception. Only open attempts can
settle. Emergency exception cleanup skips the optional termination hook and its
log opens; orderly termination retains the hook. Stop state, reason and required
escalation are stored on the attempt before killing, so a later retry or exit
retains them even when killing itself raises. Errors in `_surviving`
or `_snapshot` retain a pending `stalled`,
`blocked`, `envelope_breached` or `lease_lost` result and its resume gates, with an
`input_error` exception class on the attempt. An already settled result and its
obligations are never rewritten by the fallback. Event/lease failures after
settlement propagate to the caller. Unconfirmed orphan identities retain the
recovery signal restriction below. Process-control exceptions (`KeyboardInterrupt`
and `SystemExit`) propagate out of the reader.

Tool-reported model and effort are capped at 4096 characters, including a
`[truncated]` suffix, with a corresponding `resolved_model_truncated` or
`resolved_effort_truncated` boolean when recorded. Progress summaries and questions
use the same cap and name any truncations in `truncated_fields`; other progress
strings are bounded by the 64 KiB line limit. These values remain untrusted.

The literal [protocol](../contracts/execution/session/protocol.md) is appended to
every brief and pinned by its manifest SHA256. The supervisor writes
`.swarm/session/brief.md`, `inputs.json`, and, on retry, `resume.json`. The directory
must be ignored in a git workspace. Each input has its artifact id, sha256 and local
path. The agent reads resume first and skips surviving completed steps.

The agent appends newline-delimited `progress.jsonl` objects with `seq`, `kind`,
`step`, `summary`, optional `artifacts` (`artifact_id`, workspace-relative `path`),
and a precise `question` for `blocked`. Sequences restart at 1 for each attempt;
only the exact next sequence is accepted. Kinds are `note`, `step_done`,
`checkpoint`, `blocked`, and `done`. An incomplete final line waits for its newline.
Invalid JSON, unknown kinds, lines above 64 KiB (including newline), invalid
sequences, forbidden paths and missing files are rejected and journaled, without
advancing the expected sequence. Rejection records carry codes, not copied input.

Absolute paths, `..` components and symlinks resolving outside the workspace are
refused. The kernel opens resolved evidence through directory descriptors without
following replacement symlinks, hashes regular files itself and records
`sha256`, `size_bytes`, `stored`, `attempt`, and `ingested_at_utc`. Agent hashes are
ignored. A supplied `checkpoint_sink(path, artifact_id, sha256)` must verify that
it stores those bytes; returning false or raising leaves `stored: false`. A sink
that returns normally without a value has acknowledged storage. Validation of all
artifacts precedes sink calls. Storage failure does not fabricate a stored artifact.
Only a `checkpoint` entry can satisfy an obligation, even though all artifact
attachments are hashed. Completion re-hashes evidence rather than trusting a prior
ledger entry. Later checkpoints replace earlier checkpoints for the same
`(artifact_id, path)` pair; distinct paths are rehashed independently.

The kernel's `ledger.jsonl` lives outside the workspace and is the accepted history.
The agent's progress file cannot set state, report an authoritative hash, or mark an
obligation met. Accepted entries are fsynced before the atomic session-record update.
On load, complete ledger entries restore sequence counters, done/blocked markers and
entry counts if the record lagged. Resume/recover discard an incomplete kernel-ledger
tail only after acquiring ownership; a status read never truncates a live append.

State lives under `<state_dir>/sessions/<session_id>/`, outside the workspace even
when it is not a git worktree. `session.json` is atomically
replaced and fsynced at transitions and polls. `events.jsonl` uses `append_event`
with an explicit journal path; escalations go to `escalations.jsonl`, carry
`escalation: true`, and use a class only when it is in the existing registry. Stall
escalations have no invented registry class. Each `attempts/<n>/` retains argv,
working directory, environment names, stdout/stderr, exchange-file copies, and an
exit record. Raw evidence stays local; `export --redacted` exports only the record,
replacing resolved and unresolved workspace, state directory and home roots,
including aliases in lease repos, confinement evidence and input paths. Unresolved
roots are retained at creation; alias discovery probes only supervisor-supplied
`unresolved_roots`, `spec.lease.repo`, `spec.confinement_evidence`, and
`spec.inputs[].path`. Agent-reported text is never interpreted as a filesystem path. Pass additional replacements
to `export_redacted` for other local roots. Exporting is not publication authority.

## Lease and recovery

The lease key is `<program_id>/<node_id>`, so the authoritative ref is
`refs/swarm/claims/<program_id>/<node_id>`. Ordinary task claims can coexist beside
it. Git compare-and-swap governs acquire, renew and release. A null remote selects
a generated, verified unconfigured remote name, obtaining local transport without
pushing to a configured remote. A named remote is required to exist. Local transport
provides single-host exclusion; a named remote provides shared ref transport.

Renewal is due after one third of the TTL. The initial deadline derives from the
claim's whole-second heartbeat timestamp, rather than the end of a git invocation;
subsequent deadlines leave room for whole-second rounding. TTLs must be at least two
seconds. A failed renewal terminates the process group and ends in `lease_lost`.
Immediately before start and resume touch the workspace, a held lease is renewed
by compare-and-swap regardless of its timer. Failure refuses launch as
`lease_lost`; a stale `held` flag never authorizes a second agent.
Expired claims can be released with their exact expected tip and replaced. No task
or registry file is edited, and no lease is silently delegated to `run-task`.

`recover` is distinct from `resume`: it handles a record still saying `running`
after supervisor loss. Takeover requires an expired authoritative lease, or proof
that the recorded supervisor on this host is gone. Process identities come from
[process_control](process_control.md): platform, PID, process group and the native
start stamp (macOS seconds/microseconds; Linux boot ID/start ticks). Group member
recognition compares every field. Supervisor death compares platform, PID and
start stamp only; changing group is not proof of death. Legacy text start stamps remain readable but never confirm an agent;
a live supervisor with a legacy stamp is unproven, not proof of death. A matching
live process or unavailable identity proof cannot justify an early takeover. Ref updates
remain guarded by their expected tip. Orphan termination is allowed only on the
recorded host and with any recognised recorded group member, including a
descendant after the leader exits. Otherwise an
`orphan_process_unconfirmed` event is written and no signal is sent to that identity.
On this host its group is inspected anyway; if absent, `group_gone` is recorded
and recovery can drain and release normally. Unconfirmed live/foreign groups
are never drained and retain the lease until cleanup can be confirmed.

The launcher's process must head its own process group. The default uses
`start_new_session=True`. Termination runs an optional bounded `terminate_argv`
hook, sends SIGTERM to the agent group, waits the configured grace, then SIGKILL if
needed, through `process_control.terminate_group`. Native group inspection
confirms that no executing group members remain;
zombies are already dead and remain the responsibility of their parent to reap.
Failure to confirm cleanup raises `process_group_not_gone`. Unavailable process
inspection fails closed as `process_inspection_unavailable`. Detached descendants
that deliberately leave the group require real confinement, outside this module.
Owned attempts retain recognised native group-member identities before termination,
including descendants left after parent exit. A non-reaping waiter keeps the
direct leader waitable until group cleanup; that pinned child also authorises
termination when member details are unreadable. Once the leader is reaped, only
recognised recorded members authorise the group. Recovery requires such a member.
Inspection failures retain the lease. `process_group_refused` reports a safety refusal.
There is no inspection subprocess or tool-output parser.

## Timers and envelopes

The **activity clock** resets only when bytes are appended to progress, stdout or
stderr. Choose `stall_after_seconds` longer than the longest legitimate silent
operation. The **checkpoint clock** resets only on accepted progress entries.
Choose `checkpoint_due_seconds` longer than the expected interval between progress
entries; null disables this clock. It detects an agent that keeps printing without
accepted progress. It counts accepted notes as progress, as the interface requires;
it does not prove that useful evidence is being produced.

`next_deadline()` returns an epoch timestamp or null outside `running`. Deadlines
include both clocks, renewal, an optional attempt limit and an adaptive exchange
scan (20 ms to 250 ms). Scans allow portable stdlib file ingestion; the blocking
runner waits until the computed deadline or an exit callback, never a fixed sleep
interval. Exit callbacks wake it even when every deadline is far in the future.

Usage is cumulative within each attempt and summed across attempts. Numeric fields
are nonnegative, finite and monotone, bounded by `2**63 - 1` per reported field;
tokens are integers. Arithmetic overflow, nonfinite and out-of-range values
produce `usage_number_out_of_range`; invalid types produce `usage_invalid_number`.
Malformed/nonobject JSON is rejected as `usage_invalid_json`/`usage_invalid_entry`.
Input/output totals imply
a minimum total when both are reported. Missing values stay null. An envelope is
`enforced` only when its required metrics were reported for every attempt;
otherwise it is `unverifiable`. `Session._enforcement` recomputes this at start,
resume, usage ingestion and finish, even when no usage file changes or appears.
With no limits it is `not_enforced`. Limits are
strict upper bounds: equality is allowed during execution, excess stops the group.
Resume after a breach requires a replacement envelope strictly above usage so far;
removing a limit makes it unbounded. Strict mode refuses limits with usage source
`none`, and refuses a null lease. This cannot prevent dishonest usage reporting.

Before resume the kernel re-hashes every latest `(artifact_id, path)` checkpoint:
absent or changed files become `lost`, and their entire step is removed from `steps_done`.
`resume.json` contains next attempt number, steps done, last summary, surviving
checkpoints and lost checkpoints. The ledger remains historical; it is not rewritten
to hide lost evidence. Attempts are bounded by `max_attempts`.

## Refusal and rejection codes

`SessionError.code` is stable; detail may describe the field or profile diagnostics.

| Code | Condition |
|---|---|
| `invalid_profile` | Launch profile validation failed |
| `invalid_spec` | Invalid identifier, binding backend, workspace, limits, isolation or envelope value; state directory inside workspace (`state_dir_in_workspace` detail) |
| `exchange_dir_not_ignored` | An exchange filename or directory probe is not ignored |
| `exchange_path_forbidden` | Machine-local `.swarm` parent is a symlink at launch |
| `exchange_prepare_failed` | Fresh exchange directory or inputs could not be prepared/removed; prior attempt unchanged; lease stays held until the caller releases it or it expires |
| `confinement_required` | Confined operation lacks evidence declaring `enforced: true` |
| `envelope_unenforceable` | Strict limits with usage source `none` |
| `lease_required` | Strict mode without a lease |
| `lease_held` | Live claim or unproven supervisor loss prevents acquisition/takeover |
| `lease_lost` | Held lease fails prelaunch compare-and-swap; no launch |
| `state_dir_in_worktree` | Durable state would be inside a git worktree |
| `local_transport_unavailable` | Generated local-only remote name has become configured |
| `remote_unavailable` | Caller named an unconfigured remote |
| `brief_hash_mismatch`, `protocol_hash_mismatch` | Supplied brief or pinned protocol fails hashing |
| `posix_required` | Unsupported operating system |
| `invalid_session_id` | Unsafe load identifier |
| `invalid_state` | Operation has no transition from current state |
| `attempts_exhausted` | No attempt remains |
| `operator_note_required` | Stalled or blocked resume lacks a note |
| `envelope_exhausted` | Breached resume lacks an envelope above usage |
| `launcher_process_group_required` | Injected launcher did not isolate its process group; raised after child cleanup |
| `process_group_refused` | Unsafe group ID, own group or neither a recognised member nor a pinned direct child |
| `process_inspection_unavailable`, `process_group_not_gone` | Raised during create/start/poll/exit/terminate/recover when process identity/cleanup cannot be established; lease retained until group confirmed gone |
| `supervisor_input_error` | Resume input preparation failed unexpectedly; no attempt consumed; the original error is chained |
| `artifact_read_timeout` | Checkpoint rehash pass exceeded `max_drain_seconds` |

At wiring, hashing a very large artifact runs on the caller's thread, so the
lease time-to-live must exceed that operation (up to `max_drain_seconds`, plus
other caller work and scheduling margin). There is no heartbeat thread here.

Profile diagnostics are `invalid_profile`, `empty_argv`, `unknown_placeholder`, and
`codex_model_override`. Allowed placeholders are `{python}`, `{workspace}`,
`{exchange_dir}`, `{brief_path}`, `{resume_path}`, `{program_id}`, `{node_id}`,
`{family}`, `{effort}`. Codex profiles cannot pass family/effort substitutions,
model flags, or effort options, including `-c model=...` and
`--config model=...`. Argv delivery appends the rendered brief as one
argument. File delivery exposes its path; stdin delivery uses a finite brief stream.
Otherwise stdin is closed. No shell interprets argv. The launcher passes only the
profile's `env_set`, allowed `env_passthrough` names present in its environment, and
`SWARM_SESSION_ID`, `ATTEMPT`, `WORKSPACE`, `BRIEF`, `INPUTS`, `RESUME`, `PROGRESS`,
`USAGE` (each with the prefix). The child may also see names the operating system
injects into a new process. The launch record's `environment_names` lists exactly
what the launcher passed.

Progress rejection reasons are `line_too_large`, `invalid_json`, `unknown_kind`,
`invalid_seq`, `invalid_entry`, `invalid_artifacts`, `question_required`,
`artifact_path_forbidden`, `artifact_missing`, `artifact_changed`,
`artifact_max_artifact_bytes_exceeded` (raise `spec.limits.max_artifact_bytes`), and
`progress_truncated`, plus `progress_drain_budget_exhausted` with the bytes left
unread. None advances the expected sequence or creates a checkpoint.
Truncation is recorded once until the file catches up, shrinks again or changes
identity. Reader failures use `<kind>_missing`, `<kind>_path_forbidden`,
`<kind>_not_regular`, `<kind>_too_large`, `<kind>_io_error`, `<kind>_read_error`,
or `<kind>_read_timeout`,
where kind is `progress`, `usage`, `snapshot`, `artifact` or `confinement`.
Malformed confinement evidence uses `confinement_invalid_json`.
`exchange_content_changed` records changed supervisor inputs.
`supervisor_input_error` records an unexpected input-boundary failure and its
exception class; an open ordinary attempt ends as `failed`. Pending stricter
settlements retain their state, and settled attempts retain their prior exit.

## Enforcement evidence and remaining work

The following tests are the acceptance mapping, not a claim of live model proof.
Runtime tests use native process inspection in the builder sandbox. Linux backend
evidence is fixture-only; no live Linux run was performed in this lane. All test workspaces and
state directories are temporary, outside the source checkout. No model, network
service or container is used. Bare remotes are local temporary git directories.

| Enforced property | Test in `test_m10_sessions.py` |
|---|---|
| Every mode completes with unique steps, required evidence, hashes and requested binding | `test_modes_complete` |
| Every mode resumes after SIGKILL without repeating surviving steps | `test_modes_kill_and_resume` |
| Changed/missing checkpoints cause reexecution; changed obligations prevent completion | `test_changed_and_missing_checkpoints_are_lost`, `test_checkpoint_mutation_before_exit_is_incomplete` |
| Activity stall, descendant cleanup, lease release, operator note | `test_stall_activity_reaps_child_and_requires_note` |
| SIGKILL after ignored SIGTERM | `test_stall_ignoring_term_uses_kill` |
| Printing cannot defeat the checkpoint clock | `test_checkpoint_clock_reaps_printing_process` |
| Token/spend breach, escalation, cumulative resume budget | `test_token_and_spend_envelopes` |
| Zero exit is insufficient; blocked carries a human question | `test_zero_exit_incomplete_and_blocked` |
| Failed/signal/owner-stop classification and attempt cap | `test_crash_self_signal_orderly_stop_and_attempt_limit` |
| Untrusted sequence, kind, paths, line size, hashes and partial lines | `test_progress_is_untrusted_and_partial_line_waits` |
| Lease exclusion, renewal past TTL, disappearance stops agent | `test_lease_exclusion_renewal_and_loss` |
| Expired creation takeover and superseded lease stops agent | `test_expired_creation_takeover_and_superseded_lease` |
| Injected real launcher, optional attempt cap and terminate hook | `test_injected_launcher_attempt_cap_and_termination_hook` |
| Namespaced claims coexist with task claims; create/read/renew/reap/release on local and bare remote | `test_namespaced_claim_primitives_local_and_named_remote` |
| Session remote choice; no implicit push | `test_session_named_remote_and_no_implicit_push` |
| Supervisor death, orphan cleanup, CLI recover/resume/status/ledger/export | `test_supervisor_kill_recover_and_resume_in_new_process` |
| Live/unprovable holder prevents recovery | `test_recovery_refuses_live_or_unprovable_holder` |
| Missing resolved fields remain null; reported values retained | `test_modes_complete`, `test_resolved_binding_only_from_tool` |
| Finite/closed stdin, environment allowlist, launch names without values | `test_launch_stdin_environment_and_no_secret_values` |
| Creation refusals, profile placeholders and Codex override prohibition | `test_creation_refusals`, `test_profile_codex_overrides_and_unknown_placeholders` |
| Evidence pin and explicit attended no-lease mode | `test_confinement_evidence_and_no_lease_attended` |
| Exit wakeup despite far-future deadlines | `test_exit_callback_wakes_far_future_timers` |
| Redaction and out-of-checkout event journal | `test_redaction_and_external_event_journal` |
| Artifact loops, replaced checkpoint loops, huge usage, progress directory and unreadable progress cannot escape input handling; terminal state permits resume | `test_artifact_self_link_rejected`, `test_checkpoint_replaced_with_link_loop`, `test_hundreds_digit_usage_rejected`, `test_progress_directory_rejected`, `test_unreadable_progress_rejected` |
| Every exchange name rejects links, loops, FIFOs, directories, oversized files, invalid UTF-8, deep JSON and huge numbers within a 35-second safety alarm | `test_every_exchange_file_rejects_hostile_objects` |
| Single workspace reader; no other exchange opens | `test_workspace_reads_are_centralized` |
| Planted final/temporary links cannot overwrite a target on resume | `test_planted_temporary_links_do_not_write_target` |
| Unexpected poll/finish/resume/recover input error records class, terminates live agent/child, releases lease and permits resume | `test_unexpected_exchange_error_stops_agent` |
| Enforcement reflects each new attempt and resumed envelope without a changed usage file | `test_enforcement_recomputed_without_new_usage` |
| Held claims revalidated before start/resume can delete files or launch | `test_held_lease_is_cas_checked_before_launch` |
| Codex model config forms refused alongside effort | `test_codex_config_model_overrides` |
| One rejection per observed truncation | `test_progress_truncation_recorded_once` |
| Same artifact at different paths retains all evidence and removes lost steps | `test_checkpoint_identity_includes_path` |
| Nested unresolved workspace/state aliases redacted | `test_export_redacts_unresolved_roots_everywhere` |
| Recovery ingests the same loop/directory/huge-number inputs; unexpected exceptions settle safely | `test_recover_handles_same_hostile_inputs`, `test_unexpected_input_errors_have_terminal_fallback` |
| Resolution exception classes and all numeric usage rejection cases | `test_artifact_resolution_errors_and_usage_ranges` |
| Confinement evidence cannot bypass the exchange reader | `test_confinement_exchange_input_uses_reader` |
| Durable state cannot be inside a nongit agent workspace | `test_state_directory_cannot_be_agent_writable` |
| Hostile exchange objects cleared before real resume; preparation refusal preserves prior exit | `test_round2_resume_clears_every_exchange_object`, `test_round2_start_clears_session_file`, `test_round2_preparation_failure_raises_without_settling` |
| Kill precedes fallible state writes; settled completion and stricter resume gates survive fallback | `test_round2_handler_kills_before_failed_state_writes`, `test_round2_release_failure_preserves_complete`, `test_round2_fallback_preserves_stricter_states_and_resume_gates` |
| Agent NUL/surrogate strings never probed as paths; reported text bounded with truncation evidence | `test_round2_export_never_resolves_agent_strings`, `test_round2_reported_strings_are_bounded_and_marked` |
| Progress beyond 4 MiB accepted; streamed artifacts beyond 64 MiB accepted and configured limit enforced | `test_round2_progress_past_old_cap_accepts_later_done`, `test_round2_sparse_artifact_past_old_cap_and_configured_limit` |
| Reader failures deduplicated by object | `test_round2_reader_rejections_are_deduplicated_by_object` |
| Caller confinement links resolved before no-follow read | `test_round2_confinement_resolves_caller_links_before_reading` |
| Reader preserves process-control exceptions | `test_round2_reader_preserves_process_control_exceptions` |
| Launch/group inspection errors reach caller; unconfirmed group retains lease | `test_round2_launcher_group_error_reaches_caller`, `test_round2_inspection_and_group_errors_propagate_and_keep_lease` |
| Sparse exit drains bounded by bytes/time; honest multiwindow done retained; descendant gone before drain | `test_round3_sparse_drain_is_bounded_at_every_exit`, `test_round3_drain_time_budget_and_reader_deadlines`, `test_round3_honest_multiwindow_drain_renews_and_keeps_done`, `test_round3_exit_kills_extending_descendant_before_drain` |
| Exited orphan and ended groups rechecked, resume completes and releases | `test_round3_recover_exited_agent_resume_releases_lease` |
| Outer guards kill before journaling and preserve save/renew/escalation errors | `test_round3_outer_guards_kill_before_journaling_and_reraise` |
| Retired trees removed without following links; removal refusal retains lease | `test_round3_exchange_retirement_removed_without_following_links`, `test_round3_exchange_removal_refusal_retains_lease` |
| Every invalid artifact line counted | `test_round3_artifact_rejections_count_each_progress_line` |
| Pending stop survives kill errors and retains resume gate | `test_round3_pending_stricter_stop_survives_kill_error` |
| Resume input failures raise without consuming an attempt | `test_round3_resume_input_failure_raises_stable_code_without_attempt` |
| Decision rules and lease/hash wiring limits documented | `test_round3_decision_rules_and_wiring_limits_documented` |

| Recorded only | Limit |
|---|---|
| Requested family and effort | No proof here of which model ran |
| Resolved model and effort | Tool-reported text, capped and marked when truncated, otherwise null; never inferred from the request |
| Exchange-file usage | A writer of this file can under-report; unreported metrics remain unverifiable |
| Confinement evidence and its hash | Taken at face value; this module does not implement confinement |
| Raw local logs and argv | May contain local/private data; not publication artifacts |

| Deferred capability | Due point |
|---|---|
| Parser for a live tool's own usage stream | Before any unattended live run carrying an envelope |
| Lease delegated to `run-task` | Session/runtime wiring |
| Repeated failure routes to a stronger family | Wiring, with the routing contract |
| Real confinement and detached-descendant control | Confinement preflight before unattended live use |
| Scheduler, brief lint, artifact-store implementation, acceptance and publication | Their owning lanes; before integrated live acceptance |

## Process-test windows

Every condition wait has a 35-second deadline, polled on the condition (20 ms wait
between observations). There are no tests that sleep for a fixed duration and then
assert. The fixture itself may pause or print at intervals to exercise clocks.
Every stub and spawned child has its own 120-second hard alarm. Cleanup signals and
checks every recorded stub PID and descendant PID; CLI processes have their own
process groups and are always waited. CLI commands have a 35-second timeout.

| Tests | Windows |
|---|---|
| Mode completion, usage/binding, stdin/environment, incomplete/blocked, ordinary failures, confinement | Activity 30 s; checkpoint clock off; lease TTL 60 s; TERM grace 0.15 s |
| Kill/resume, changed/missing checkpoint, supervisor-loss recovery | First-attempt fixture pause 15 s; condition wait 35 s; other clocks as above; CLI parent wait 35 s |
| Activity stall and ignored TERM (including children) | Activity 1 s; checkpoint clock off; TTL 60 s; TERM grace 0.15 s |
| Printing without progress | Checkpoint 1 s; activity 3 s; print every 0.02 s; TTL 60 s; TERM grace 0.15 s |
| Changed obligation before normal exit | Fixture pauses 1 s after each checkpoint; activity 30 s; TTL 60 s |
| Renewal | Separate hanging stub with TTL 2 s; wait for elapsed time past TTL and a larger lease ID, then terminate; other lease tests use TTL 60 s |
| Injected launcher and terminate hook | Attempt limit 1 s; activity 30 s; TTL 60 s; TERM grace 0.15 s |
| Expired creation takeover | Explicit claim timestamp minus 4 s against TTL 2 s; 35 s wait for supersession |
| Lease loss, untrusted progress, live recovery refusal | Stub hangs with 120 s alarm; normal clocks; 35 s condition wait |
| Exit callback | Activity/checkpoint/lease deadlines 3600 s; scan deadline forced 3600 s; quick exit must wake within its 35 s safety deadline; safety wake guard 35 s |
| Claim primitive expiry | No sleeping: explicit claim timestamp plus 3 s against TTL 2 s |
| Hostile-input matrix | Each of 40 cells has a 35 s real-time alarm and elapsed-time assertion; data-boundary fixture has no live PID |
| Round-two exchange/cleanup process tests | Normal activity 30 s, TTL 60 s, TERM grace 0.15 s; crash on attempt one for resume matrix; 35 s condition deadlines and 120 s stub alarms |
| Round-three drain/cleanup tests | Sparse progress 1 TiB; byte cap 128 KiB and time cap 35 s; data-only call deadline 35 s; descendant drain uses the same 35 s budget and byte cap; time exhaustion uses a deterministic clock; process clocks/alarms/deadlines as above |
| Unexpected input-error cleanup | Real stub hangs with child; 35 s condition waits; TTL 60 s and TERM grace 0.15 s; each operation is injected separately |

After SIGKILL, group cleanup allows up to 5 s to confirm no executing members. A
failed assertion still invokes cleanup and waits up to 35 s for recorded PIDs to
stop. The 120-second fixture alarm remains an independent final bound.

Run from the repository root with bytecode disabled to keep checks out of the tree:

```sh
PYTHONDONTWRITEBYTECODE=1 make gate
PYTHONDONTWRITEBYTECODE=1 python3.11 -m unittest discover -s tests -p 'test_m10_sessions.py'
PYTHONDONTWRITEBYTECODE=1 python3.11 -m unittest discover -s tests
```

## Loop and entry-point audit

The state directory is supervisor-owned and outside the agent workspace. Ledger,
record and specification loops operate on supervisor-owned data. The following
are all loops over agent-writable data or paths:

| Loop | Supervisor-set budget |
|---|---|
| `_workspace_parent` component traversal | Input path bounded by the 64 KiB progress line or supervisor filename; reader deadline checked per component |
| `_read_workspace` artifact chunks | `max_artifact_bytes` (default 16 GiB), chunks at most 1 MiB; `max_drain_seconds` (default 5 s) |
| `_remove_exchange_tree` directory enumeration/recursion | `max_drain_bytes` (default 16 MiB) in name bytes, and `max_drain_seconds`; no-follow directory descriptors |
| `_surviving` checkpoint rehashes | Supervisor ledger checkpoint count; one shared `max_drain_seconds` deadline plus each artifact byte cap |
| `_ingest` progress lines | Per-call window at most 4 MiB, per-line 64 KiB, shared read/parse deadline |
| `_ingest` artifact validation and sink calls | At most the items encodable in one 64 KiB line; hashes share the ingest deadline and artifact cap; caller-provided sink must itself return |
| `_drain` progress windows | One size snapshot after group death, further capped by `max_drain_bytes` and `max_drain_seconds`; renewal between windows |
| `_usage` metrics and reported binding fields | Fixed four metrics and two strings; input at most 4 MiB with reader deadline; reported strings capped at 4096 characters |
| `_snapshot` exchange files | Fixed five names; each at most 4 MiB; one shared `max_drain_seconds` deadline |
| `_poll` output metadata | Fixed stdout/stderr pair, metadata only; no content-driven loop |

JSON decoding works on the bounded read/line; filesystem calls, JSON parsing,
fsync and caller callbacks are synchronous and cannot be preempted by Python's
cooperative deadline checks. No progress loop uses file size as its sole bound.

| Public entry point | Guard |
|---|---|
| `validate_profile` | Validates caller-supplied profile; no agent exists |
| `Session.create` | Validates before launch; refusal state saved if allocated; no running agent |
| `Session.load`, `Session.__init__` | Validated identifier/state-root containment; observers with no launch |
| `start`, `poll`, `handle_exit`, `terminate`, `resume`, `recover` | `_supervised`: open owned/confirmed attempt cleanup before best-effort journal/settlement, then original exception re-raised |
| `release` | Refuses open/live/foreign/uninspectable groups; rechecks ended local groups missing `group_gone` before releasing |
| `ledger`, `next_deadline` | Supervisor-state observers; no agent-writable content opened |
| `run_to_completion` | Same `_supervised` guard around deadline and wake handling |
| `export_redacted` | In-memory copy; filesystem alias scan only on caller-supplied roots/input paths, never reported strings |
| `main` | CLI delegates to the guarded primitives; serializes `SessionError` codes |

Supervisor-written exchange files are mode 0600. A future launcher that changes
user ID therefore needs a separate access design. Lease renewal uses
`git update-ref` in the lease repository; Git's `reference-transaction` hook can
run there as the supervisor. The wiring lane must keep the lease repository and
its hook configuration outside agent control.

## Prior failure diagnosis

The three failures named in the process-control brief were test defects:

- `test_unexpected_exchange_error_stops_agent` (recover) patched `_ingest`, which
  `_drain` correctly never calls when progress is already consumed. The existing
  setup poll could consume the note, making the injected failure unreachable.
  Injecting at `_drain` exercises the recovery error guard regardless of offset.
- `test_round3_exit_kills_extending_descendant_before_drain` waited for PID-file
  existence, which does not mean its numeric contents have been written. Its
  forked writer could publish progress while the parent was descheduled between
  creating `child.pid` and writing it. It also assigned only 0.5 s to a drain
  that renews a Git lease and fsyncs accepted lines. PID files are now published
  by atomic rename; the test retains its 128 KiB byte budget and sets a generous
  35 s time budget. Its independent read spy still asserts the descendant is
  dead before any drain read.
- `test_round3_outer_guards_kill_before_journaling_and_reraise` (recover/acquire)
  had the same partial PID-file publication race across its subtests. Waiting
  with `tick=poll` could also settle a deliberately silent stub on the original
  3 s activity clock before fault injection. Atomic PID publication and setup
  waits that do not poll separate readiness from the fault under test. Ordinary
  process fixtures now use a 30 s activity clock and 60 s lease; tests of short
  clocks and expiry explicitly choose their short windows.

The load runs also exposed unrelated short-TTL assumptions in exclusion and
foreign-holder refusal tests. A 2 s claim may legitimately expire during setup.
These now use a 60 s claim; renewal past a 2 s TTL remains tested separately by
waiting on both elapsed time and a renewed lease ID. Safety alarms and elapsed
assertions use generous deadlines rather than assuming disk or process scheduling
completes within one second. Every process fixture still has an independent alarm
and asserts no executing owned process remains after cleanup.

## Imported fix rounds and verification map

The process-control lane starts from the later uncommitted round-two/three files;
these fixes are preserved and their tests run with native inspection.

| Round-two item | Implementation and regression tests |
|---|---|
| 1: clear planted exchange objects; preserve ended attempts on preparation failure | `_start` replaces the exchange object and removes the retired tree through descriptors; `exchange_prepare_failed` reaches the caller. `test_round2_resume_clears_every_exchange_object`, `test_round2_start_clears_session_file`, `test_round2_preparation_failure_raises_without_settling` |
| 2: kill before journal; settle only open attempts; retain stricter states | `_input_error`, `_settle`, pending stop state and the outer guard. `test_round2_handler_kills_before_failed_state_writes`, `test_round2_release_failure_preserves_complete`, `test_round2_fallback_preserves_stricter_states_and_resume_gates` |
| 3: redact only supervisor path fields; bound reported strings | `export_redacted` restricts filesystem alias scans; `_usage` and `_ingest` cap reported strings and mark truncation. `test_round2_export_never_resolves_agent_strings`, `test_round2_reported_strings_are_bounded_and_marked` |
| 4: incremental progress and streamed, configurable artifact hashes | `_ingest` reads from its offset; `_hash_artifact` uses bounded chunks and `max_artifact_bytes`. `test_round2_progress_past_old_cap_accepts_later_done`, `test_round2_sparse_artifact_past_old_cap_and_configured_limit` |
| 5: deduplicate persistent reader failures by object | `_read_workspace` keys polled failures by name/kind, reason, device and inode. `test_round2_reader_rejections_are_deduplicated_by_object` |
| 6: resolve caller confinement links first | `create` resolves evidence before classifying and reading it. `test_round2_confinement_resolves_caller_links_before_reading` |
| 7: reader preserves process-control exceptions | `_read_workspace` catches `Exception`. `test_round2_reader_preserves_process_control_exceptions` |
| 8: propagate stable process errors and retain unconfirmed leases | `_inspect` converts native codes; guards re-raise after cleanup; `release` requires group confirmation. `test_round2_launcher_group_error_reaches_caller`, `test_round2_inspection_and_group_errors_propagate_and_keep_lease` |

| Round-three item | Implementation and regression tests |
|---|---|
| 1: stop descendants before a bounded drain | `_handle_exit`, `_stop` and confirmed recovery kill before `_drain`; one size snapshot, byte/time budgets, renewal between windows. `test_round3_sparse_drain_is_bounded_at_every_exit`, `test_round3_drain_time_budget_and_reader_deadlines`, `test_round3_honest_multiwindow_drain_renews_and_keeps_done`, `test_round3_exit_kills_extending_descendant_before_drain` |
| 2: recheck ended/unconfirmed groups before release | `release` and unconfirmed recovery inspect local groups without signalling unconfirmed identities. `test_round3_recover_exited_agent_resume_releases_lease` |
| 3: restore outer guards and kill before escalation/journaling | `_supervised` covers public supervision calls and the blocking runner; `_poll` escalates after stopping. `test_round3_outer_guards_kill_before_journaling_and_reraise` |
| 4: remove retired exchange trees safely | `_remove_exchange_tree` uses no-follow descriptors with budgets; failures retain the lease. `test_round3_exchange_retirement_removed_without_following_links`, `test_round3_exchange_removal_refusal_retains_lease` |
| 5: count every invalid artifact line | Reader deduplication is restricted to progress/usage/snapshot polling. `test_round3_artifact_rejections_count_each_progress_line` |
| 6: retain intended stop state if killing fails | `_stop` stores `pending_stop` before killing; the exit handler honours it. `test_round3_pending_stricter_stop_survives_kill_error` |
| 7: resume input errors must reach the caller | `resume` preserves stable codes or raises `supervisor_input_error`, without consuming an attempt. `test_round3_resume_input_failure_raises_stable_code_without_attempt` |
| 8: document preparation lease retention and synchronous hash/TTL requirements | Raised-code table and caller-thread hashing note above. `test_round3_decision_rules_and_wiring_limits_documented` |

## Inspection migration inventory

| Previous inspection | Native replacement |
|---|---|
| `_started` command in creation, launch (supervisor and agent) and recovery | `process_control.identity`, stored as the full identity object |
| `_matches` in recovery's supervisor-death and agent-confirmation decisions | Supervisor platform/PID/start comparison and recognised recorded group members; legacy strings cannot confirm a live process |
| `_group_alive` command in release, termination (agent and optional hook) and unconfirmed recovery | `process_control.group_gone` / `group_members` |
| Handwritten TERM/KILL inspection/wait loop, including hook cleanup | `process_control.terminate_group`; direct child `wait` still reaps the owned child |
| Test helper's command-based `alive` check | `process_control.identity` |

`test_supervisor_inspects_without_process_tools` checks the source structure:
no inspection command literal or retired parser helpers, `subprocess.run` only
inside the Git helper, and `subprocess.Popen` only inside the launcher.
`test_native_process_records_and_legacy_recovery` exercises the new record form
and a legacy string recovery that sends no signal to the unconfirmed process.

## Live unconfirmed recovery groups

The owner resolved the earlier resume policy gap in review item 7. Recovery of a
live legacy group still sends no signal and retains the lease. Resume now refuses
with `process_group_not_gone` until every prior group is confirmed gone, so no
second attempt can overlap the first. Unconfirmed groups on another host also
refuse; the local supervisor cannot establish their absence.
