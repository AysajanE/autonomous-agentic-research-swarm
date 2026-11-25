# Workstream sessions

`scripts/workstream_session.py` supervises one workstream in a supplied workspace.
It uses Python 3.11 and POSIX process groups, git claim refs, and an injectable
launcher. It does not select workstreams, run acceptance gates, commit, or verify
which model actually ran. The caller owns all state changes; a waiter thread only
waits for process exit and notifies the caller. The scheduler can call `start`,
`poll`, `next_deadline` and `handle_exit`, or use `run_to_completion`.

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
| Any input-handling transition | Unexpected exchange-input exception | `failed`, reason `supervisor_input_error`; owned/confirmed process group terminated |
| `running` with lost supervisor | Successful `recover()` and conditional orphan termination | `interrupted` |
| `failed`, `interrupted`, `incomplete` | `resume()`, attempts remain | `running`, next attempt |
| `stalled`, `blocked` | `resume(operator_note=...)`, attempts remain | `running`, next attempt; note recorded |
| `envelope_breached` | `resume(envelope=...)` exceeds usage already recorded, attempts remain | `running`, next attempt |
| Any state | Invalid operation or failed precondition | Refusal; no launch |

Every settled attempt releases its lease. `release()` is idempotent. Calling it
while a process is running gives up exclusion; the owner should terminate first.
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

Each exchange read is capped at 4 MiB (including accumulated progress); each
artifact at 64 MiB. Excess is rejected before reading. A concurrently growing
file cannot extend the read beyond the bound. Immutable supervisor inputs are
checked against their written hashes before snapshotting. Supervisor writes
inside the workspace unlink each destination and create it with
`O_CREAT | O_EXCL | O_NOFOLLOW`, through no-follow directory descriptors. There
are no supervisor temporary files there; stdin is staged outside the workspace.
The poll, finish, resume and recover input boundaries have a final exception
defence: record `supervisor_input_error` with the exception class, terminate the
owned/confirmed agent group, and settle as resumable `failed` without further
workspace reads. Unconfirmed orphan identities retain the recovery signal
restriction below.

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
roots are retained at creation; export also finds equivalent path aliases in
older records. Pass additional replacements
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
that the recorded supervisor on this host is gone. Process identity is PID plus
`ps -p <pid> -o lstart=` at launch, with C locale and UTC timezone. A matching live
process or unavailable identity proof cannot justify an early takeover. Ref updates
remain guarded by their expected tip. Orphan termination is allowed only on the
recorded host and with matching agent PID/start time. Otherwise an
`orphan_process_unconfirmed` event is written and no signal is sent to that identity.

The launcher's process must head its own process group. The default uses
`start_new_session=True`. Termination runs an optional bounded `terminate_argv`
hook, sends SIGTERM to the agent group, waits the configured grace, then SIGKILL if
needed. `ps -axo pid=,pgid=,stat=` confirms that no executing group members remain;
zombies are already dead and remain the responsibility of their parent to reap.
Failure to confirm cleanup raises `process_group_not_gone`. Unavailable process
inspection fails closed as `process_inspection_unavailable`. Detached descendants
that deliberately leave the group require real confinement, outside this module.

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
| `exchange_path_forbidden` | Exchange directory or its machine-local parent is a symlink at launch |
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
| `launcher_process_group_required` | Injected launcher did not isolate its process group |
| `process_inspection_unavailable`, `process_group_not_gone` | Process identity/cleanup cannot be established |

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
`artifact_path_forbidden`, `artifact_missing`, `artifact_changed`, and
`progress_truncated`. None advances the expected sequence or creates a checkpoint.
Truncation is recorded once until the file catches up, shrinks again or changes
identity. Reader failures use `<kind>_missing`, `<kind>_path_forbidden`,
`<kind>_not_regular`, `<kind>_too_large`, `<kind>_io_error`, or `<kind>_read_error`,
where kind is `progress`, `usage`, `snapshot`, `artifact` or `confinement`.
Malformed confinement evidence uses `confinement_invalid_json`.
`exchange_content_changed` records changed supervisor inputs.
`supervisor_input_error` records an unexpected input-boundary failure and its
exception class; it ends the attempt as `failed`, so normal resume rules apply.

## Enforcement evidence and remaining work

The following tests are the acceptance mapping, not a claim of live model proof.
Runtime tests require working `ps` process inspection; a restricted sandbox that
denies it cannot certify the process properties below. All test workspaces and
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
| Every exchange name rejects links, loops, FIFOs, directories, oversized files, invalid UTF-8, deep JSON and huge numbers within a one-second alarm | `test_every_exchange_file_rejects_hostile_objects` |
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

| Recorded only | Limit |
|---|---|
| Requested family and effort | No proof here of which model ran |
| Resolved model and effort | Exactly what the tool reported, otherwise null; never inferred from the request |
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
Every stub and spawned child has its own 25-second hard alarm. Cleanup signals and
checks every recorded stub PID and descendant PID; CLI processes have their own
process groups and are always waited. CLI commands have a 35-second timeout.

| Tests | Windows |
|---|---|
| Mode completion, usage/binding, stdin/environment, incomplete/blocked, ordinary failures, confinement | Activity 3 s; checkpoint clock off; lease TTL 2 s; TERM grace 0.15 s |
| Kill/resume, changed/missing checkpoint, supervisor-loss recovery | First-attempt fixture pause 15 s; condition wait 35 s; other clocks as above; CLI parent wait 10 s |
| Activity stall and ignored TERM (including children) | Activity 1 s; checkpoint clock off; TTL 2 s; TERM grace 0.15 s |
| Printing without progress | Checkpoint 1 s; activity 3 s; print every 0.02 s; TTL 2 s; TERM grace 0.15 s |
| Changed obligation before normal exit | Fixture pauses 1 s after each checkpoint; activity 3 s; TTL 2 s |
| Renewal | Fixture pauses 2.4 s, exceeding TTL 2 s; activity 3 s; renewal every TTL/3 |
| Injected launcher and terminate hook | Attempt limit 1 s; activity 3 s; TTL 2 s; TERM grace 0.15 s |
| Expired creation takeover | Explicit claim timestamp minus 4 s against TTL 2 s; 35 s wait for supersession |
| Lease loss, untrusted progress, live recovery refusal | Stub hangs with 25 s alarm; normal clocks; 35 s condition wait |
| Exit callback | Activity/checkpoint/lease deadlines 3600 s; scan deadline forced 3600 s; quick exit must wake within 5 s; safety wake guard 35 s |
| Claim primitive expiry | No sleeping: explicit claim timestamp plus 3 s against TTL 2 s |
| Hostile-input matrix | Each of 40 cells has a 1 s real-time alarm and elapsed-time assertion; data-boundary fixture has no live PID |
| Unexpected input-error cleanup | Real stub hangs with child; 35 s condition waits; TTL 2 s and TERM grace 0.15 s; each operation is injected separately |

After SIGKILL, group cleanup allows up to 5 s to confirm no executing members. A
failed assertion still invokes cleanup and waits up to 35 s for recorded PIDs to
stop. The 25-second fixture alarm remains an independent final bound.

Run from the repository root with bytecode disabled to keep checks out of the tree:

```sh
PYTHONDONTWRITEBYTECODE=1 make gate
PYTHONDONTWRITEBYTECODE=1 python3.11 -m unittest discover -s tests -p 'test_m10_sessions.py'
PYTHONDONTWRITEBYTECODE=1 python3.11 -m unittest discover -s tests
```
