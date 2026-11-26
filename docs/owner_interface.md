# Owner interface

The kernel asks the owner only for decisions reserved to the owner. Research judgment,
implementation choices and adjudication remain with the Principal (`principal`, family
`fable`). Its authority never moves to a weaker role or family. This implements the human
gates in the plan, sections 4.1, 4.3, 5.6 and 7, without replacing existing escalation handling.

The six permitted classes are:

| Class | Required class fields | Synthetic example |
| --- | --- | --- |
| `payment` | amount, currency, payee, purpose | Project `toy-emp` requests 12 XTS for a bounded run. |
| `external_send` | recipient, channel, content path and sha256 | Project `toy-mod` asks to send a pinned bundle to `recipient@example.invalid`. |
| `sign_in` | service, access_needed, why | Project `toy-mix` needs an account only the owner can provide. Never include credentials or secrets. |
| `locked_design_change` | lock path and sha256, change, consequence_for_results | Project `toy-emp` proposes amending its approved lock and explains the rerun consequence. |
| `direction_choice` | rule_search, decision_rule set to null | Project `toy-mod` asks whether to park after searching its lock and other records for an applicable rule. |
| `release_attestation` | release path and sha256, owner_checks | Project `toy-mix` presents a pinned release bundle and the checks the owner must perform personally. |

A rule search lists each record's path, sha256 and `looked_for`. A present design lock's
source hashes must all have been searched. Every direction choice requires a nonempty
rule search, including when no design lock exists. If a rule already decides the direction,
the Principal applies and records that rule rather than asking the owner to decide again.
The module verifies references and structure; it cannot judge whether prose is true or
whether a choice really lacks a rule. A raiser must accurately classify its request.

The plan's topic and venue choices, initial design approval, program graph and initial
locks map to `direction_choice`. Amendments, binding changes and waivers of locked
requirements map to `locked_design_change`. Release and submission attestation maps to
`release_attestation`; actually sending or publishing the bundle separately maps to
`external_send`. Spending or increasing a ceiling is `payment`; access only the owner can
supply is `sign_in`. Confidential material sent to a provider outside the case allowlist
is `external_send`. Selecting a reviewer family, an execution environment or an isolation
policy belongs to `direction_choice` only when no recorded rule resolves it; changing an
approved binding or isolation lock belongs to `locked_design_change`. An audit pass is a
kernel verdict shown at release, without an extra owner sign-off. Panel disagreement or a
reconstruction failure alone goes to the Principal; an unresolved case requiring a lock
amendment or owner attestation must be recast in that permitted class. Approval to build
the machinery supplies no future scientific approval.

## Decision record

**The owner decides only what the owner was shown.** Everything a decision will record or cause must be rendered in the memo the owner reads, in words: each option's effect on the project and any action it requires of the owner. A decision record may contain nothing that the rendered memo did not show, and the memo's hash is bound into the decision.

Every option starts with a renderer-owned line containing only its safe id, either
`Effect on the project: <disposition>` or `No effect on the project's disposition`,
and `Owner action required: yes` or `Owner action required: no`. Its supplied label and
consequence follow on separate, labelled lines indented two spaces; continuation lines
are indented four spaces. Whitespace runs within each rendered line collapse to one
space. Option ids match `^[a-z0-9_-]{1,32}$`, labels have at most 80 characters and
consequences at most 240 characters before normalization, as specified in the schema.
The exact effect phrases, owner-action phrase and renderer section headings are refused
anywhere in supplied text. Ordinary words such as Review and Record remain permitted.
The same option text
appears in full notifications and the brief's waiting list. Pointer notifications retain
their text-free contract and point to that memo. An effect is permitted only on a
`direction_choice` for a named project, so it must pass the decision-rule and design-lock
search checks. Other classes and portfolio-wide questions refuse `effect_not_permitted`.

Each question records the rendered memo's hash, the template's hash, and a hash of the
question bound to that memo. The rendered bytes stay in the private store. For a prompted
answer, `decide` shows those stored bytes and verifies their hash and the question binding
before capturing anything. Neither `decide` nor `check` re-renders historical memos with
the current code or template. Template changes affect only newly asked questions.
A mismatch refuses
`memo_changed_since_asked`; a successful decision records `memo_sha256`. The memo also
discloses each answer-record field, including the owner's supplied name and optional
note, the capture provenance and the journal metadata. The chosen option, project and
effect come only from that memo; capture details and the owner's own words are supplied
when answering. The separate unprompted disposition command records the owner's direct
instruction without a question.

## Private home and invocation

Use Python 3.11. Supply `--home <dir>` or `SWARM_PORTFOLIO_HOME`. There is no default and
the directory must already exist. After resolving symlinks, the module rejects a `.git`
entry in that directory or any parent and rejects any group or other permission on the
home. All store writes are under `owner/`, directories mode 0700 and files mode 0600.
Existing artifacts are never replaced; journals append sorted JSON, flush and fsync.
Store symlinks and hard-linked files are refused. The only configured process execution
is the owner-authored command sink described below.

Every command verifies the four files pinned by `contracts/owner/manifest.json` before
parsing arguments. Every command accepts `--as-of YYYY-MM-DDTHH:MM:SSZ`; use it to reproduce
a view. Defaults use calendar dates in UTC. Home and time arguments work before or after
the subcommand. Project ids match `^[a-z][a-z0-9_-]{1,39}$`.

For example, with an already prepared private home and synthetic JSON inputs:

```sh
python3.11 scripts/owner_interface.py --home /private/tmp/synthetic-private --as-of 2026-01-21T00:00:00Z ask --question /private/tmp/synthetic-question.json
python3.11 scripts/owner_interface.py --home /private/tmp/synthetic-private --as-of 2026-01-21T00:00:00Z status --json
```

No command imports another script or writes an observation into a project checkout.

## Questions, refusals and defaults

`ask --question <file>` accepts the shape illustrated in the synthetic fixtures. It
records a `question`, writes `owner/memos/<question_id>.md`, and notifies. Each memo has
exactly these headings in order:

```md
# Decision needed
## Class
## Options
## Recommendation
## Evidence
## Default
## How to answer
```

The memo is at most 60 lines and 5000 characters. The question includes at least two
options with consequences, a Principal recommendation, hashed file evidence or fact
references, what waits meanwhile, and a dated default. Class fields appear in the memo and remain in the ledger
alongside the complete submitted question. Evidence cites a fact as
`project_id/producer:kind[:key]`. Source files must match their hashes at submission.
Single-line fields refuse line separators and control characters. Multiline prose
refuses controls, indented headings, underlined headings and the exact reserved renderer phrases. Rendering
keeps free text under field labels, with indented, labelled continuation lines even for
text planted directly in a ledger.

A refused question exits 3, appends `question_refused` with the submitted payload and
reason, and records `route: principal`. A choice of estimator without an owner gate is
refused as `class_not_permitted`. The Principal decides it with
`principal-decide --decision <file>`, recording subject, project, decision, reason,
alternatives, evidence, Principal identity, reversibility and an empty `involves` list.
It can link `refused_question` and set `revisit_on`. It cannot claim any of the six owner
classes, supply a disposition effect or label itself as the owner. Other command
validation failures exit 2; a successful command exits 0.

The named question refusals are `class_missing`, `class_not_permitted`,
`class_fields_missing:<field>`, `decision_rule_on_record`, `design_lock_not_searched`,
`too_few_options`, `recommendation_unknown_option`, `recommender_not_principal`,
`default_missing`, `default_date_missing`, `default_requires_owner`, `evidence_missing`,
`evidence_hash_mismatch`, `evidence_unknown_fact`, `memo_too_long`, and
`duplicate_open_question`, plus `rule_search_empty`, `effect_not_permitted` and
`text_structure_invalid:<field_path>`. Additional structural controls reject invalid project ids,
dates, options, class field types, unexpected class fields and injected memo headings.

A default is permission only to do nothing. Its option must require no owner action and
carry no `effect`. `sweep` records a due default once, never before its date and never
changes disposition. Defaulted questions stop appearing as waiting; the owner can still
answer later and the decision records `default_was_applied`. Owner decisions also close
waiting questions. Recommendations, refusals, Principal decisions and defaults never
change a project's disposition.

## Capturing an owner decision

Use `decide --question <id> --option <id> --owner <name>`, with optional `--note` and
`--transcribed-from <file>`. An unprompted disposition uses
`decide --unprompted --project <id> --disposition committed|parked|stopped --owner <name>`.
Only `owner_decision` can contain `decided_by`, fixed to `owner`. The latest such entry
with `effect.disposition` determines disposition; without one it is `unrecorded`.
The module records effects; it does not execute payments, sends or other actions.

The exact capture rule is: without a transcription, standard input must be a terminal
and `SWARM_ACTOR_SESSION` must be absent. Capture is then `interactive_terminal`.
Otherwise `--transcribed-from` is mandatory. The file containing the owner's own words
is copied byte for byte into `owner/statements/`, with its sha256 recorded and capture
labelled `transcribed`. An explicit transcription uses that mode even in a terminal.
An empty statement is refused. If `owner/config.json` names the owner, names must match.
This is a tripwire and a provenance label, not authentication or proof of consent.
Never include secrets in questions, evidence, statements or refusal payloads.

## Triage from recorded facts

`triage-input` reads `<home>/*/facts/<project_id>/<timestamp>.json` and freezes
`owner/triage/<review_id>/input.json` and `prompt.md`. It selects the latest snapshot of
each producer at or before the requested time. It includes every project with a valid
snapshot, all facts in force with source path/hash, age and stale flag, disposition and
open questions. Missing required kinds appear explicitly as unknown with reason
`no_fact_recorded`; an unknown is always displayed as `not recorded`. Invalid snapshots
are listed with their path, hash and validation reason, even if another snapshot is
usable. They are never repaired or silently dropped. Snapshot content, project, producer,
fact ids, filename timestamp and unknown-value semantics are validated locally; this
module does not own or create the shared fact schema.
The filename must be a timestamp, but need not equal `as_of`: a producer can advance
the filename to avoid overwriting a pull at the same instant. Selection uses `as_of`,
breaking ties by filename, rather than treating that collision as an invalid snapshot.

The Principal reviews this input outside the module, using the pinned instructions. It
ranks every project, gives an expected-value summary and fact references, recommends
commit, park or stop, and supports each reason with references in that input. Anything
it would rely on that is absent belongs in `unrecorded_considerations`; a nonempty list
prevents recording. Parking or stopping needs at least one recorded, non-stale fact
belonging to that project among its reasons. The module validates citations, not the
scientific merit of the prose.

`triage-record --review-id <id> --review <file> [--invocation-record <file>]` verifies the
input hash, Principal identity, complete project set, ranks and evidence. It copies the
review into the private home and journals `triage_review`. Its fields are recommendations,
never decisions. An invocation file is copied and labelled `journaled_invocation`;
without one the origin is `supplied_file`. The label does not authenticate the invocation.
A cited program rule must be hash-matched to a source in the frozen input (or its pinned
policy); the routing is recorded under `routed_to_program_rule` and raises no question.

For a differing recommendation with no rule, it submits a `direction_choice` through the
same validation as `ask`. Keeping the current disposition is the inactive default;
adopting the recommendation carries the effect. The default date is 14 days ahead.
The rule search includes policy and present design-lock sources; validation uses facts
in force when the question is actually raised. A generated question can therefore be
refused and routed to the Principal, for example if its memo is too long. The recorded
review stays a recommendation. `triage-record` processes every project, prints each
refused question's id, project and reason, and exits 3 if any question was refused. Each
refusal is journaled and appears under the brief's own `Refused questions` heading.
Design-lock sources taken from facts are checked against the recorded sha256 and resolved
against the project's registered root in `portfolio/registry.jsonl`, never the command's
working directory. A recommendation never substitutes for the owner's answer.

## Brief, status and integrity

`brief --from <date> --to <date>` writes Markdown and a JSON twin under `owner/briefs/`,
records `brief_generated`, and notifies. Both dates are inclusive UTC calendar days.
Sections are waiting decisions; Principal decisions in the period; owner decisions;
defaults; the latest triage, explicitly labelled recommendations and with origin; projects
in id order with disposition, required facts, changes since the beginning and missing
information; refused questions; invalid snapshots; failed notifications. Items carry a ledger entry sha256
or a snapshot path/hash and fact id. An absent kind is anchored to a project record and
labelled `no_fact_recorded`; it has no invented fact id. Historical disposition uses only
decisions in force by the period end. Output ids derive from content, so the same record,
facts and arguments yield the same bytes. Repeating a brief with successful delivery
reuses those immutable artifacts while recording another generation and notification.
Project blocks anchor to the latest associated ledger entry of any type; without one,
they use the latest valid snapshot, including an empty snapshot. The owner-decisions
section uses only `owner_decision` ledger entries and prints each entry's ledger sha256.

`status [--json] [--project <id>]` shows one row per project: category, disposition, stage,
gates, verification, panel concerns, collisions, next deadline, spend, waiting owner
questions and age of the oldest fact. Multiple producers remain visible as multiple
values. Unknowns are not rendered as zero or passing. Portfolio-wide questions and
invalid snapshots are shown separately.

`check` validates ledger schemas, unique ids, entry hashes and the append chain, owner
capture and question references, and memo/input/review/brief hashes. It checks copied
statements and invocation records and notification outbox records too. Every reported
failure names an entry (or an unreadable line) and a rule. Hash chaining detects
accidental edits; it is not a signature and a writer with store access can rewrite it.
Malformed rows are listed as failures alongside other collected errors. An unexpected
command error ends with `unexpected_error:<exception_class>` and exit 2, without a traceback.

## Notification sink and limits

The owner alone writes `owner/config.json`, for example:

```json
{"owner_name":"Fixture Owner","sink":{"type":"file"},"payload":"pointer"}
```

With no config, the sink is `file`. Exactly two adapters exist: `file` and `command`.
Both append the payload to `owner/outbox.jsonl`; file delivery records `written:file`.
A command requires `{"type":"command","argv":["/absolute/local/consumer"]}` in that
private config. Its first argument must be an absolute path; bare executable names and
relative paths refuse `sink_argv_invalid`. Availability is checked only when delivering:
a missing executable records `failed:FileNotFoundError`, preserving the question and
leaving all commands usable.
It runs without a shell, receives JSON on standard input and has a ten
second timeout. A successful result is `command_exit_0`, otherwise `failed:<reason>`;
failure is recorded and does not fail the triggering command. No argument, environment
variable or tracked file can supply the command. The command is an owner-selected local
process; its own behavior is outside this module's isolation boundary. There is no
webhook adapter, mail sender or network client in this module.

Pointer payloads contain only notification id, about kind/id, class, project id, default
date and local path, with nulls where inapplicable. They contain no free text. `full`
adds the one-line decision and, for questions, the same option, effect and owner-action
text as the memo. `notify --about question:<id>` or `brief:<id>` redelivers and
journals another notification. A bad sink type is `sink_type_not_permitted`.

This module does not call a model, produce portfolio facts, schedule reviews or briefs,
route existing escalation/free-text channels, enforce parked/stopped work, authenticate
the owner, attest scientific validity, execute owner-approved actions or add a quality
gate. It supplies a private record and review interface for those later integrations.

## Diagnostic reference

These are the complete named refusal and integrity diagnostic families. The question
refusals listed above are journaled with the submitted payload; other validation failures
are reported on standard error with exit 2. Filesystem and JSON parsing errors additionally
report the underlying exception. A failed sink uses its result string and does not refuse
the parent command.

| Surface | Reasons |
| --- | --- |
| Home, contracts and store | `portfolio_home_not_configured`, `portfolio_home_missing`, `portfolio_home_in_git_worktree`, `portfolio_home_permissions`, `manifest_mismatch:<file>`, `store_path_invalid`, `private_store_symlink`, `private_store_permissions`, `immutable_artifact_exists:<path>` |
| Common structure | `invalid_json:<constant>`, `as_of_invalid`, `date_invalid`, `project_id_invalid`, `text_structure_invalid:<field_path>`, `unexpected_error:<exception_class>`; schema diagnostics `<value_path>:oneOf`, `:not`, `:const`, `:enum`, `:type`, `:required`, `:extra:<field>`, `:items`, `:string`, `:minimum` (including `question_invalid` and `review_invalid` paths) |
| Questions | `class_missing`, `class_not_permitted`, `class_fields_missing:<field>`, `class_fields_invalid:<field>` (including `unexpected_field`), `decision_rule_on_record`, `design_lock_not_searched`, `rule_search_empty`, `effect_not_permitted`, `too_few_options`, `options_invalid`, `recommendation_unknown_option`, `recommender_not_principal`, `default_missing`, `default_date_missing`, `default_requires_owner`, `evidence_missing`, `evidence_hash_mismatch`, `evidence_unknown_fact`, `memo_too_long`, `memo_shape_invalid`, `duplicate_open_question` |
| Principal decisions | `principal_decision_invalid`, `principal_reason_missing`, `principal_family_mismatch`, `principal_involves_invalid`, `owner_only:<class>`, `principal_effect_not_permitted`; common project, evidence and schema diagnostics apply |
| Owner decisions | `owner_name_missing`, `owner_name_mismatch`, `owner_statement_empty`, `owner_decision_capture_missing`, `question_unknown`, `option_unknown`, `memo_changed_since_asked`, `unprompted_disposition_missing`, `prompted_disposition_not_permitted` |
| Triage | `review_id_invalid`, `review_input_unknown`, `input_sha256_mismatch`, `review_id_mismatch`, `review_projects_invalid`, `reviewer_not_principal`, `duplicate_project`, `project_set_mismatch`, `ranks_invalid`, `reason_evidence_missing`, `review_unknown_fact`, `park_stop_without_current_recorded_fact`, `decision_rule_hash_mismatch`, `decision_rule_not_in_input`, `unrecorded_considerations_not_empty`, `review_already_recorded`; generated questions use all question controls |
| Brief | `period_invalid` |
| Sink and redelivery | `sink_config_invalid`, `sink_type_not_permitted`, `sink_payload_invalid`, `sink_argv_invalid`, `notification_target_unknown`, `notification_kind_not_permitted`, `notification_target_invalid` |
| Ledger and artifact checks | `ledger_entry_not_object`, `question_not_object`, `duplicate_id`, `entry_hash_mismatch`, `journal_chain_mismatch`, `owner_option_mismatch`, `memo_hash_mismatch`, `statement_hash_mismatch`, `input_hash_mismatch`, `review_hash_mismatch`, `invocation_hash_mismatch`, `brief_hash_mismatch`, `brief_json_hash_mismatch`, `duplicate_notification_id`, `outbox_record_missing`; capture, question, time and schema diagnostics apply, prefixed with entry id or line number |
| Invalid snapshots (listed, without failing the command) | `snapshot_shape`, `snapshot_schema_version`, `snapshot_path`, `snapshot_producer_or_facts`, `snapshot_symlink`, `fact_shape`, `fact_id`, `fact_status_or_sources`, `unknown_fact_shape`, `fact_source_shape`; common time, project, JSON and filesystem diagnostics apply |

Sink result strings are `written:file`, `command_exit_0`, `failed:command_exit_<code>`,
`failed:timeout`, or `failed:<exception class>` for process-launch errors.
