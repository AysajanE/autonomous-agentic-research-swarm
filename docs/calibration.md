# Panel calibration

The panel has two separately measured capabilities: finding the grounds that
decided an outcome, and forecasting the outcome. Calibration produces one authority
record with independent `fault_finding` and `decision_forecast` entries. A scope
names a research mode, a venue group and the exact harness binding. Passing one
scope says nothing about another.

These v1 contracts add a private-corpus and evidence interface without changing
the panel runner or the empirical protocol. Downstream modules should query the
authority record; this component does not change any design or release gate.
The schemas are `calibration_case_v1`, `calibration_key_v1`,
`calibration_protocol_v1`, `calibration_scores_v1` and `panel_authority_v1` under
`contracts/schemas/`. Cross-field rules are enforced in `scripts/calibration.py`.

## Private preparation and sequence

1. Create an owner-only directory outside every git work tree, for example a
   directory chosen by the owner with mode `0700`. Set `SWARM_CALIBRATION_HOME`
   or pass `--corpus DIR` before the subcommand. There is no default corpus.
   Resolved paths, including symlinks, must stay within the private corpus for
   cases, protocols, panel runs and judgment transcripts.
2. Prepare `cases/CASE_ID/key.json` from the decision documents **before reading
   the manuscript**. Record the preparer and the declaration
   `prepared_before_reading_manuscript: true`. Each ground has an id, statement,
   decisive flag, decision-document id, verbatim quote and the SHA-256 of its
   UTF-8 bytes. The checker verifies both the hash and the substring. At least
   one ground must be decisive. Preparation itself is outside this tool's scope.
3. Prepare the blinded manuscript text and `case.json`. Record mode (`empirical`,
   `modeling` or `hybrid`), venue profile id, submission round, realised outcome,
   decision date, split, `spent_at`, separate manuscript/decision provider lists,
   manuscript path/hash and decision-document ids/paths/hashes. Paths are relative
   to the case directory and resolve inside the corpus. Use the panel's five
   outcomes: `desk_reject`, `reject_after_review`, `major_revision`,
   `minor_revision`, `accept`.
4. Write and freeze a protocol before reading outputs. Bind the instruction text,
   every venue profile, report schema and models file by SHA-256; list cases and
   their splits; choose one seat per `(role, vendor)` roster entry; copy the exact
   definitions from `calibration.MEASURES`; set all pass bars, outcome groups,
   sourced base rates and calibration settings. Outcome groups partition the five
   outcomes; `rejection` contains exactly the two rejection outcomes. Venue groups
   partition the bound profiles. Each base-rate distribution covers the outcome
   groups, sums to one and has probabilities strictly between zero and one.
5. Run the unchanged panel CLI with private output directories. Before sending
   manuscripts, use `may-send` for every seat provider and copy those permissions
   into the panel plan. This lane does not wrap or intercept the panel CLI.
6. Run `judge` for every case and scorer pass. It checks both provider permissions
   before any invocation, binds the run and marks the case spent before reading
   run output, seals and validates the run, and journals the scorer invocation.
   Different `--pass` labels repeat the scorer on that same bound panel output;
   every pass remains evidence. A case/pass pair cannot be overwritten.
7. Run `score` with exactly the protocol's cases, then `report`. Every case must
   have the same pass labels. Every score source must have a journaled invocation.
8. Run `calibrate` for descriptive and leave-one-out decision calibration, then
   `authority`. A fitted recalibration is diagnostic until a new held-out protocol
   validates that method. It cannot rescue a failing preregistered raw-forecast bar.

Commands write outside git only; judgment output must be inside the private
corpus. The authority command's conventional output name is
`reports/status/panel_authority.json`; provide an explicit external `--out` in a
checkout. Never generate an authority record for the repository's own study.
Errors print fixed codes, without manuscript, key or decision text. Runtime files
are private, and the corpus's `0700` ancestor protects panel-generated files too.

```sh
python3.11 scripts/calibration.py --corpus "$PRIVATE_CORPUS" corpus check
python3.11 scripts/calibration.py --corpus "$PRIVATE_CORPUS" may-send \
  --case invented_case --document decision --provider openai
python3.11 scripts/calibration.py --corpus "$PRIVATE_CORPUS" protocol freeze \
  --protocol "$PRIVATE_CORPUS/protocol.json"
python3.11 scripts/calibration.py --corpus "$PRIVATE_CORPUS" judge \
  --protocol "$PRIVATE_CORPUS/protocol.json" --case invented_case \
  --run "$PRIVATE_CORPUS/run" --scorer mock --pass first \
  --out "$PRIVATE_CORPUS/judgment-first"
python3.11 scripts/calibration.py --corpus "$PRIVATE_CORPUS" score \
  --protocol "$PRIVATE_CORPUS/protocol.json" \
  --run "invented_case=$PRIVATE_CORPUS/run" --out "$PRIVATE_CORPUS/scores"
python3.11 scripts/calibration.py --corpus "$PRIVATE_CORPUS" calibrate \
  --scores "$PRIVATE_CORPUS/scores" --out "$PRIVATE_CORPUS/calibration.json"
python3.11 scripts/calibration.py --corpus "$PRIVATE_CORPUS" authority \
  --protocol "$PRIVATE_CORPUS/protocol.json" --scores "$PRIVATE_CORPUS/scores" \
  --calibration "$PRIVATE_CORPUS/calibration.json" --out "$PRIVATE_CORPUS/authority.json"
python3.11 scripts/calibration.py authority show --corpus "$PRIVATE_CORPUS" \
  --out "$PRIVATE_CORPUS/authority.json" --binding "$PRIVATE_CORPUS/binding.json"
python3.11 scripts/calibration.py --corpus "$PRIVATE_CORPUS" report \
  --scores "$PRIVATE_CORPUS/scores" --out "$PRIVATE_CORPUS/result.md"
```

The example ids are invented. The fixture builder in
`tests/test_m7_calibration.py` shows a complete protocol with dynamic hashes and
synthetic cases for every mode. Synthetic tests establish mechanics only; real
authority requires real held-out outcomes under an owner-prepared corpus.

## Decision record

**A test case can count as test evidence exactly once: under exactly one frozen protocol, through exactly one panel run, and that attempt counts whether it passes or fails.** Everything else about that case, before or after, is development data. Authority is computed from every attempt a protocol ever made, never from a chosen subset.

**The journal is the authority on what has been read; the case file is only a statement of intent.** Whether a case is spent, and by whom, is decided from journal events and content hashes, never from fields in `case.json` that a person or the tool can rewrite. And nothing irreversible is journaled until every check that can be made without reading panel output has passed.

**The counted score is the minimum over other vendors.** Self-judgments stay in the record and never count in v2 consensus.

**A missing seat counts against the panel.** It supplies no vote or concern, can only lower recall, and too few voting vendors makes applicable verdicts fail.

**A grade never confers decision-forecast authority.** Graded outcomes measure fault-finding and focus only.

**Prospective test evidence requires `anchored`.** Journal-only ordering remains development evidence, regardless of timestamps.

## Freeze, amendments and spent cases

The frozen protocol hash is SHA-256 of sorted, compact JSON excluding only
`changelog`. The freeze journal also records the complete file's byte hash and
time, the initial changelog, case/key and document hashes and the eligibility snapshot. All
non-changelog content is immutable, including bars, definitions and roster.
Case content and keys are pinned too; only `split` and `spent_at` may change.

`mark-spent --case ID --reason TEXT` records a timestamp and reason hash and moves
the case to `development`. Once a `spent` event exists, editing the case back to
`test` or clearing its spent timestamp is refused (`spent_test_case` or
`spent_state_reversed`). A non-null timestamp without a `spent` event is also
refused (`spent_without_journal`). Spending records an event whenever none exists
for the case; it never treats the timestamp alone as evidence of a spend.
A test listing for a case with any `run_bound` event is refused
(`case_already_read`). A spent case cannot enter a new test
protocol. A case already frozen as test in any protocol cannot be frozen as test
elsewhere (`case_frozen_elsewhere`, with the other protocol hash), regardless of
that protocol's later results or state. A test case with the same manuscript hash
or any decision-document hash as a read or frozen case under another id is
refused by corpus validation when the case is test in its file or any freeze
snapshot (`duplicate_case_content`, with that id). Freeze also refuses duplicates
within a protocol when either listing is test, regardless of listing order.
These hashes remain in the journal even if a case directory is removed.

For prospective attachments, a later case sharing an attached decision-document
hash with an earlier case is scored as development with reason
`content_read_earlier`; it is not refused and never counts toward test authority.
The earlier case keeps its evidence role.

Before binding, metadata-only checks require an existing run directory and a
regular `plan.json`, refuse symlinks and non-regular entries throughout the tree,
and require every entry to resolve inside the corpus. The actor is resolved
before binding, falling back to the numeric user id if its name is unavailable.
An output equal to or inside the run is refused (`output_inside_run`). These
preflight failures journal nothing, so correcting a path permits a fresh attempt.
The pre-seat `plan.json` and `inputs.json` and invocation lifecycle metadata are
checked before binding. This closes the original preflight constraint conflict;
no report is read until the attempt is bound and sealed.

Before the first panel-output byte read, `run_bound` binds the resolved run directory's
identity (SHA-256 of its absolute UTF-8 path) to the protocol and case. `spent`
records that protocol, run hash, actor and document hashes; a manual spend records
null protocol and run hashes. The first spend is irreversible. Immediately after
binding, `run_sealed` records a SHA-256 over the sorted mapping of relative file
paths to their byte hashes, excluding only the derived root `summary.json`.
Sealing precedes parsing and validation, including when validation fails.
Run symlinks are refused so linked directories cannot hide files from the seal.
Another run directory or changed sealed contents is refused (`run_already_bound`).
An interrupted binding without a seal is refused (`run_binding_incomplete`),
requiring fresh cases and a new protocol rather than a retry with authority.

Scoring retains every case. Eligibility uses the earliest `run_bound` or `spent`
event matching the case id or overlapping the frozen manuscript or decision
document hashes. A frozen test case remains test evidence only when that earliest
event is this protocol's own `run_bound` for this case and run
(`bound_test_attempt`). An earlier read, including a development duplicate under
another id or a read without a `spent` event, makes it development with reason
`content_read_earlier`. Cases frozen as development say `development_at_freeze`.
Pass labels bind to the same run, and scoring replays every `judge_complete`
event for the protocol, refusing mismatched runs instead of filtering them out.
Reads outside this tool must be marked by the operator; the tool cannot observe them.
Hash matching detects byte-identical copies; a re-encoded copy with different
hashes is not detected. Neither limit is closed by these journal checks.

`protocol amend --protocol FILE --entry TEXT` appends a dated explanatory entry
and a journal event, including whether output had already been read. The core
hash remains valid. Rewriting history or adding entries without the command is
refused. A methodological change needs a new protocol and fresh test cases.
The hash-chained `journal.jsonl` is append-only through the CLI, with an exclusive
corpus lock. Journal integrity is checked on every read; it is an audit trail,
not protection against the corpus owner rewriting all private files.

Every event has `event`, `at`, zero-based `sequence`, `previous_sha256` and
`event_sha256` (SHA-256 of canonical JSON without that last field). Event fields:

| Event | Additional fields |
|---|---|
| `freeze` | `protocol_id`, `protocol_sha256`, `protocol_path`, `file_sha256`, `changelog`, `cases` (each: `case_id`, `split`, `case_sha256`, `key_sha256`, `research_mode`, `venue_profile_id`, `manuscript_sha256`, `decision_document_sha256`) |
| `amend` | `protocol_sha256`, `entry` (`at`, `entry`), `after_output` |
| `run_bound` | `protocol_sha256`, `case_id`, `run_sha256`, `run_path`, `manuscript_sha256`, `decision_document_sha256` |
| `spent` | `case_id`, `reason_sha256`, `protocol_sha256` (nullable), `run_sha256` (nullable), `actor`, `manuscript_sha256`, `decision_document_sha256` |
| `run_sealed` | `protocol_sha256`, `case_id`, `run_sha256`, `content_sha256` |
| `judge_start` | `protocol_sha256`, `case_id`, `run_sha256`, `scorer`, `fixture`, `provider`, `argv`, `prompt_sha256`, `pass` |
| `judge_end` | `start_sequence`, `argv`, `prompt_sha256`, `output_sha256`, `exit_status`, `elapsed_seconds`, `status` |
| `judge_complete` | `protocol_sha256`, `case_id`, `run_sha256`, `path`, `sha256`, `start_sequence`, `pass` |
| `score_complete` | `protocol_sha256`, `path`, `sha256` |
| `calibration_complete` | `sha256`, `path` |
| `authority_complete` | `protocol_sha256`, `score_sha256`, `path`, `sha256` |

`decision_document_sha256` maps document ids to hashes. Judgment, score and
calibration `sha256` fields hash canonical JSON; the authority event hashes the
exact bytes written. Score records include the ordered `judge_complete_sha256`
event hashes they cover. No journal event includes manuscript or decision text.

## Measures and pass rules

Counted seats come from `venue_panel.summarize`, restricted to the frozen
`(role, vendor)` roster. Each roster entry needs exactly one valid seat.
The output records counted seats and the summary's exclusions, plus seats omitted
by the protocol roster. The unchanged runner's `validate` rejects failed seats
even when `summarize` can exclude them; calibration therefore refuses those runs.
Its `inspect_run` is the exact validator used by the panel's `validate` CLI.

The runner records instruction, profile and models hashes. Each must equal the
protocol binding, and each seat's manuscript hash must equal the case's. The
existing runner records no report-schema hash: calibration checks the frozen hash
against the actual schema used for validation. It does not assert a historical
schema hash the runner never recorded.

- **Decision measure:** average the counted seats' five probabilities within each
  vendor, then average those vendor distributions equally. Sum outcomes to groups.
  Report probabilities of the realised group and exact realised outcome, including
  the same figures per vendor. Extra seats never add vendor votes.
- **Proper scores:** grouped Brier is `sum_g (p_g - 1[g=observed])^2`, without a
  one-half factor. Logarithmic loss is `-ln(max(1e-15, p_observed))`. Both are
  losses, so lower is better. Compute the same scores for each venue's frozen
  base-rate distribution. Skill is base-rate loss minus panel loss.
- **Ground recall:** for each ground, take the best verified score over counted
  seats: `1` for the same weakness at major/fatal severity, `0.5` for overlap or
  minor severity, `0` for absence. Average those maxima over decisive grounds and
  over all grounds. Also compute each version separately within each vendor.
  Pooling uses the best seat, not an average of vendor recalls.
  Positive quotes must contain at least 20 characters after whitespace
  normalization and occur contiguously within the matched concern's `claim`,
  `where_in_manuscript`, or `what_would_resolve` field. These are all concern
  prose fields in the report schema. Id, category, severity and unrelated report
  text cannot establish a match; quotes cannot span fields or skip words.
- **Focus:** for each seat, count distinct top-three concern ids having at least
  one verified positive match to any ground, divided by three. Report per seat,
  within-vendor means and the equal mean of vendor means.
- **Agreement:** among all seat/ground pairs, the fraction with identical scores
  in every pass. With one pass agreement is null. Any differing seat score makes
  its ground contested. Every pass's recall, focus and verdict remains visible;
  authority requires the relevant bar to pass in every pass.

Every positive judgment must identify its concern and ground and quote both.
The seat quote must occur in a text field of that specific concern in
`report.json`; the ground quote must exactly equal the previously verified key
quote. Fabricated quotes are discarded with `quote_not_found` and score zero.
Ground-quote failures and a full-score assertion on a minor concern also become
zero with explicit reasons. No judgment can create a focus match by quoting an
unrelated concern. Missing or duplicate seat/ground judgments refuse the pass.
Quotes are mechanically verified; semantic equivalence remains a scorer judgment.

The per-case fault bar requires both decisive and all-ground recall minima.
Focus has its own minimum. The forecast bar requires the realised-group
probability minimum and both proper-score skill minima, with **strictly positive**
skill even if a registered minimum is zero. Overall requires all three.

Across cases, use equal case means. Require the minimum case count, the registered
fraction of passing cases and the decisive-recall minimum for fault-finding.
Forecasting requires its passing-case fraction and both mean skill minima, again
strictly positive. Overall additionally requires its passing-case fraction.
Both per-case recall minima and the across-case decisive-recall minimum must be
strictly positive (`recall_bar_not_positive`); the passing-case fraction must be
at least 0.5 (`case_pass_fraction_too_low`). Stricter protocols are permitted.
`authority` repeats these computations separately on frozen test cases within
each mode/venue group. Development cases contribute descriptive scores only and
can never confer gating authority. No additional accepted-case count is invented;
specificity is enforced by the protocol's case selection and proper-score bars.

## Decision recalibration

For each frozen venue group, let `x_i = logit(p_i)` for panel rejection probability,
`y_i` be the realised rejection indicator and `q_i` the venue rejection base rate.
Probabilities passed to the logit are clamped to `[1e-15, 1-1e-15]`.
Fit `sigmoid(a + b*x_i)` by minimizing summed Bernoulli negative log likelihood plus
`lambda/2 * ((a-a0)^2 + (b-1)^2)`, with frozen positive `lambda`.
Choose `a0` by bisection so that `mean(sigmoid(a0+x_i)) = mean(q_i)`.
Thus the penalty pulls slope to one and the mean rejection forecast to the base
rate. The convex objective uses two-dimensional Newton steps with backtracking;
the positive quadratic penalty handles separation and constant forecasts.

Leave one case out at a time, recomputing the prior intercept and fitting only the
remaining cases. Report held-out Brier and log losses for raw panel, recalibrated
panel and base-rate-only forecasts. These use two-category Brier
`2*(p-y)^2`, consistent with grouped scoring. Report the full-data fit separately.
Below `calibration.min_cases` (at least three), emit `insufficient_cases`, raw and
base-rate descriptive losses only, with no fit or recalibrated forecast.

Multiple score directories may pool disjoint cases from frozen protocols with
identical binding, calibration settings and outcome groups. Duplicate case ids
are refused. Output records all source protocol and score hashes. Pooled
calibration does not expand authority scope or turn training cases into test cases.

## Scorers and downstream authority

`contracts/calibration/scorers.json` maps ids to argv templates, providers,
timeouts and a `fixture` flag. `{python}` and `{repo}` are the only substitutions.
Prompt is JSON on stdin; stdout is judgment JSON. The supplied `mock` is offline
and marked `fixture: true`; `claude` is not a fixture. The `claude`
entry uses the panel's exact blind no-tool argv, including strict empty MCP
configuration. It loads user-level host configuration, just as the panel does;
no stronger host isolation is claimed. Routing overrides are refused for the
affected providers. No live scorer is exercised by tests.

The scorer's provider must be permitted for **both** decision documents and
manuscript-derived reports, or `judge` refuses with `provider_not_allowed` before
launch. Each invocation records argv, prompt/output hashes, exit status, elapsed
time and failure/timeout status in the private journal; prompt, raw output,
stderr and verified judgments remain in the corpus. Scoring rechecks the raw
output hashes and repeats quote verification. Score files are themselves
journal-bound; authority refuses modified or unjournaled scores. Loading scores
also requires the protocol at the frozen path to retain the score's protocol
hash (`protocol_changed_since_score`). Authority uses the latest journaled
`score_complete`, checks any supplied score directory against it, and requires
coverage of every protocol `judge_complete` event (`scores_stale`). An older
passing score cannot hide later failing judgments.

Each authority entry distinguishes `decision_on_bars` (the frozen bars' `gating`
or `advisory` result) from `authority` (what is conferred). Evidence rows retain
mock-seat status and every scorer id and fixture flag. Any test row with a mock
seat or fixture scorer forces `authority: advisory`, reason `mock_evidence`,
even when `decision_on_bars: gating`. Historic fixture flags remain effective if
the registry is later edited. There is no override. Fixture tests assert bars,
and cannot establish empirical gating authority.

`advisory` supplies evidence for an owner decision. `gating` is permission for a
consumer to use that specific capability as a necessary gate within its recorded
scope. It does not itself approve a study, expand permissions or alter a gate.
Any consumer of an authority record, including gates when wired, must verify it
against the corpus journal and never trust the file alone. Call
`authority show --corpus DIR --binding FILE` and require `verified: true` plus a
matching scope. The record embeds `journal_previous_sha256`, the hash of the
entry immediately before its `authority_complete` event; that event hashes the
written record. Without a corpus, or when journal, record, scope or score
verification fails, show prints `verified: false` and downgrades every displayed
entry to `authority: advisory`, reason `unverified`, while retaining its stored
`decision_on_bars`. The exit status is nonzero. Unreadable or structurally invalid
records refuse without printing entries.
Identical authority inputs reuse the already-journaled record at its original
position, including when copied to another output path; they do not issue a new
authority event. Verification checks the byte hash and journal anchor, not the
record's current filesystem location.
Different binding hashes downgrade every entry to advisory. Absence of a covered mode/venue group
also means advisory. Recalibration diagnostics may accompany forecast evidence;
only the frozen held-out raw-forecast bar confers forecast authority here.

Generated scores, calibration, authority and Markdown reports are byte-stable for
unchanged evidence. The audit journal and invocation timing intentionally record
actual events and are not byte-stable.

## What version 2 adds, and what it does not claim

Version 2 adds graded outcomes, pending prospective outcomes, consensus judgments
that exclude the report writer's vendor, and incomplete panels. It also binds an
owner-set size and interfaces with sources, keys, analysis, prospective and pilot.
The six new schemas are `calibration_case_v2`, `calibration_key_v2`,
`calibration_protocol_v2`, `calibration_scores_v2`, `panel_authority_v2` and
`calibration_outcome_v1`. No version 1 schema changed. Documents select their own
schema; protocol, case and key versions must agree (`mixed_schema_versions`).
`MEASURE_SETS[1]` preserves the original definitions; `MEASURES` remains its
compatibility alias. Version 2 requires `MEASURE_SETS[2]` verbatim. Changing code
cannot reinterpret a frozen protocol's measures.

The journal remains an audit trail against ordinary mistakes and against choosing
among attempts through this tool. It is not protection against a corpus owner who
rewrites private files or appends events by hand; version 2 adds consumers of events
that other modules write, and inherits that limit for each of them. The consensus
rule removes self-judgment from every counted score; it does not make a scorer's
semantic judgment correct. The missing-seat rule makes an incomplete panel count
against the panel; it does not detect a seat removed before the tool saw the run,
beyond what the panel's own validation detects. The core records the order of
sealing and outcome as other modules journal it; what that order proves to a third
party is stated by lane m7b-prospective, not here.

### Cases, keys and frozen choices (rules 1–3)

A v2 case keeps the mode, venue, round, split, spending state, separate manuscript
and decision provider allowlists, and manuscript path/hash. Each decision document
adds a role matching `^[a-z][a-z_]*$`. Optional `source` holds `source_id`, `item_id`,
`version`, `record_sha256`, nullable integer `draw_position`, and nullable date
`manuscript_public_since`. The core stores that object without interpreting it.

`timing: retrospective` requires a known outcome, decision documents and a key.
An outcome of kind `decision` has one of the five `realised_outcome` values and a
`decision_date`. An outcome of kind `graded` has `grades` and `decision_date`, and
has no realised decision. Each grade dimension has nonempty `terms` and a `level`.
The protocol's `graded.scales` orders levels lowest first; `reduce` is `lowest`.
Every declared dimension must occur in each known case. Unknown terms refuse with
`unknown_grade_term`; a level other than the lowest term refuses with
`grade_level_mismatch`. A grade is never converted to a decision category.

`timing: prospective` keeps `outcome.status: pending` and an empty decision-document
list in case.json permanently. No key may exist at freeze. Its snapshot has
`key_sha256: null` and an empty decision-document map. Later attachments leave
case.json's scientific fields unchanged.

Keys add `preparation.method` (`manual` or `model`) and `preparation.fixture`.
Model preparation additionally requires vendor, backend, family alias, nullable
effort, instruction/prompt/output hashes, attempt (1–3), and registry hash. Its
vendor must agree with the panel backend. Grounds may be empty. `check_key` checks
unique ground ids, document references, exact UTF-8 quote hashes and substrings,
no line breaks, the frozen character bounds, and `max_grounds`. When
`decisive_roles` exists, every ground's flag must equal membership of its document
role (`decisive_flag_mismatch`). `require_decisive` requires a decisive ground
(`no_decisive_grounds`). Without that requirement, no decisive ground makes
fault-finding inapplicable; no grounds makes focus inapplicable too. The core
stores `preparer_rotation`, `max_attempts` and the nullable key-instruction hash
for m7b-keys, without enforcing a preparation process.

Every v2 protocol states one `outcome_kind` and one `timing`, matched by all cases
(`case_kind_mismatch`). `harness_binding.instructions_version` explicitly selects
`v1` or `v2`; `current_binding(profiles, version)` hashes the selected text and
includes the version in its result. Omitting the second argument preserves the
v1 binding's shape and selects the first instruction text. `referee_modeling`
requires v2 instructions. Recorded plan/input versions and instruction, profile
and models hashes must match (`run_binding_mismatch`). Report schema bytes remain
pinned separately. Reviewer instructions, report schema and venue files are unchanged.

The roster adds backend, family alias, nullable effort and a fixture path exactly
when backend is `mock`. Every completed counted seat must match backend, alias,
effort and, for mock seats, its resolved fixture path (`roster_setting_mismatch`).
One valid seat is allowed per roster `(role, vendor)` pair. `roster_rule` sets
`min_vendors_voting`, at least two. Decision protocols require `outcome_groups`,
`base_rates`, `calibration` and all forecast bars; graded protocols refuse them.
`graded` exists exactly for graded protocols; `prospective` exists exactly for
prospective protocols. `prospective` records a nonnegative `order_margin_hours`
and a nonempty anchor list with name, kind, URL, CA path/hash and optional chain
path/hash. The core validates their shape, not external anchors.

`spend` records positive `max_cases`, `max_seat_runs`, `set_by`, UTC `set_at` and
`approval_sha256`. Freeze refuses more cases or case-count times roster-size than
those bounds (`size_exceeds_spend`). The approval hash is stored for m7b-pilot;
the core does not interpret it or enforce launch spending.

Optional `population` records source id and definition, sampling-plan, listing,
draw and selection hashes plus `selection_path`. Freeze requires a
`selection_complete` event with the selection hash, matching bytes at a path
inside the corpus, and equality between selected case ids and protocol test ids
(`selection_mismatch`). `controls.required` may be empty. `analysis` is an opaque
object included in the protocol hash.

### Incomplete panels and consensus (rules 4–5)

Version 1 still requires strict panel validation. Version 2 uses the panel's
non-strict `summarize`: excluded seats contribute no vote or concern. Rows list
missing roster seats with id, role, vendor and recorded status. Run-level errors
and invalid evidence recorded as completed still refuse. Known pre-output
run-level faults refuse before journaling. A completed seat's invalid output is
sealed before refusal, preserving the spent attempt.

Fewer voting vendors than the frozen minimum makes the case unscorable. `judge`
writes `case_unscorable` once and returns status `unscorable`, exit 0, without any
scorer call. Its applicable verdicts fail; applicable recall and focus are zero.
Any unscorable applicable test case prevents forecast authority across cases.
Otherwise probabilities average within completed roster vendors, then equally
across those vendors. Recall uses maxima over completed seats as in v1. Removing
a seat cannot improve recall. Missing seats are never retried by this core.

Freeze pins scorer registry bytes and `SCORER_INSTRUCTION_SHA256`. Every scoring
pass has a label and scorer; providers are derived from `venue_panel.BACKENDS`
when a backend is specified, never from pass labels. Legacy fixture scorers keep
their declared simulated provider. All non-fixture v2 scorers must be
`panel_backend`; an unrestricted non-fixture argv scorer is refused. Providers
must differ across passes and each roster vendor needs the frozen minimum number
of other-vendor judges (`insufficient_cross_vendor_judges`). `judge` requires the
listed label/scorer pair (`pass_not_in_protocol`) and unchanged registry bytes
(`scorers_changed`). `score` requires every listed pass (`missing_pass`).

For each completed seat and ground, the counted score is the minimum verified
score from passes of other vendors. The own-vendor judgment remains evidence and
is never counted. Recall is the best counted score per ground, averaged over
decisive/all grounds, pooled and separately by vendor. A focus concern matches
only when its seat/ground counted score is positive and an other-vendor verified
positive judgment names that concern. Different judges can name different
concerns; their distinct matching top-three ids count, divided by three.

Agreement is the fraction of completed seat/ground pairs for which all
other-vendor scores agree. Any unequal pair makes its ground contested. The
self-judgment diagnostic is the own-vendor verified score minus counted score,
averaged over that vendor's own seat/ground pairs; it is null without own pairs.
Only `consensus` carries verdicts. Per-pass recall, focus, scorer identity, fixture
flag and discarded-judgment reasons remain descriptive evidence.

The exact v2 measure definitions are the five strings in `MEASURE_SETS[2]`:

```json
{
  "decision": "For decision outcomes only: mean within each vendor with a valid roster seat, then equal mean across those vendors; missing seats do not vote.",
  "proper_scores": "For known decision outcomes only: grouped Brier=sum((p_g-1[g=observed])^2); logarithmic=-ln(max(1e-15,p_observed)); skill=base score minus panel score.",
  "ground_recall": "Count each seat-ground score as the minimum verified score from other-vendor passes; best counted score per ground over completed seats, averaged over decisive or all grounds, pooled and per vendor; unscorable recall is zero.",
  "focus": "A top-three concern matches only if its seat-ground counted score is positive and another-vendor pass names that concern positively; per-seat fractions pooled by equal vendor means over completed seats; unscorable focus is zero.",
  "agreement": "Fraction of completed seat-ground pairs whose other-vendor scores are all equal; list contested grounds; self-judgment diagnostic is own-vendor score minus counted score averaged over own seat-ground pairs; verdicts use consensus only."
}
```

### Blind calls and binding (rules 6–7)

These public functions live in `scripts/calibration.py`:

| Signature | Return |
|---|---|
| `blind_call(backend, model_alias, effort, prompt, timeout_seconds, record_dir)` | `(text, metadata)`; failure writes evidence and raises a fixed-code `Refusal` |
| `bind_run(corpus, protocol, case_id, run)` | `(resolved_run_path, run_sha256)`; preflights, binds, spends and seals without needing a key or reading a report |
| `run_content_sha256(run)` | SHA-256 string over canonical sorted relative-file/hash mapping, excluding derived root `summary.json` |
| `scorer_payload(key, reports)` | Exact `{instruction, grounds, reports}` object sent by `judge` |
| `verify_judgments(raw, key, reports)` | `(verified, discarded)` with the unchanged quote verification rules |
| `counted_scores(pass_records, seats, key, min_cross_vendor_judges=1)` | List of `{ground_id, seat_id, score}` using other-vendor minima; pass records are label-to-record mappings |
| `check_key(key, documents, key_rules)` | Validated key, or refusal; documents are `{id: {role, text}}`; `Corpus.case` uses this checker |

`blind_call` is shared with m7b-keys, m7b-analysis and m7b-pilot. It accepts
`claude`, `codex` and `grok`, uses the panel's exact backend argv builders and
invoke functions, and runs in a fresh neutral temporary working directory.
It checks the panel model/effort allowlist, routing overrides and ancestor context
markers. Prompts travel on stdin for Claude/Codex and in the panel's transient
prompt file for Grok; no prompt text is inserted into argv. Grok discovery uses
`prepare_grok`; its init must declare no tools or active MCP connection. Codex
reuses `audit_codex`; any command or other disallowed event fails the call.
No host isolation beyond the panel's labels is claimed.

The private record directory must be inside an owner-only corpus, located by its
`cases/` ancestor. It contains `raw.txt`, `stderr.txt`, extracted `output.txt`,
`meta.json`, and backend-created files such as Codex's last message. Metadata
records backend, vendor, alias, effort, resolved models when supplied (otherwise
an empty list), cost when supplied (otherwise null), argv as journaled (Grok's
prompt-file path elided), applied settings, working-directory path, isolation,
host-configuration label, prompt/output hashes, status, exit status and elapsed
seconds. Failures retain partial raw output and metadata. These files may contain
private text. `judge_start.argv` is empty for a `panel_backend` call because the
neutral directory does not yet exist; `judge_end.argv` is its actual normalized
launch argv. The judgment pins the metadata hash; scoring rechecks raw, extracted
text, metadata and prompt hashes as well as replaying quote verification.
The registry adds `anthropic_blind` (Claude/fable/high), `openai_blind`
(Codex/default/null), and `xai_blind` (Grok/default/xhigh). Legacy entries without
`kind` retain v1 behavior; v2 permits them only as fixtures.

Before reading any run byte, binding requires a `panel_launched` for the protocol
and case (`run_not_launched_by_runner`) and that run must be the first launched
(`run_not_first_launched`). A run bound to another case refuses. Every directory
must be listable/searchable, every file readable, and the case directory writable;
the walker raises on errors. Symlinks and nonregular entries refuse. All inputs
and outputs remain inside the private corpus, and output inside a run refuses.
`score` rejects repeated run directories before processing any case.

The panel's `plan.json` and `inputs.json`, which exist before seats run, are read
before binding to check venue, harness hashes, selected instruction version,
planned manuscript content and vendor permissions. Invocation lifecycle records must
show one start and one end per planned seat and every seat must have metadata;
a run still in progress refuses without spending. Unplanned report paths refuse
without reading their contents. After those checks, `run_bound`, `spent` and
`run_sealed` preserve the existing irreversible attempt rule. Sealing reads output
bytes before parsing or summarizing them. A later byte-identical development copy
cannot de-verify an already-bound test case: duplicate checks ignore other-id
events after that case's first binding; earlier duplicates still refuse. Attached
decision-document duplicates are checked in attachment sequence too.

### Prospective attachment and eligibility (rule 8)

Outcome bytes live at `cases/<id>/outcome.json`, validated by
`calibration_outcome_v1`. Known outcomes require kind, matching decision or grade
fields, decision date, UTC source-publication date/time and decision documents
with roles. Outcomes also record `provenance` (`adapter` or `manual`) and a list of
fetch-record hashes, possibly empty. A `no_decision` outcome requires a reason
and no realised outcome, grade, date or decision document. It needs no key or
judgment. Its development row keeps the completed panel's probabilities.

Only `outcome_attached` and `key_attached` pins make outcome/key files count.
Edited bytes refuse with `attached_outcome_changed` or `attached_key_changed`.
Attached decision documents retain exact hashes and duplicate-content checks.
`judge` requires both attachments before binding/invoking (`outcome_pending`).
Scoring requires every case to have known outcome/key and every listed pass (or
an unscorable record), to have a `no_decision` attachment, or to be listed in the
seal's `not_run`. A not-run case has no bound run, attachment or run mapping and
produces a development row with reason `not_run`. Any pending case refuses the
whole score. Rows keep attachment provenance and `order_evidence`.

A prospective test row must first satisfy the existing bound-test-attempt rule.
It additionally requires exactly one protocol seal listing its manuscript, run
and sealed content hashes; exactly one later outcome attachment with
`order_evidence: anchored`; a following key attachment; and every `judge_start`
after that key. All comparisons use journal sequence, never timestamps. Otherwise
it is development with `seal_missing`, `outcome_not_after_seal` (including
`violated`), `order_not_anchored` for `journal_only`, or
`judged_before_key_attached`. `no_decision` and `not_run` are always development.
The core does not seal, anchor, fetch, attach or assess the external order proof;
m7b-prospective owns those operations and claims.

### Verdicts and authority (rule 9)

Each case's fault-finding, focus and forecast verdict is `pass`, `fail` or
`not_applicable`. Overall passes when at least one component applies and all
applicable ones pass; none applicable yields `not_applicable`. Graded rows have
no decision measure, proper loss or skill, and forecast is inapplicable.
`calibrate` refuses them with `outcome_kind_not_decision`. Cases without a
known realised decision are excluded from recalibration.

Across cases, each capability uses only applicable rows and the frozen
`min_cases`; too few gives `fail` with reason `insufficient_cases`. Graded forecast
remains `not_applicable` across cases. Fault bars keep decisive recall and passing
case fraction; focus uses passing case fraction; forecast additionally requires
positive mean skill above both frozen minima and no unscorable applicable case.
Authority recomputes those bars on test rows within each mode/venue scope, using
consensus only. Development rows remain descriptive evidence.

V2 authority records use `panel_authority_v2`; v1 still writes v1. Graded forecast
entries always say advisory with reason `no_decision_outcome`. Fault-finding bars
may pass independently. If controls are required, fault-finding authority also
requires an `analysis_complete` after the latest `score_complete`, matching the
protocol and canonical score hash. Every matching `analysis_complete` event for
that score must mark every required control `pass`; any failure means
`control_not_passed` for that score, regardless of later passes. A new attempt
requires a score with a different hash; re-issuing an identical score does not
clear a failure. `authority show` rechecks this condition and reads
both schema versions. Mock seats, fixture scorers and fixture keys force advisory
`mock_evidence`, regardless of bars. Required-control and graded-forecast reasons
take precedence when those conditions also hold. Unchanged scores, authority and
Markdown reports are byte-stable; journal events retain actual sequence/timing.

### Journal interfaces

All original event fields in the table above remain. V2 adds the following event
and consumes these six events from other lanes. Their hash fields use file bytes
unless explicitly noted; the core never treats timestamp ordering as sealing proof.

| Event | Direction and additional fields |
|---|---|
| `case_unscorable` | Core writes once: `protocol_sha256`, `case_id`, `run_sha256`, `reason: insufficient_vendors` |
| `panel_launched` | Consumes from pilot: `protocol_sha256`, `case_id`, `run_sha256`, `run_path`, `seat_count`, `plan_sha256`, `harness_code_sha256`; first matching event binds the allowed run identity |
| `selection_complete` | Consumes from sources: `selection_sha256`; sources may include further source/selection provenance, which the core does not interpret |
| `prospective_seal` | Consumes: `protocol_sha256`, `digest`, `cases` (each `case_id`, `manuscript_sha256`, `run_sha256`, `content_sha256`), `not_run` (case ids; `{case_id}` records are also accepted) |
| `outcome_attached` | Consumes: `protocol_sha256`, `case_id`, `outcome_sha256`, `decision_document_sha256` (id-to-hash map), nullable `source_published_at`, `order_evidence` (`anchored`, `journal_only`, `violated`), `seal_sequence`, nullable `anchor_sequence` |
| `key_attached` | Consumes: `protocol_sha256`, `case_id`, `key_sha256` |
| `analysis_complete` | Consumes: `protocol_sha256`, `score_sha256` (canonical JSON hash), `sha256`, `path`, `controls` (name-to-`pass`/`fail` map) |

Pilot also writes `panel_finished`; this core does not consume it or define its
fields. Completion is checked against the panel's own paired lifecycle evidence.
No external event is written by the core on another lane's behalf.

### Rule-to-test index

All tests use invented documents, mock seats, fixture judgments or stubbed child
processes. No test invokes a live model or uses the network. The 48 pre-existing
test methods remain unchanged.

| Rule | Implementation | Added test coverage in `CalibrationV2Test` |
|---|---|---|
| 0 | `validate`, `load_protocol`, `load_protocol_v2`, `MEASURE_SETS` | `test_v2_measures_and_v1_meaning`, mixed-version tests; unchanged `CalibrationTest` |
| 1 | `Corpus.case`, `check_outcome` | case shape/kind tests, pending freeze, all-mode graded/prospective tests |
| 2 | `check_key`, `decision_documents` | `test_key_rules_each_refusal`, empty/no-decisive applicability tests |
| 3 | `load_protocol_v2`, `freeze_v2_checks`, `freeze`, `prepare_run` | protocol cross-field, grade-term, population-selection, spend, roster/version tests |
| 4 | `prepare_run`, `judge`, `measures_v2`, `aggregate_v2` | missing-seat hand calculation, unscorable no-invocation, run-level/completed-evidence refusals |
| 5 | `counted_scores`, `score_v2`, `verdict_v2` | counted minimum/self-bias/distinct focus, contested diagnostics hand calculation, registry/pass/missing-pass tests |
| 6 | `blind_call`, `scorer_payload`, `verify_judgments` | backend builders, actual invokers with child stubs, Codex-command/Grok-tools/routing/context refusals, scorer replay |
| 7 | `launch_check`, `preflight_run`, `run_inputs`, `bind_run`, `run_content_sha256` | launch-order, access, unfinished run, duplicate run mapping, wrong case, raising walker tests |
| 8 | `attached_case`, `prospective_split`, `score_v2` | all six development reasons, all-mode test path, sequence order, pending second case, edited attachments |
| 9 | `verdict_v2`, `aggregate_v2`, `authority`, `authority_show`, `report_v2` | graded authority, controls absent/failed/old, fixture key, byte stability, graded calibrate refusal |
