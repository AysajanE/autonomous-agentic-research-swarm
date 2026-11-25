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

Before binding, metadata-only checks require an existing run directory and a
regular `plan.json`, refuse symlinks and non-regular entries throughout the tree,
and require every entry to resolve inside the corpus. The actor is resolved
before binding, falling back to the numeric user id if its name is unavailable.
An output equal to or inside the run is refused (`output_inside_run`). These
preflight failures journal nothing, so correcting a path permits a fresh attempt.
Exact seat-directory names are only available by parsing the run's `plan.json`;
under the no-run-file-read preflight constraint, that validation still occurs
after binding. This constraint conflict remains for the owner to resolve.

Before the first run-byte read, `run_bound` binds the resolved run directory's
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
