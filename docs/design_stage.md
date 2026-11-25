# Research-design stage

This stage reviews competing plans before confirmatory work. It supports empirical,
modeling and hybrid programs without generating designs, searching literature or
running probes. A planning agent writes the inputs; the owner chooses and approves
the scientific design. The panel's forecasts and rankings are advisory until the
panel has been validated against real decisions on cases it has not seen.
The forecast is a relative score for comparing these candidates; it has
not been calibrated against real outcomes and is not an acceptance probability.
Panel concerns inform the ranking before its decision forecast.
A high score is not evidence that a claim is true or that confirmation may start.

## Files and sequence

Prepare a design directory **outside any checkout**. Commands refuse to write into
a git worktree; tests use temporary directories. The layout is:

```text
design/
  brief.json
  candidates/<name>.json
  panel/<candidate>/document.txt
  panel/<candidate>/panel-plan.json
  panel/<candidate>/design-inputs.json
  panel/<candidate>/run/...
  ranking.json
  recommendation.json
  decision.md
  dispositions.json  # required when the chosen memo has any fatal concern
  lock.json
  derived/*.lock.md
```

The input contracts are `contracts/schemas/design_brief_v1.json` and
`design_memo_v1.json`; the approval record uses `design_lock_v1.json`. All text
fields must be nonblank. Titles, ids, names, literature keys and venue names must
be single lines without Unicode control characters or line separators. Candidate
ids must be unique path-safe names. The brief
supplies `question` or `topic`, `mode`, `target_venues` (profile basenames),
`constraints` (`data_access`, `compute`, `time`), and the `must_have` and `must_not`
text lists. The latter lists may be empty. Candidates must use the brief's mode and
all target the same venue from its list. See the one-venue decision below.
Substantive compliance with the owner's constraints remains a
panel and owner judgment; the validator checks their presence and structure.

Use the following sequence, replacing the directory and input names:

```bash
python3.11 scripts/design_stage.py validate --design-dir /tmp/design
python3.11 scripts/design_stage.py render --design-dir /tmp/design --candidate candidate_name --out /tmp/reviewer.txt
python3.11 scripts/design_stage.py review --design-dir /tmp/design --plan-template /tmp/panel-template.json
python3.11 scripts/design_stage.py rank --design-dir /tmp/design
# The planning agent now writes /tmp/design/recommendation.json.
# Write dispositions.json for every fatal concern on the chosen memo.
python3.11 scripts/design_stage.py decide --design-dir /tmp/design
# Only after the owner approves this exact decision, chosen memo and dispositions:
python3.11 scripts/design_stage.py lock --design-dir /tmp/design --approved-by 'Owner name'
python3.11 scripts/design_stage.py derive-prereg --design-dir /tmp/design
python3.11 scripts/design_stage.py check --design-dir /tmp/design
```

`validate` and `check` do not write. The script uses the standard library and reuses
the panel's plan validation, alias defaults and pinned-text checks. `review` invokes the existing panel's `run`,
`validate` and `summarize` commands, stopping on failure and retaining failed-run
records. It inherits the template's seats, backends, aliases, timeouts and explicit
provider allowlists, replacing only the venue, document and output location. A
plan template must explicitly state `instructions_version` (`v1` or `v2`); a
missing or invalid version is refused with `plan_template_instructions_version_required`
before any output is written. The design stage supplies no default. The version
and instruction SHA-256 are recorded with the review. A mock fixture path is
resolved relative to the template. Live backends require the
operator's authorization to send the documents and their normal configured CLIs.
The design stage does not choose providers or change routing.

`review --out-dir /tmp/panel-work` runs there and copies the complete records into
`design/panel/<candidate>/`. By default, `review` skips existing records only after
the same input binding, panel validation and summary checks used by `rank` pass.
It reviews missing candidates, so a merged memo added later can receive its own
review without rerunning other candidates. `--candidate candidate_name` selects
one candidate and is repeatable. Explicitly selected existing output directories
are refused unless `--retry-failed` is supplied. With that flag, an existing record
is checked using the same validation as reuse: a passing record is left untouched
and skipped; a failing record is moved before rerunning that candidate. The archive
is a sibling of `panel/`, named `<candidate>-failed-<UTC timestamp>` (including
microseconds and a trailing `Z`). An existing failed external staging copy is also
moved beside its output root. A passing external copy is preserved and requires a
fresh `--out-dir` for the retry. Both move paths must resolve to themselves and any
existing path must be a directory; these checks precede recording intent.
The intended move is durably appended to
`design/retry-moves.jsonl` before renaming, followed by its completion. On the next
`review`, an incomplete move is finished before seats run, or refused with
`retry_move_incomplete` if the paths are ambiguous or need the original `--out-dir`.
It is never silently repeated. The optional `design/journal.md` is checked before
any rename; completed moves are appended there, or printed when it is absent.
For example:

```bash
python3.11 scripts/design_stage.py review --design-dir /tmp/design --plan-template /tmp/panel-template.json --candidate candidate_name --retry-failed
```

If a pending move cannot finish (for example, both paths exist, neither exists, or
a path is unsafe), the operator can clear that exact intent without moving either
path. Copy the resolved source and archive paths from `retry_move_incomplete`
verbatim into `--source` and `--archive`. Replace the quoted placeholders below
with those paths and your design directory:

```bash
python3.11 scripts/design_stage.py clear-retry-intent --design-dir '<design directory>' --source '<resolved source from error>' --archive '<resolved archive from error>' --cleared-by 'Operator name' --reason 'Inspected the archive collision; preserve both paths.'
```

This appends a `cleared` event with the operator's trimmed name and reason to
`retry-moves.jsonl`; it never edits journal history. Names and reasons must be
nonblank single lines. A move that can finish is refused with `retry_move_can_finish`;
repeat `review` with the original `--out-dir` to recover it. After clearing, repair
the failed record or choose a fresh staging directory before retrying it.

Without the flag, stale, invalid and failed records retain the existing refusal.
An unreadable or structurally invalid recorded plan is omitted from comparison;
inspection refuses it with `panel_plan_unreadable` and its path, or
`--retry-failed` archives and reruns it.
For an older saved summary missing instruction-version or profile fields, refresh
only the summary with `python3.11 scripts/venue_panel.py summarize --run-dir <dir>`,
where `<dir>` is `design/panel/<candidate>/run`. No seat needs rerunning for this
summary-format refresh. Then repeat `review` or `rank`.
The rendered document starts with `contracts/design/REVIEW_HEADER.md`, verified
against its SHA-256 in `contracts/design/manifest.json`. The same manifest pins
`contracts/design/FORECAST_NOTE.md`, the fixed interpretation sentence included
in every decision memo and ranking. The rendered document omits the candidate id,
source filenames, host paths, roster and other candidates. Author-supplied prose
must itself be blinded: this renderer does not remove identities or paths embedded
in that prose. The panel's documented user-configuration and isolation limitations
still apply.

## Candidate contents

Every memo requires `id`, `title`, `mode`, `target_venue`, `question`,
`central_claim`, and a `claim_type` chosen from descriptive, associational, causal,
theoretical, computational or counterfactual. It also requires:

- `closest_work`: at least three objects with `literature_key` and `adds_beyond`,
  stating the contribution beyond each work.
- `expected_objection`: `objection` and `why_survives`, naming the strongest
  rejection argument and the design's answer.
- `threats`: nonempty objects with `threat` and `diagnostic`. An untestable threat
  cannot be silently treated as addressed.
- `kill_criteria`: nonempty `condition` and `action` pairs. These define observable
  reasons to stop or pivot before a weak design consumes confirmation evidence.
- `shell_exhibits`: the intended complete list of tables and figures, each with
  `name`, `kind` (`table` or `figure`) and `shows`, containing no results.
- `exploration_requests`: bounded `question` and `budget` probes; an empty list is
  allowed when no probe is needed. This stage records requests without running them.
- `feasibility`: `data`, `compute`, `time` text.
- `confirmation_partition`: an object with `rule` reserving evidence before any
  probe. Modeling and hybrid memos also require `reserved_seeds` and
  `reserved_instances`, expressed as prospective reservation rules. Recording a
  rule does not execute a partition or prove that it was sealed.

For **empirical** work, the `empirical` block requires `estimand`,
`unit_and_sample`, `identification`, `data_sources`, `precision_forecast` and
`confirmatory_hypotheses`. Identification contains `strategy_type`,
`source_of_variation` and nonempty `assumptions`; every assumption has its own
`assumption` and `diagnostic` that can falsify it. Merely listing assumptions hides
whether identification can fail observably. Precision contains `method` and
`needed_precision`: precision must resolve a claim that matters. Hypotheses have
unique `id` values of the form `H1` and a `statement`.

For **modeling** work, the `modeling` block requires `model_summary`,
`planned_propositions` (each with `statement_sketch`, `proof_strategy`,
`target_verification_level`), `benchmarks`, `trivial_baselines`, `instance_design`,
`discrimination_check`, `experiment_grid` and `budget_parity`. Comparators in both
lists contain `name` and `why_strong`. Trivial baselines must be nonempty: boundary
constants and short-sighted choices can outperform an elaborate method when the
instances fail to exercise its mechanism. The discrimination check must therefore
plan a test that strong comparators separate from these baselines above instance
noise **before** any headline comparison. Budget parity must account for tuning,
compute and failures across methods. The validator requires these plans, while the
panel judges whether they can work.

For **hybrid** work, both blocks are mandatory, along with `bridge` containing
`estimate_to_input` objects (`empirical_estimate`, `model_input`) and
`uncertainty_propagation`. The latter states how estimation uncertainty reaches
every counterfactual. Empirical-only memos cannot carry modeling or bridge blocks;
modeling-only memos cannot carry empirical or bridge blocks.

## Exact validation rules

At least three memos are required. Strategy diversity compares:

- Empirical components: `empirical.identification.strategy_type` after case folding
  and collapsing whitespace. At least two distinct strings must occur.
- Modeling components: the pair of sorted, case-folded, whitespace-collapsed
  `modeling.benchmarks[*].name` values and the similarly normalized
  `modeling.instance_design` string. At least two distinct pairs must occur;
  changing comparator rationale alone does not count.
- Hybrid candidates: both comparisons must pass.

This checks that the pool is not entirely the same strategy. It does not establish
scientific materiality or require every pair to differ; the panel and owner must
assess that. Rephrased strategy labels can evade this lexical check.

The numeric-results rule recursively checks every string in `central_claim` and
`shell_exhibits`. It rejects any Unicode digit and these whole English number words
(case insensitive): zero through nineteen; twenty, thirty, forty, fifty, sixty,
seventy, eighty, ninety; hundred, thousand, million, billion; half, double, triple.
Before checking it removes **only** annotations with this exact syntax:

```text
[design sample_size=200]
[design date=2030-01-02]
[design grid_size=4x5]
[design budget=20 hours]
[design seed_count=20]
[design instance_count=40]
```

Allowed keys are exactly those shown. Values start with an ASCII digit, followed
only by digits, `e E + . , : / x X -` or spaces, optionally ending in one of `units`,
`seconds`, `minutes`, `hours`, `days`, `runs`. Bare exhibit numbers also need to be
omitted or expressed without numbers. Numbers elsewhere in the design, including
sample sizes, forecast precision, dates, grids and budgets, are unrestricted by
this rule. This conservative lexical check rejects bare numeric hypotheses and
some ordinary prose; move prospective quantities to the design blocks or use typed
annotations. It cannot detect every paraphrased result or determine whether an
annotation is honest. Panel and owner review remain necessary.

## Ranking and recommendation

### Decision record: ranking rule

Decision, 2026-11-25: one design round is one venue. Panel results under different
venue profiles are not comparable. `validate` refuses mixed candidate venues with
`candidates_target_different_venues`, naming the candidates and venues. `review`
checks this before any seat runs, including venues in earlier records in the same
design directory. A brief may list several `target_venues`: prepare a separate
design directory and round per venue, then let the owner compare the rounds.
The profile comparison at `rank` remains the final check.
Before any seat runs, `review` also compares the new template with earlier recorded
plans on instruction version and hash, venue profile hash, and the same roster
fields listed below, using sorted provider allowlists and defaulted model aliases.
Differences use the ranking refusal names and identify the candidates. A changed
instruction set, profile or roster requires a separate design round.

The original specification ranked candidates by forecast first. On 2026-11-24,
the owner changed the order after the venue panel was tested against real editorial
decisions on cases it had not been developed on. In that test, the panel's list of
concerns recalled the decisive grounds on some cases and missed half of them on
another, and its decision probability failed the bar fixed in advance. The test
therefore did not lift advisory status: panel output remains advisory. The ranking
puts fatal concerns first and uses the forecast only as a relative score among the
candidates of one design round. This rule will be revisited when a
decision-calibration component has passed on unseen cases.

`rank` reruns panel validation and recomputes the summary on a temporary copy. It
rejects missing, failed, invalid or stale records and verifies that every seat saw
the exact rendered memo. Brief or memo edits require a fresh review. All candidates,
including later merges, must have the same panel roster: seat id, role, backend,
vendor, model alias and provider allowlist. Seat order and allowlist order do not
matter. A mismatch refuses ranking with `panel_roster_mismatch`, the candidate
names and the first differing roster field. All candidates must also share the
instruction version, instruction SHA-256 and venue profile SHA-256. Differences
refuse ranking with `panel_instructions_mismatch` or `panel_profile_mismatch`,
naming the candidates. Saved summaries must match these recomputed values too.
The three values are recorded in `ranking.json` and the decision memo's panel
section. Ranking uses:

1. Fewer fatal concerns: count per seat, take the median within each vendor,
   then sum the vendor medians. Even-sized seat sets use the mean of the middle
   counts, so half counts are possible. Each vendor contributes once.
2. Higher relative first-round non-rejection score: the sum of major revision,
   minor revision and accept, with one vote per vendor. Panel summaries first
   average seats within vendor. The design stage converts each vendor's combined
   score to integer basis points, then averages those integers equally across
   vendors and rounds again. Conversion uses decimal arithmetic on the summary's
   textual numbers and rounds half up to the nearest basis point before comparison.
3. Fewer major concerns, using the same vendor-median rule; then candidate id.

`ranking.json` stores the integer combined score, each vendor's quantised combined
and outcome scores, and the quantised panel outcome scores. No raw float is a sort
key. `decision.md` shows the same combined integer basis-point score. These are
relative scores among the supplied candidates, not calibrated probabilities of
acceptance. A candidate with a better forecast and a positive vendor-median fatal
count (summed over vendors) ranks below one with a zero count. Every fatal concern
from any seat is still listed in full in the decision memo before any forecast
figure. One fatal concern from one of three seats of a vendor contributes zero to
that vendor's median; it still appears in the memo.

Top concerns group identical case-folded, whitespace-collapsed claims across
seats. Groups sort by worst severity, descending distinct-seat frequency,
descending nominations in seat top-three lists, then claim text. The first three
are retained. Expected-objection matching is explicitly **heuristic**: compare
lowercase alphabetic tokens of at least five characters, removing the generic
stopwords listed in `tokens()` in the script. A match requires at least two shared
distinct tokens and intersection divided by the smaller token-set size of at least
0.25. Only the objection text is compared, not its proposed answer.

The planning agent supplies this recommendation shape:

```json
{
  "chosen_candidate": "candidate_name",
  "reasons": ["Why this design should be selected"],
  "would_change_choice": ["What contrary evidence would change the choice"]
}
```

For a named merge, replace `chosen_candidate` with:

```json
{"merge": {"name": "Merged design", "candidate_id": "merged_candidate", "source_candidates": ["source_a", "source_b"]}}
```

The resulting merged memo must itself exist among the candidates and have a valid
panel review; naming a merge does not authorize locking unreviewed science.
`decide` refuses a missing recommendation and creates a compact decision memo with
the question, ranking, relative scores, fatal concerns, kill criteria,
recommendation and three owner checks. Each candidate's fatal concerns are listed
in full, including seat, role, vendor and proposed resolution, before any forecast
figure. Interpolated prose uses indented block quotes; Markdown heading, table,
rule and other markup characters are escaped so supplied text cannot add sections.
It presents the records without choosing on the owner's behalf.
Its physical page count depends on the supplied prose and candidate count.

## Approval, locks and preregistration

### Decision record: owner approval

The owner approves what the owner was shown. The owner approves the specific chosen
memo, decision, every fatal-concern disposition, confirmation reservation and
initial preregistration content. This stage does not generate a program graph or
change the existing supervisor or scientific-contract approval machinery. The
approver argument records an asserted approval; it is not an authentication system.
Before approval the owner checks the contribution and panel disagreements;
feasibility, diagnostics, comparators and stopping rules; and the chosen design's
confirmation reservation and derived scientific content.

`lock` verifies ranking provenance and that the decision still matches the current
recommendation. Every concern that any seat rated fatal on the chosen memo requires
an entry in `design/dispositions.json`, using `design_dispositions_v1.json`, before
`decide` renders the decision for approval:

```json
{
  "schema_version": "research_swarm.design_dispositions.v1",
  "chosen_candidate": "candidate_name",
  "dispositions": [
    {
      "seat_id": "editor_a",
      "concern_id": "C1",
      "concern_sha256": "<sha256 of the exact UTF-8 claim text in report.json>",
      "disposition": "addressed_in_memo",
      "memo_section": "threats"
    }
  ]
}
```

The other dispositions are `rebutted` with a nonblank `argument`, or `accepted_risk`
with a nonblank `reason` and `accepted_by`. The hash uses the concern's `claim`
string exactly, without whitespace normalization. Each seat/id pair needs its own
entry even when seats repeat a concern or its vendor median is zero. Missing,
duplicate, stale or unsigned entries refuse with `fatal_concern_without_disposition`.
`memo_section` must match a top-level key in the chosen JSON memo or a Markdown
heading in one of its text fields. Seat ids, concern ids, section references and
signer names must be single lines without control characters or line separators.
At `lock`, every `accepted_by`, after trimming, must equal the trimmed
`--approved-by` name: only the person approving the lock can accept its risks.
The section reference, rebuttal and risk acceptance are assertions for owner
review, not an automated judgment of scientific adequacy. Editing a memo requires
another panel review. A chosen memo with no fatal concerns needs no file.

`decide` includes a chosen-memo dispositions section with every fatal concern's
full claim, seat and concern id, disposition kind, memo section or rebuttal argument,
and risk reason and signer where supplied. Free text is escaped and indented under
its label, so multiline arguments and reasons cannot forge decision headings.
The section also records the exact-byte dispositions-file hash. Any change to
that file after `decide`, including whitespace, makes `lock` refuse the stale
decision. Rerun `decide` and obtain approval for the revised decision and dispositions.

The lock records the file's hash in `dispositions_sha256` and in its file inventory
when present; `check` verifies both the hash and fatal-concern coverage again.
It records exact-byte SHA-256 hashes of the brief, every candidate,
every panel file (including raw records), ranking, recommendation and decision,
along with the chosen id, approver, UTC timestamp and mock/live flags. An existing
lock is never overwritten by selection commands. Hashes bind content against
accidental drift; they do not authenticate an adversarially rewritten lock.

`derive-prereg` verifies the lock and produces draft files only under `derived/`:

- Empirical: `data_construction.lock.md` (phase `2a`) and
  `analysis_plan.lock.md` (phase `2b`), preserving hypotheses, estimand,
  identification with diagnostics, and the confirmation rule.
- Modeling: `experiment_design.lock.md` (phase `lock_a`), preserving propositions,
  grid, all benchmarks and trivial baselines, instance design, discrimination
  check, parity and reserved seeds/instances.
- Hybrid: all three, carrying the bridge and uncertainty propagation into each.

These use the existing scalar frontmatter with `status: draft`, null approval
fields and `lock_version: 0`. Data clauses use `###` headings and analysis
hypotheses use `- H1: ...` lines. Every draft also carries the central claim,
threat diagnostics and kill criteria. All design-derived content is enclosed in
exactly one region, from `<!-- BEGIN DESIGN-DERIVED -->` through
`<!-- END DESIGN-DERIVED -->`. Outside that region, the analysis draft includes
exactly one fenced JSON `statistical_reporting` object with the kernel-required
fields: `vce`, `regime_breaks` (`method`, `series`, `max_breaks`, `min_segment`) and
`specification_curve` (`construction_variants.keying`,
`construction_variants.missingness`, `analysis_variants`, `survival_threshold`).
Nulls and empty lists are explicit operator-completion placeholders. The experiment
draft includes bindings for `contracts/model_spec.md` and
`contracts/experiments/pending.json`, each with `sha256: pending`. The operator
selects the actual experiment file and computes both hashes before activation.

Derived full-file and exact body hashes are added to the design lock; derivation
is deterministic and may be repeated unchanged. The body is every UTF-8 byte
after the closing frontmatter delimiter, including the leading blank line. Compose
an active preregistration lock by copying the draft and changing only these named
body slots:

- Phase `2a`: none; the entire body must remain byte-exact.
- Phase `2b`: only the contents of the single `statistical_reporting` JSON fence.
  The completed object must have exactly the placeholder's keys at every nesting
  level where the placeholder defines keys, including the outer object. Duplicate
  keys are refused. Everything outside the fence contents remains byte-exact.
- Phase `lock_a`: only the experiment-specification path and the two SHA-256
  values. The path must be nonblank and relative, with no whitespace, backslash,
  `..` component or leading `~` (including after `./` prefixes), matching the
  kernel's binding-path checks. After normalization there must be exactly one
  experiment binding under `contracts/experiments/` ending in `.json` or `.yaml`,
  and no duplicate binding (including the fixed `contracts/model_spec.md` path);
  this includes bindings parsed from memo text anywhere in the body.
  Each hash must be 64 lowercase hexadecimal
  characters. `pending` hashes
  fail equality. Everything else, including the model-specification path, remains
  byte-exact. Decision, 2026-11-24: the original specification asked the helper to
  accept the untouched derived body in every mode. The owner narrowed that for
  `lock_a`: a body whose hashes are still `pending` cannot be activated, so it is
  not reported as matching the approved design.

Appending hypotheses, data clauses or operator notes fails equality. Approval,
frontmatter activation and all existing kernel checks still apply. No files under
`docs/prereg/` are changed. This stage cannot invent later artifact hashes or
activate existing preregistration locks.

`check` is offline and requires a non-mock lock, an exact inventory and matching
hashes, valid memos and any recorded drafts consistent with the chosen memo. A lock
may be checked before drafts are derived. The function
`prereg_body_matches(design_dir, body, phase=None)` checks whole-body equality with
only the named completion slots above, plus design-lock integrity. Even whitespace
changes outside a slot fail. `prereg_body_difference` returns `None` on equality or
a diagnostic naming a malformed slot, or the first differing byte outside a slot
with nearby expected and actual text, for each compared phase. Supply a phase to bind
either helper to a particular preregistration lock. Equality is a content test and can
be used for offline mock rehearsals; it does not replace `check` or grant approval.
No supervisor or quality gate is wired to these helpers in this change.

Mock panel records require `rank --allow-mock` and `lock --allow-mock`. Rankings,
decisions and locks carry their mock status. Derived drafts can be exercised with
mock records, but **a mock design lock always fails `check`**.

## Offline tests

```bash
PYTHONDONTWRITEBYTECODE=1 python3.11 -m unittest discover -s tests -p 'test_m9_design_stage.py'
```

Fixtures contain invented questions in each mode. Panel integration uses the real
panel subprocess with its mock backend. Non-mock lock/check branches use a local
CLI test double in a temporary directory, without any real provider call; those
records are test-only and supply no live panel evidence. Completed-draft tests
import the existing kernel parsers: `_active_statistical_config` and its JSON-fence
pattern, `_lock_bindings` and `_verify_lock_bindings`, plus the preregistration
frontmatter parser. The tests complete the named slots, confirm the bodies parse,
and verify that edits elsewhere, including appended hypotheses and clauses, fail
equality in every phase.
