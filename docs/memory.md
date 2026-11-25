# Memory cards

A card turns a recorded experience into an explicit check for later work. The store
accepts empirical, modeling and hybrid projects without project-specific rules.
Cards are **context, never evidence**: they may inform a design, plan or review,
but nothing retrieved from memory may support a claim in a paper. Memory is a
context edge, not an evidentiary edge. Mock observations retain their mock label.

Each card has a title, summary, origin project and mode, writing date, event date
(or null), tags, applicable modes and stages, at least one source, and at least one
check. A check names a stage and contains one imperative sentence describing what
the later project must look for. Source entries bind a path, SHA-256, locator,
record type and evidence origin. A source makes the lesson traceable; a check makes
the lesson actionable. A source is not converted into scientific evidence by
appearing on a card. Unrecorded post-mortem details are written `not_recorded`,
never inferred as facts.

The four kinds have these required text fields:

| Kind | Required kind block |
| --- | --- |
| `method` | method, use_when, do_not_use_when, failure_modes, diagnostics |
| `data_source` | source_label, access, coverage, known_defects, validation_checks |
| `referee_objection` | category, severity_seen, objection, trigger, what_would_resolve |
| `defect_postmortem` | symptom, root_cause, detected_by, stage_introduced, stage_should_catch, fix |

All kind-block text fields are nonempty strings. The two post-mortem stage fields
accept a stage or `not_recorded`; symptom cannot be `not_recorded`. Dates
`recorded_on`, `event_on` and `reviewed_on` are calendar dates, `YYYY-MM-DD`.
Operational timestamps are UTC seconds, `YYYY-MM-DDTHH:MM:SSZ`.

## Private home and immutable storage

Create a private directory outside all repositories, then pass `--home <dir>` or
set `SWARM_PORTFOLIO_HOME`. The caller must create it: there is no default and the
command never creates a missing home. Symlinks in the home path are resolved;
a `.git` entry in the resolved home or any ancestor refuses access. The home may
grant no group or other permissions. Internal directories have mode 0700, files
0600; internal symlinks are refused for store writes.

All persistent state is under `<home>/memory/`: cards, candidates, retrievals,
facts and `journal.jsonl`. Files are created exclusively. Existing records are
never edited or deleted. Repeating an identical harvest or retrieval reuses the
identical immutable file. Journal entries have sorted keys and are appended,
flushed and fsynced. Retiring appends a record and leaves the card file intact.
The journal records an add's working directory so relative card source paths keep
their meaning when commands run from another directory. Absolute paths are easier
to inspect. Review record paths are resolved against the add command's directory.

Every command verifies `contracts/memory/manifest.json` before using the store.
It pins the provider map, ranking policy, stopwords and retrieval header. Any
changed pinned file produces `manifest_mismatch:<file>`. Contracts are not
silently refreshed. Every command accepts `--as-of`, before or after the command;
tests always specify it. Historical reads use add and retirement journal times.
A card retired at time T is absent at and after T and visible before T, provided
it had already been added. A source check observes the filesystem now, even when
the requested journal view is historical.

## Candidates and distillation

`harvest` creates candidates, never cards and never standing instructions.
A human or an authorised distiller writes a general card from a candidate; this
module does not call a model or decide whether the wording is a good lesson.
`authored_by` identifies the wording's role and family; `distilled_by_family`
records the distiller. The optional `candidate_id` and
`add --from-candidate` link distillation. If both are present they must agree.

```bash
python3.11 scripts/memory.py --home "$SWARM_PORTFOLIO_HOME" harvest \
  --source panel-run --run-dir /private/tmp/panel-example \
  --project earlier_alpha --category empirical --as-of 2026-01-03T00:00:00Z
python3.11 scripts/memory.py --home "$SWARM_PORTFOLIO_HOME" add \
  --card /private/tmp/card.json --from-candidate mcan-0123456789abcdef \
  --as-of 2026-01-03T00:00:00Z
```

Panel harvesting reads `plan.json` and `<seat>/report.json` and `meta.json`.
Only completed, validated seats with matching report hashes contribute. Fatal
and major concerns are grouped by category, retaining each concern's wording,
locator and report hash, the vendors and the highest severity. Every skipped seat
is named. The candidate's allowlist is the intersection over only the seats whose
concerns contribute to that category. A skipped seat contributes neither concerns
nor providers; seats with different mock/live backend labels in plan and metadata
are skipped as `panel_backend_mismatch`. A contributing mock seat labels the entire
candidate and its sources `mock_fixture`; otherwise the label is `simulated_panel`.
The run is confidential, even if it contains only synthetic fixture text.

Rival harvesting requires explicit `--confidential-source true|false` and
`--providers-allowed` (comma-separated or space-separated; empty is permitted).
It finds the ancestor with `contracts/project.yaml`, matching the adversary's
project-root rule. Output paths must be project-relative POSIX paths without
traversal or symlink escape. A supported tested rival becomes a defect candidate;
an undecidable tested rival becomes a method candidate retaining the deciding
experiment as diagnostics. Both cite the registry and the hash-checked output,
with `executed_test` origin. Other classifications and unavailable or changed
outputs are named as skipped. This checks the required output binding; it does
not rerun adversary tests or certify the entire rival journal.

`add` checks the schema, content-derived id, source existence and hashes, line
ranges, check stages and provider names. `lines=a-b` uses inclusive, one-based
lines. A `panel_report` source always needs a candidate link. Without a link, a
source sharing a candidate source's hash or resolved path is refused with
`candidate_link_required`, even if its record type or origin was changed.
With a candidate, every source must be one of the candidate's exact source
entries and the card cannot widen its provider allowlist or remove confidentiality.
The id is `mc-` plus the first sixteen hexadecimal characters of the SHA-256 of
canonical JSON without `card_id`: sorted keys, UTF-8, no extra whitespace, no ASCII
escaping. Stored JSON adds one terminal newline, which is included in file hashes.
Adding the same journaled id twice is refused. If an identical card file exists
without its `card_added` line, `add` appends that line and reports
`recovered_orphan`; different bytes remain refused. Templates under the synthetic fixtures use
`@ROOT@` and `@CONTENT_ID@`; tests substitute temporary absolute paths and calculate
the content id before adding them.

## Standing cards and retirement

A standing card carries `standing_reason` and a `standing_review` with an `agree`
verdict from a family different from both `authored_by.family` and
`distilled_by_family`. Its JSON review record must name `review_subject_sha256`,
`reviewed_by_family` and `verdict: "agree"`, and must exist and match its SHA-256.
The family and verdict must match the card's review reference. Missing or changed
supplied records and same-family reviews are refused. The difference is between
family aliases, not providers.
A requested standing card without a review is stored with `standing: false`, a
recomputed id and the warning `standing_requires_cross_family_review`.
The `card_added` line records the resolved review path and hash. `verify` and
retrieval re-hash that path and recompute the review subject hash; a missing,
changed, invalid, unrecorded or mismatched review withholds the
standing card (including from ranked selection), with a recorded reason. `verify`
reports `standing_review_state` and returns nonzero when it is not `verified`.

Standing cards reach every matching design and plan regardless of query score.
They remain subject to mode, stage, provider, source and mock restrictions, and
the standing cap. Cards can be retired by the owner without review:

```bash
python3.11 scripts/memory.py retire --home "$SWARM_PORTFOLIO_HOME" \
  --card mc-0123456789abcdef --reason 'Superseded check.' --by owner \
  --as-of 2026-01-05T00:00:00Z
```

## Decision record

1. Candidate exposure narrows to the intersection of the provider allowlists of
   contributing seats. Skipped seats and seats without a contributing concern in
   that category do not affect it. An empty intersection permits no provider.
2. A standing review binds to card content, never to its id. The review subject
   hash is SHA-256 of the card's canonical JSON after removing exactly the
   top-level fields `card_id` and `standing_review`. The entire `standing_review`
   object is excluded: `reviewed_by_family`, `verdict`, `record_path`,
   `record_sha256` and `reviewed_on`. No other schema field is derived from the id
   or review reference, so no other field is excluded. In particular, `standing`,
   `standing_reason`, authorship, sources, checks and all content remain included.
   The chain is content → subject hash → review → card with review reference → id.
   The card id retains its definition above, including the review reference.
   The review record requires a full-match, 64-character lowercase hexadecimal
   `review_subject_sha256`, `reviewed_by_family` and `verdict`; it has no card id.
   The reviewer must differ from both author and distiller. `add` refuses a
   different subject with `standing_review_subject_mismatch`. `verify` and
   `retrieve` recompute it from stored content as well as re-hashing the review
   file. A subject mismatch is reported and the card is withheld from both
   standing and ranked selection, including when its stored content was edited.

Prepare a schema-valid draft with `standing: true` and `standing_reason`, then
compute the review subject without writing any store content:

```bash
python3.11 scripts/memory.py subject-hash --home "$SWARM_PORTFOLIO_HOME" \
  --card draft.json
```

This prints only the hash and validates the draft against the card schema first.
The draft needs a syntactically valid `card_id`; a placeholder is sufficient for
this command. Key order, whitespace, that id and changes solely to the review
reference do not affect the subject hash. Give the reviewing family the draft
and hash, write its JSON review record, attach the reference, then compute the
final card id before `add`. Existing home and manifest checks still apply;
`subject-hash` creates no directories, files or journal entries.

## Exact lexical ranking

Resolve the caller's family through the pinned map: `fable`, `opus`, `sonnet`
map to `anthropic`; `codex` to `openai`; `grok` to `xai`. Unknown families and
roles are refused. Confidential cards cannot use `["any"]`; an empty allowlist
allows no model. This is caller-declared provider routing, recorded explicitly
as `provider_source: "caller_declared"`, not an attestation of a live binding.
No command widens an allowlist.

An eligible card is active at `--as-of`, applies to the stage and selected kind,
matches the mode, is not from an excluded project, and passes provider and mock
rules. A hybrid query matches every listed mode; other queries match only their
own mode. Provider and mock exclusions are recorded by id and reason in
`withheld`, without putting the card in the block. When both apply there are two
withholding entries. Candidates never enter this population.

Normalize with NFKC, then casefold. Split on every non-alphanumeric character,
remove tokens shorter than three characters and pinned stopwords, and use a set.
There is no stemming. For JSON query files only string **values**, recursively,
contribute; keys and numbers do not. JSON is detected by content, regardless of
filename; invalid files with a `.json` suffix are refused. Other query files are
UTF-8 text. `--terms`
accepts literal text arguments and applies the same tokenization.

Index tags (weight 3), title (3), the text of all checks (2), summary (1), and the
kind's primary text (2): objection, symptom, method or source_label. For each term
use the highest field weight containing it, never the sum of field weights.
Equal-weight field attribution uses the lexically first field name. Let N be the
eligible population and df(t) the number of eligible cards containing t:

```
idf(t) = ln(1 + N / df(t))
score(card) = round(sum(weight(card,t) * idf(t) for matched query terms), 6)
```

Contributions are summed in sorted query-term order with full-precision idf;
only the final score is rounded using Python's `round`. Source-changed cards
remain in this initial population for scoring, then are withheld during selection.
Standing cards come first, newest `recorded_on` then smallest `card_id`, up to
`standing_limit` (default 5). Ranked cards follow, positive score only, score
descending, date descending, id ascending, up to `limit` (default 8), skipping
already selected cards. The ranked limit is additional to the standing limit.
A changed source excludes the selected candidate and the next card fills its
slot. A missing source keeps the card and labels it `source_missing` in both
record and block. No match yields an explicit consultation-with-no-match block.

A hand-checkable example: three eligible cards, a query `amber`, and exactly two
cards containing that term. Card A has it in tags and title (weight 3), Card B
only in summary (weight 1), Card C nowhere. N=3, df=2, so
`idf=ln(2.5)=0.9162907318741551`. Scores are A **2.748872**, B **0.916291**,
C **0.000000**. A precedes B; C is absent. A standing C would precede A and B
despite its zero score, provided its standing review and all eligibility rules pass.

## Retrieval, pointers and actual use

```bash
python3.11 scripts/memory.py retrieve --home "$SWARM_PORTFOLIO_HOME" \
  --stage design --mode hybrid --project later_alpha --role principal \
  --family codex --query-file /private/tmp/design.json --allow-mock \
  --out-pointer /private/tmp/retrieval.pointer.json --as-of 2026-01-03T00:00:00Z
```

The private retrieval record holds the consumer including query mode, consumer
project, query hash and
sorted terms, card and eligible counts, journal hash, ranking limits and contract
hashes, selected ids and file hashes, source entries, rank, score and every matched
term's field, weight and idf. It also holds withholding reasons, `contains_mock`,
the exact rendered block and its SHA-256, and `status: "prepared"`. Its id derives
from its canonical content without `retrieval_id`. Identical inputs, journal,
contracts, cards, source state and `--as-of` produce byte-identical retrievals.
The record is immutable. Its source entries preserve paths and hashes even when
sources later disappear.

The pointer is the only file this module may write inside a repository. It has
exactly `retrieval_id`, `record_sha256`, `block_sha256`, `selected_card_ids`,
`selected_count` and `withheld_count`; it contains no titles, terms or lesson text.
The command prints that same pointer. It does not print the private block.
Callers with access to the private home read `rendered_text` from the record.
Every rendered block opens with this pinned header:

> These are lessons recorded from earlier projects. Each names its origin and date. They are context for deciding what to check, not evidence. Nothing in them may be cited in support of a claim.

Each card then names kind, title, origin project, date, source category, evidence
origin, source state, checks for the requested stage and its kind block.
Single-line fields reject controls, including newline, carriage return and tab.
Kind text can contain line feeds; continuation lines render with four spaces of
indentation. Text cannot begin a line with `[mc-` or a renderer label such as
`Origin:`, `Check (` or a kind-field label. Retrieval also checks stored card text,
withholding invalid hand-installed cards as `card_control_character`,
`card_reserved_line` or `schema_violation`. One-sentence checks reject a sentence
terminator followed by whitespace and a capital letter; decimals and abbreviations
with lowercase continuations are accepted.
`confirm-use --retrieval <id> --prompt-file <file>` appends `retrieval_used` only
when the complete block occurs verbatim in the prompt bytes. It records the
prompt hash and never copies the prompt. This proves prompt inclusion, not live
model invocation. Until this record exists the retrieval is prepared, not shown.
`show` projects prepared/used from the journal and prints the ranking table;
`show --verify` also checks selected file hashes and reconstructs the block from
the cards and pinned header. A retired card can still be inspected in an earlier
retrieval. `verify` appends source checks for cards, and returns nonzero for changed
or missing sources.

`list` supports kind and active/retired/candidate filters and JSON output.
Candidate listing shows candidates neither linked to an added card nor dismissed.
Candidate ids omit the harvest timestamp, so re-harvesting identical content at
another date returns the existing id and preserves its original timestamp.
`dismiss-candidate --candidate <id> --reason <text> --by <actor>` appends
`candidate_dismissed`; neither candidate listing nor the pending count in facts
includes it at or after that time. Files remain intact, and re-harvesting does not
undo dismissal.
`facts --project <id>` creates an immutable snapshot under
`memory/facts/<id>/<YYYYMMDDTHHMMSSZ>.json` with one `memory_cards` fact: active
counts by kind, retired count, undistilled candidate count and source hashes.
Use distinct `--as-of` seconds for distinct snapshots; a timestamp collision is
refused rather than overwriting an existing fact file.

## Boundaries

This module does not distil text, invoke models, wire prompts, infer a live family
binding, grant authority, attest quality, certify source truth or provide an
evidence gate. It does not store real source documents or prompts, resurrect
missing sources, add embeddings or services, perform network access, or retire
cards automatically. Source and review hashes establish byte identity, not the
truth of a lesson or the independence of its author. The owner and later call
sites remain responsible for authorising distillation and actual model exposure.
