# Independent result reconstruction

A specification asks another vendor to rebuild registered quantities from frozen
inputs and written definitions. The kernel compares the reconstruction with
published values only after the reconstruction has finished. This module contains
no estimator, scientific inclusion rule, or automatic choice of claims.

R1 rebuilds quantities from frozen run outputs or processed data. R2 starts from
raw data and uses an independent pipeline. R3 uses an independent implementation
of an estimator, solver, or simulator on shared inputs. The spec declares the
level; this module does not certify that a pipeline actually meets that level.
The policy in `world_class_swarm_plan_2026-11-24.md`, section 5.3, calls for R2 for
headline claims where raw data exist and R3 on a sampled subset for computational
claims. Claim selection and enforcement belong to later gates.

## Writing a specification

Use `contracts/schemas/reconstruction_spec_v1.json`. Paths resolve relative to the
specification's directory, including the mock fixture directory. An input has a
path, its SHA-256, and exactly one role: `frozen_output`, `raw_data`,
`protocol_text`, `model_text`, or `instance`. Include all written definitions the
reconstructor needs. Inputs must be files, not directories. Do not include the
manuscript, claims ledger, spec, or a results registry containing the answers.

Each quantity declares an id, definition in words, unit, tolerance, headline
boolean (at least one quantity must be headline), optional claim id, and `paper_value` pointer. A pointer has `path` to a
JSON file and `key`: either a literal top-level key or an RFC 6901 JSON Pointer,
such as `/values/quantity_id`. The selected entry is a finite number or an object
with numeric `value` and optional `display`. A display must begin with its numeric
literal and may end with a unit. Existing paper-value registries can be addressed
directly. Without `display`, the numeric JSON literal supplies the precision.

```json
{
  "id": "quantity_id",
  "definition": "Average the recorded measurements with equal weight per row.",
  "unit": "units",
  "tolerance": {"abs": 0.000001, "rel": 0},
  "headline": true,
  "paper_value": {"path": "published.json", "key": "/values/quantity_id"}
}
```

Tolerance `exact` requires numeric equality. Otherwise agreement means
`abs(rebuilt - published) <= max(abs_tolerance, rel_tolerance * abs(published))`.
Both tolerance components are nonnegative and mandatory. Tolerance applies to
point estimates; interval endpoints and their methods are retained for review,
not silently compared to the point estimate.

`author_vendor` is `openai` or `anthropic`. `reconstructor` declares `backend`:
`codex`, `claude`, or `mock`. Live vendors are derived from the backend and cannot
be supplied by the spec. Claude additionally requires `model_alias`, an
unversioned family alias such as `sonnet`; Codex receives no model or effort
flag. Mock additionally requires a `vendor` representing its simulated vendor
and a `fixture` directory containing RESULTS.json, REPORT.md, and any rerunnable
Python scripts. Mock is always marked ineligible. The `run --backend` argument
must equal the spec backend; it cannot override vendor separation. Provider
routing environment overrides are refused rather than silently changing vendor.

## Preparing and running

```sh
python3.11 scripts/reconstruct.py prepare --spec /absolute/repo/spec.json --root /absolute/repo
python3.11 scripts/reconstruct.py run --workspace /temporary/path --backend codex
python3.11 scripts/reconstruct.py compare --workspace /temporary/path
python3.11 scripts/reconstruct.py check --record /temporary/evidence/record.json --root /absolute/repo
```

Preparation prints the workspace path. It creates neutral random temporary names.
Only the declared input bytes, renamed to `input_001` names preserving their
extensions, and BRIEF.md go inside. If the workspace is `/tmp/random/neutral`,
its separate evidence directory is `/tmp/random.evidence`; this directory is
neither an ancestor nor a sibling of the workspace. It holds workspace.json,
event logs, stderr, the last response, retained output artifacts, and record.json.
Keep this evidence directory for offline checking; the temporary workspace can
be deleted after comparison. Never mount the evidence directory into a clean room.

Before execution workspace.json contains only paths, hashes, the spec SHA-256,
the project-interpreter path, and each quantity's published-file pointer and
SHA-256. It contains no full spec, values, display strings, or numeric literals.
Published values are read transiently to scan for leaks during preparation; they
are resolved into durable quantities only at comparison. Specs, input source
paths, and published-file paths are repository-relative, anchored by `--root`.
For a spec outside this checkout, supply its repository root to `prepare`.
No command generates artifacts in the checkout. Each prepared workspace permits
one run; prepare again for retries.

The template sends definitions, units, tolerances and input hashes, never the
published values or pointers. An expected value would turn independent
reconstruction into answer matching. Preparation verifies hashes and scans all
input bytes and every spec-contributed text field inserted into BRIEF.md (quantity
ids, definitions, units, input roles and filename suffixes) for each published
number at its displayed precision, with and
without grouping separators, its full numeric representation, and its unsigned
magnitude. Static template text, generated filenames, input digests and rendered
tolerance numbers are exempt from the brief scan. Only numeric continuations
prevent a match; attached units, letters
and sentence-ending punctuation do not hide a number. A match
refuses with `value_leak_suspected`, naming the input and quantity. Coincidental
numeric overlaps can therefore refuse safe inputs too; this conservative scan
is not a semantic guarantee that an answer could not be inferred. Do not evade a
refusal by changing the scientific definition or disguising an answer.

The brief requires profiling and integrity checks before computation, all
defensible readings of ambiguous definitions, exactly one primary per quantity,
reasons for that choice, and at least two confidence-interval methods where they
could differ. RESULTS.json is an array of entries containing `id`, `reading`,
`primary`, `value`, `ci_low`, `ci_high`, `ci_method`, `n`, and a workspace-relative
`script`. Unknown values and inapplicable intervals are null. Distinguish interval
methods as separate readings. REPORT.md explains reruns and contains the exact
sections “Ambiguities the written definitions could not resolve” and “Things a
referee should know”. The latter is copied into the durable outcome record.

## Isolation and audit

Every run implemented here says `isolation: "audited"`. A clean transcript is
advisory: it does not establish operating-system confinement and cannot produce
`overall: "pass"`. The record schema reserves `enforced_container` for a later
lane that supplies and verifies an operating-system container profile, including
an outside-read denial preflight. Only that enforced label may support a pass.
`run --isolation-evidence <file>` retains a hash-bound copy of evidence for that
later lane; supplying a file, even one claiming confinement, never upgrades this
implementation's isolation label. No quality gate is registered by this module.

Preparation and launch refuse `refused_context_contamination` when the workspace
or an ancestor contains `.git`, CLAUDE.md, or AGENTS.md. Launch sets
GIT_CEILING_DIRECTORIES, passes the prompt through stdin with EOF, sets a bounded
timeout, and captures stdout/stderr outside the workspace. Codex uses
workspace-write with `sandbox_workspace_write.network_access=false` and disabled
web search. Claude exposes only Read, Write, Edit, and Bash with a strict empty
MCP configuration. Read/Write/Edit paths must resolve inside the workspace;
symlink escapes fail. Unknown events/tools, empty logs, failed invocations and
timeouts fail. Live backends must produce at least one command or file-tool event;
a message-only run fails with `no_work_observed`.

The audit uses the fail-closed literal command grammar in BRIEF_TEMPLATE.md.
It unwraps exactly one harness shell invocation: `sh`, `bash`, or `zsh` (bare,
under `/bin`, or under `/usr/bin`), exactly `-c` or `-lc`, and one command string.
It then splits on shell control operators and newlines (also `{`, `}`, and `!`),
with comment characters disabled. Each command must be a bare project Python
interpreter (or its recorded absolute path) running a workspace script, an
allowlisted file utility using workspace-relative paths, or a literal redirected
file write/heredoc. Heredoc bodies are data, not shell commands; expansion in
unquoted bodies is refused. Numeric assignments are allowed only for
PYTHONHASHSEED, PYTHONDONTWRITEBYTECODE and OMP_NUM_THREADS before Python.
The audit reports offending simple commands. It refuses other executables,
nested or other wrappers, installs, version control, network commands, inline interpreter code,
interpreter flags, here-strings, piped interpreter stdin, shell expansion,
absolute paths and paths containing `..` (except the recorded interpreter).

Saved programs can themselves perform arbitrary reads or network operations;
argv inspection cannot prove what their code did. Hidden settings, unlogged
actions, and program behavior remain limitations of audited isolation. This is
why even a clean audit and matching results are only advisory. Offline tests use
synthetic fixtures and stubbed backends; they make no live model invocation.

## Comparison and record checking

Each quantity receives `match`, `match_non_primary`, `mismatch`, or
`not_computed`. Only a primary reading within tolerance is `match`. A non-primary
match preserves the ambiguity and fails a headline claim. Missing or null results
are not computed. Malformed readings, duplicate readings, missing scripts, and
multiple or absent primaries produce a failing record with `malformed_results`
rather than aborting without a record. Non-headline verdicts remain visible
but do not control overall agreement.

Headline agreement, a clean audit, a non-mock run, and bound result/report
outputs yield `overall: "advisory_pass"` under audited isolation. `overall: "pass"`
is reserved for those conditions plus `enforced_container` OS confinement.
Mocks, mismatches and malformed outputs fail. Records bind spec, source inputs,
published files, results, transcript, report and script hashes, vendors,
isolation evidence, readings, differences and referee findings. Resolved model
and effort are recorded when the CLI reports a unique value, otherwise null.

`check --record <file> --root <repository>` works offline. It re-derives the record
from the retained evidence and verifies repository-relative spec, input and
published-file paths against the explicit root. It never needs the original
temporary workspace. Changed repository inputs, published values, spec, retained
outputs or transcript yield `stale_record`, including when a different root is
selected. Hashes protect against drift, not an adversary rewriting the entire
local evidence store.

By default `check` accepts only `pass`. An `advisory_pass` exits non-zero with
`advisory_only`; `--allow-advisory` explicitly accepts that advisory result for
inspection, without upgrading it. Mock, dirty-audit and failing records remain
ineligible even with this flag. This lane never emits an enforced pass.

An explanation never clears a mismatch. Only a new reconstruction that agrees,
or a corrected published value that a reconstruction matches, clears it. Changed
published values invalidate old records; prepare and run again to bind a record
to the corrected publication. Keep unresolved ambiguities and referee findings
visible during adjudication.
