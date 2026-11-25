# Defect sets

A case preserves one known defect as it existed, its expected finding, and the
same snapshot with that defect corrected. This measures whether a check catches
the relevant defect rather than merely rejecting everything. The repository's
eight invented cases exercise the plumbing only. They provide no evidence of
catch rates on real incidents and confer no release authority. The private,
held-out historical set supplies that evidence before verification or the
fabrication firewall can use its catch rate as a release criterion.

## Adding an incident

Keep private material outside every git work tree. Freeze the snapshot as it was
at the incident, including the code, inputs, assumptions and manuscript needed
to expose the defect. Do not add hints describing the defect to the snapshot.
Write the expected finding **before running a detector**. Then make a control
that corrects only the defect, preserving the surrounding material. Investigate
an apparent catch that also fires on the control as a false alarm.

Use this layout:

```text
set/
  bar.json
  cases/
    case_id/
      case.json
      defect/...
      control/...
```

`case.json` follows `contracts/schemas/defect_case_v1.json`: `id`, `mode`
(`empirical`, `modeling` or `hybrid`), `defect_class`, a human `description`,
and a nonempty `expected` array. Each expected entry names `detector_id` and
exactly one matcher: `{"reason_code":"exact_code"}` or
`{"regex":"^anchored_expression$"}`. Regexes are compiled and matched against
the **whole** reported reason; a substring is never sufficient. Use one matcher
per detector per case, combining alternatives inside an anchored regex if
necessary. A missing control requires `control_impossible: true` and a nonblank
`control_impossible_reason`; an unavailable control is counted explicitly.
Symlinks and special files are refused throughout a set.

The fixed classes are invented governance, synthetic results presented as
measured, an undisclosed benchmark handicap, an invalid convergence condition,
a timing contradiction, text/table disagreement, a headline found in one
specification only, and premature sign-off. The fixtures use entirely invented,
subject-independent content across all three research modes.

## Detector configuration

`contracts/defects/detectors.json` follows `defect_detectors_v1.json`. A detector
is an argv template, `kind` (`deterministic` or `model`), `timeout_seconds`,
`exit_status` and `read`. No kernel modules are imported. Add an entry by giving
it a unique path-safe id, its actual command, disjoint `clear` and `findings`
exit-status lists, and a reader. All other exit statuses, including signals,
are errors. A clear exit with reasons or a findings exit with no reasons is
also an error. Commands must report only reasons relevant to failure, not
informational messages in the selected reason list.

Available template substitutions are `{python}` (the running interpreter),
`{kernel}` (this kernel's root), `{snapshot}` and `{output}`. Substitution is
per argv element, without a shell. Literal braces in arguments must be doubled.
Templates receive no case id, description, expected matcher or control path.

Readers support:

- `{"source":"stdout","format":"json","pointer":"/failures"}` for a
  list of strings selected by a JSON pointer. An empty pointer selects the
  entire document, which must also be a list.
- A `*` segment selects every object value or array item at that level, for
  example `/results/*/details/failures` for gate failures or
  `/results/*/failures` for claim failures. Missing fields after a wildcard are
  skipped; every selected value must be a list. Informational `reason` fields
  elsewhere in the output are ignored.
- With `reason_key: "reason"`, list items can also be objects carrying a string
  in that direct field. The reader never recursively harvests reason fields.
- `{"source":"stdout","format":"lines"}` for one full reason per line.
  Blank lines are ignored; other whitespace is preserved.
- `source: "file"` with a relative `path` under `{output}`, using either
  format. Parent traversal and paths escaping the output directory are refused.

The shipped registry runs these commands; placeholders are literal here:

```text
adversary:
  {python} {kernel}/scripts/adversary.py check --registry {snapshot}/reports/adversary/rivals.json
quality_gates:
  {python} {kernel}/scripts/quality_gates.py --repo {snapshot} --json
falsify_claims:
  {python} {kernel}/scripts/falsify_claims.py --claims {snapshot}/contracts/claims.yaml
venue_panel_validate:
  {python} {kernel}/scripts/venue_panel.py validate --run-dir {snapshot}/panel-run
integrity_audit_empirical:
  {python} {kernel}/scripts/integrity_audit.py --repo-root {snapshot} --release-inventory {snapshot}/release_inventory.json --mode empirical --audit-family claude --output {snapshot}/reports/status/integrity_audit/defect-set.json --timeout-seconds 1800 --hermetic-copy
integrity_audit_modeling:
  {python} {kernel}/scripts/integrity_audit.py --repo-root {snapshot} --release-inventory {snapshot}/release_inventory.json --mode modeling --audit-family claude --output {snapshot}/reports/status/integrity_audit/defect-set.json --timeout-seconds 1800 --hermetic-copy
integrity_audit_hybrid:
  {python} {kernel}/scripts/integrity_audit.py --repo-root {snapshot} --release-inventory {snapshot}/release_inventory.json --mode hybrid --audit-family claude --output {snapshot}/reports/status/integrity_audit/defect-set.json --timeout-seconds 1800 --hermetic-copy
```

The first four entries are deterministic. `venue_panel_validate` validates
already-recorded panel evidence; it does not generate a live panel forecast.
The three integrity entries are model detectors and need `--live`, valid
snapshot-local release inventories, executor contracts and author provenance.
Their registry entries pass only `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` and
`CLAUDE_CODE_OAUTH_TOKEN` when present, and set `config_home: "inherit"` so the
CLI can use the caller's home configuration. Their output goes into the temporary snapshot because the auditor requires
that surface. The reported stdout supplies `/failures`. A failure before a
readable report is a detector error. The fixture registry substitutes three
small deterministic stubs and never calls these model detectors.

To add artifact-label, proof-ladder or reconstruction commands when available,
use the same registry interface, point their readers at their genuine reason
lists, and freeze a **new** set against the new registry. No speculative entries
for unavailable commands are shipped. The registry hash pins configuration,
including environment inheritance. Results separately pin the SHA256 of every
kernel file resolved from detector argv arguments, using kernel-relative paths.
This does not pin imported modules, external executables or other dependencies;
preserve those and the kernel revision alongside a real measurement. A detector added or changed
after a miss must be re-measured on cases it was not developed on; a repaired
development case is not held-out evidence.

## Freezing and running

Commit the bar in advance, before looking at any detector output. `bar.json`
follows `defect_bar_v1.json` and specifies, for every class, `cases`,
`minimum_caught`, `maximum_false_alarms` and `allow_not_run`. Its denominators
must match all cases exactly. The runner uses this frozen bar, with no run-time
bar override. Changing it requires a new frozen set and a fresh measurement.

For example, use a new directory outside the checkout for every run:

```sh
python3.11 scripts/defect_set.py freeze --set /private/tmp/new-set --detectors /private/tmp/new-set/detectors.json
python3.11 scripts/defect_set.py run --set /private/tmp/new-set --out /private/tmp/new-run
python3.11 scripts/defect_set.py check --results /private/tmp/new-run/results.json --bar /private/tmp/new-set/bar.json
python3.11 scripts/defect_set.py report --results /private/tmp/new-run/results.json --out /private/tmp/new-report.md
```

Omit `--detectors` to freeze against the shipped kernel registry. The manifest
records SHA256 for every file except itself, inventories all directories
(including empty ones), and separately pins the registry. Extra, missing or
changed files or directories refuse execution. A registry inside the set uses
a set-relative reference; one elsewhere under the kernel uses a kernel-relative
reference resolved against the current checkout. External registries retain an
absolute reference. `freeze` refuses an existing
manifest. Never edit a frozen set in place. Copy it to a new location and remove
the copied manifest before preparing a new version. Commands refuse outputs
under a frozen set or replacement of an existing run/report.

Every invocation gets a fresh temporary parent containing only `snapshot/`
and `output/`. Only the relevant variant is copied into `snapshot/`, which is
the working directory. Case metadata, siblings and the other variant are never
copied there. Standard input is closed, the environment is reduced, home and
temporary directories point into `output/`, and Python bytecode writes are
disabled. A timeout kills the process group. Model entries are skipped as
`not_run` unless `--live` is given, including their controls.

**This is blind staging, not an OS sandbox.** The records explicitly label that
isolation. A process can still access absolute host paths, including installed
kernel code; network confinement and provider access are not enforced by this
runner. Use a separately provisioned sandbox containing only permitted files
for private or untrusted detectors, and require the isolation appropriate to
the real release profile. `--live` authorizes model execution by the runner,
not access to confidential content or a waiver of provider policy. The reduced
environment can make a model CLI unavailable; that is reported as an error,
never a successful catch. Per-detector `env_passthrough` accepts a list of exact
environment variable names (no wildcards), and `config_home` is `empty` by
default or `inherit` to retain the caller's home. Both apply only to model
entries with `--live`; deterministic entries always use the reduced environment
and temporary home. Journals and detailed results record only the passed names
and home policy. Passed values, including inherited home, are redacted from
captured output, reasons, argv records and exception text before serialization;
output hashes still describe the original bytes. Inheriting configuration
exposes that configuration to the detector and is not an isolation guarantee.
No live provider measurement was used to validate the synthetic set.

## Outcomes and evidence

The runner writes:

- `results.json`: private details, reported reasons and stdout/stderr, selected
  result-file contents, outcome rows, counts and bar/manifest/registry/script pins.
  It refuses a git work tree unless `--allow-in-repo` is explicitly supplied.
- `counts.json`: a commit-safe projection with only schema id, case/detector ids,
  classes, modes, outcomes and counts. It contains no paths, descriptions,
  expected matchers, reasons or output text. Use non-identifying ids for private
  incidents before committing even this projection.
- `invocations.jsonl`: the private runtime journal, with actual argv, exit
  status, elapsed seconds, output hashes and execution/reader errors. It has
  no detector output excerpts. Keep it with the private detailed file.

A row is caught if the defect matches and neither variant has a detector error.
The same matcher firing on its control is a false alarm, even if the defect is
caught. A model skipped without `--live` is neither caught nor missed. Crashes,
timeouts, missing files, invalid encodings and unreadable results are
`detector_error`, never successful catches. Control errors also prevent a catch
and fail the check, so missing specificity evidence cannot silently pass.

Class and overall catch denominators count **cases**, including skipped/error
cases: a case is caught only when all its expected detectors catch it. Detector
denominators count that detector's assigned cases. A false-alarm numerator
counts cases where any assigned detector matches the control; its denominator
includes all cases with a control, even if execution was skipped or errored.
Errors, skips and unavailable controls are separate counts. With several
detectors, missed/error/skip counts are case incidences and can overlap.
Every rate is a count and denominator, never an unqualified percentage.

`check` verifies the recorded hashes against the supplied bar and current set
manifest, verifies every frozen file and registry again, checks exact case
coverage and recomputes aggregates. Use `--set` when relocating the frozen set.
It names every failing class/rule and exits nonzero on a missed minimum, excess
false alarm, forbidden skip or any detector error. Hash drift refuses the check
before thresholds are compared. Detector script drift also refuses the check;
`--allow-detector-drift` explicitly permits it and prints every drifted detector
id. This exception does not waive registry, set, bar or threshold checks. This is a measurement command, not a newly
registered release gate.

`report` writes class and detector tables with counts/denominators, including
Missed, and separate case-id lists for misses, skips, detector errors and false
alarms. A skipped model is never listed as a miss. Detailed results, the safe projection and
reports are byte-stable when the set, registry and deterministic detector outputs
are unchanged. Actual elapsed times and temporary argv paths necessarily vary
in the separate journal. Model outputs need not be reproducible.
