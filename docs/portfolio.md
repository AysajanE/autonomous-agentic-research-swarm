# Portfolio registry and project observations

The module reads packs without changing them or executing their code, gates or git
commands. It uses only the standard library. No project is migrated automatically.
All examples use invented packs.

Prepare an existing directory outside every git worktree, mode 0700, and supply it
through `--home` or `SWARM_PORTFOLIO_HOME`. There is no default; the module never
creates this home. Symlinks are resolved before checking its ancestors for `.git`
entries and checking its permissions. Errors include `portfolio_home_not_configured`,
`portfolio_home_missing`, `portfolio_home_in_git_worktree`, and
`portfolio_home_permissions`. Store descendants cannot be symlinks or grant group
or other access. Each store access rechecks every component from the home to the
target for a `.git` entry, including entries added after initialization. Directories
are created with mode 0700, files with mode 0600.

```sh
python3.11 scripts/portfolio.py --home /private/location register --project-id toy_pack --path /packs/toy
python3.11 scripts/portfolio.py --home /private/location list --json
python3.11 scripts/portfolio.py --home /private/location observe --all --as-of 2026-01-03T00:00:00Z
python3.11 scripts/portfolio.py --home /private/location deadline --project toy_pack --add draft --date 2026-01-08 --label 'Draft review' --asserted-by owner --as-of 2026-01-03T00:00:00Z
python3.11 scripts/portfolio.py --home /private/location deadline --project toy_pack --remove draft --reason withdrawn --as-of 2026-01-03T00:00:00Z
python3.11 scripts/portfolio.py --home /private/location retire --project toy_pack --reason parked --by owner --as-of 2026-01-03T00:00:00Z
```

Registration reads category from `project.mode` in `contracts/pack.json`, and records
`schema_version`, `kernel_requires` and the manifest's path and sha256. Without a
complete interface, registration records `pack_interface: null` and
`pack_interface_reason: "pack_interface_missing"`; observation records that same
reason on the unknown interface fact. Category still comes from the pack. Without a
manifest, `--category` is required and explicitly labelled `asserted`. With a manifest,
that override is refused. Ids match `^[a-z][a-z0-9_-]{1,39}$`; duplicate ids and paths
are refused, including retired entries. A deadline has either a document path and
sha256 (`--source`) or an `--asserted-by` name. Adding the same deadline key records a
replacement event. Removing it requires a reason. Retirement is permanent in this
interface, keeps the journal entry and prevents further observations and scans.

`<home>/portfolio/registry.jsonl` is an append-only, sorted-key JSON-lines journal,
flushed and fsynced under a writer lock. Registration, deadline addition/removal,
retirement and stage observations are events. `list --json` prints its projection,
including unobserved stage `null`, the last observed stage and time, deadlines in date
order and retirement. It does not inspect projects or claim the observation is current.
Schemas for events and the projection are in `portfolio_registry_v1.json`.

Observation writes `<home>/portfolio/facts/<id>/<YYYYMMDDTHHMMSSZ>.json` and journals
the stage and snapshot hash. Snapshots never overwrite an older one. On timestamp
collision the filename advances to the next unused second; the content's `as_of`
remains the requested observation time. `--as-of` is a UTC timestamp; absent it the
current UTC time is used. It controls observation time and deadline arithmetic, not
historical filesystem reconstruction. Future-dated files are not filtered out.

## Fact probes

Every snapshot has exactly the common `portfolio_facts_v1.json` shape: schema version,
project id, producer `portfolio`, `as_of`, and facts. Each fact has a unique
`portfolio:<kind>` id, kind, status, value, sources, and a reason when unknown. Each
source is a path and sha256 of the bytes read. Project paths in sources are relative
to the project; registry provenance uses the private journal's absolute path.
Unknown facts have null values. Missing evidence is never turned into a passing gate,
a design approval, zero spend, or completed verification. Malformed or unreadable
records yield unknown with an `unreadable_or_invalid_record` reason rather than a
partial factual claim. File links escaping the project are never read; directory
links are not traversed. These are observational labels, not acceptance decisions.
If a probe pattern's directory prefix is linked, the affected fact is unknown with
`unreadable_or_invalid_record:project_directory_symlink:<prefix>` rather than absent.
In particular, linked release or run manifest prefixes cannot justify a lower stage.
Duplicate fact ids refuse the snapshot with `duplicate_fact_id:<id>` before writing.
A missing or non-directory project root refuses observation with
`project_path_missing`, preserving the prior stage and its observation time in `list`.
Walk failures and symlink task directories make task evidence unknown. Unreadable
tasks cannot establish execution or justify falling through to a lower stage; a run
manifest can establish execution independently. With `--all`, observation and scans
continue after individual failures, list every failed project on stderr and exit 2.

Probe paths are data in `contracts/portfolio/fact_probes.json`:

| Kind | Files and derived value |
| --- | --- |
| `category` | `contracts/pack.json`, `project.mode`; otherwise the registry's asserted category. |
| `pack_interface` | The same manifest: `schema_version` and `kernel_requires`; unknown without it. |
| `kernel_binding` | `scripts/swarm.py` or `scripts/quality_gates.py` means `embedded_copy`, with precedence over Makefile. Otherwise a literal `KERNEL_ROOT ?=` in `Makefile` means `external_kernel_root`, recording `value` and `directory_exists`; otherwise `none`. No make or shell expansion occurs. |
| `stage` | The first matching rule below, with hashes of the evidence files. |
| `design_lock` | `design/lock.json`: `{"present": true}` and its source hash, or `{"present": false}`. Existence is not approval or validity. |
| `task_states` | `.orchestrator/{backlog,active,integration_ready,ready_for_review,blocked,done}/*.md`, excluding `README.md`: counts by the `State:` line under `## Status`, regardless of folder. Missing/unrecognized state lines count as `unparsed`; absent task directories are unknown. |
| `unclassified_human_questions` | Those task files whose last non-empty line under `## Notes / Decisions` contains `@human`; earlier mentions are historical. |
| `escalations` | `reports/status/events/events.jsonl`: `by_class` counts by `escalation_class`, `last_event_time` from `ts_utc` among classified events, and `resolution_not_tracked: true`. Absent journal is unknown; an empty journal has empty counts and null last time. |
| `spend_to_date` | `reports/status/swarm_runs/*.json`: sum of finite nonnegative numeric `usage.estimated_cost_usd`, `records_with_usage`, `records_total`. Partial coverage is explicit. No usage means unknown, `no_usage_recorded`; a recorded zero is valid. |
| `gate_status` | Newest `generated_at_utc` in `reports/status/gates/gate_run_*.json`: `all_passed`, `failing_names`, `generated_at_utc`, `git_sha`. No record: `no_gate_record`. An empty `gates` list is unknown, `no_gates_listed`. |
| `panel_concerns_outstanding` | `reports/status/panel/concerns.json`: counts of open concerns by `fatal`, `major`, `minor`. No record: `no_concern_record`. |
| `verification_status` | `reports/proofs/*/status.json`: proofs `count`, `by_level`; `reports/adversary/rivals.json`: rivals `by_status`, `by_classification`; `reports/reconstruction/*/record.json`: reconstruction `count`, `by_overall`. Each absent component is null and named in `absent`. Any present component makes the fact recorded; all absent means `no_verification_record`. |
| `deadlines` | The registry projection, sorted by date/key, with integer `days_until` from the UTC date of `as_of`. No registered deadline is a recorded empty list. |

Record assumptions for producer lanes not yet merged: gates have
`{"generated_at_utc":"...","git_sha":"...","gates":[{"name":"...","ok":true}]}`;
concerns have `{"concerns":[{"id":"...","severity":"fatal|major|minor","status":"open|resolved"}]}`;
proof status has a top-level `level`; reconstruction has a top-level `overall`.
The first two shapes come from this lane's brief; the latter two are the minimum
assumed producer interface and require integration confirmation. No such records are
written here. Retarget paths by editing the probe contract and regenerating its
manifest hashes. Gate, concern, proof and reconstruction facts stay unknown until
their producer writes a compatible record (rival records already have a producer).

## Stage rules

`contracts/portfolio/stages.json` declares this ordered vocabulary:

1. `released`: at least one `reports/status/releases/release_*.json` exists.
2. `execution`: at least one run manifest exists, or an authoritative task state is
   `active`, `integration_ready`, `ready_for_review`, `blocked` or `done`.
3. `design_locked`: `design/lock.json` exists.
4. `design`: an immediate `design/*.json` or `design/*.md` file exists.
5. `intake`: `contracts/pack.json` or `contracts/project.yaml` exists.
6. Otherwise the stage fact is unknown, reason `not_a_pack`.

For execution or release without a lock, the stage value also includes
`no_design_lock: true`. Stages describe recorded activity, never scientific approval.
The manifest hashes `stages.json`, `fact_probes.json` and `kernel_surface.json`;
every command verifies all three before parsing/performing it, refusing
`manifest_mismatch:<file>` on a changed contract.

## Kernel drift and migration reports

```sh
python3.11 scripts/portfolio.py --home /private/location kernel-scan --project toy_pack --kernel-root /kernel --as-of 2026-01-03T00:00:00Z
python3.11 scripts/portfolio.py --home /private/location migration-report --project toy_pack --out /private/location/migration.md --as-of 2026-01-03T00:00:00Z
```

Scans are immutable files under `<home>/portfolio/kernel_scans/<id>/`. The surface is
`scripts/*.py`, `contracts/framework.json`, `contracts/kernel_interface.json`, and
all files below `contracts/{prompts,schemas,program_templates,rubrics}/` and
`docs/prompts/`. Symlinks, including linked pattern prefixes, are skipped and listed.
Directory-walk errors block the scan only on a prefix of, or below, a surface pattern;
errors elsewhere in either tree are ignored. The reference must declare
`contracts/kernel_interface.json`. The project is never a git command's working
directory; a reference inside the project is refused.

Only these commands run, through the single stub-friendly `git_read` function,
always with `git -C <reference>`:

- `rev-list --max-count=<max_commits+1> HEAD`
- `rev-list --count <matching-commit>..HEAD -- <path>` for later changes to a stale path
- `ls-tree -r -z <commit>` for each examined commit
- `cat-file blob <blob-id>` for fork-base bytes needed by local-change line counts

Every `GIT_*` environment variable is removed before these commands run, so inherited
repository settings cannot redirect reference reads.

The default maximum is 2000 commits. A `.git` entry in the reference or an ancestor
detects a git worktree; no git command discovers a project repository. Blob ids are
computed in Python using git's SHA-1 blob encoding. Repositories using another object
format are not supported by this implementation. A nongit reference has
`history: "unavailable"` and only current-file classifications.

The estimated fork base maximizes the number of byte-identical project kernel files;
newest in reference traversal order wins ties. Its match count and number of project
files compared are recorded. This is a heuristic, not ancestry proof. Truncation is
explicit. History includes only the bounded search, so an unmatched file is local
relative to that search; a path absent throughout that search is project-only.
With zero matching files the estimated fork-base commit is null. The later-change
count uses git's path-limited revision count through HEAD, including merge history.

| Class | Meaning |
| --- | --- |
| `identical_to_current` | Byte-identical to the current reference file. |
| `matches_history` | Matches a historical reference version still present in the current tree; records its newest matching commit and the count of later commits that changed the path. |
| `locally_modified` | No examined reference version matches; records added/removed lines against the fork base and current file. Without history, the fork-base delta is null. A project copy of a historical path absent from the current reference also has boolean `gone_from_reference: true`; its current-file comparison is against empty bytes. |
| `project_only` | The current reference and examined history have no such path; preserve it as pack code. |
| `absent_in_project` | A current reference kernel path is absent in the pack. |
| `removed_in_reference` | A project copy matches an examined historical version of a path the current reference removed; includes `newest_matching_commit`. Listed separately; never missing or safe to replace. |

Historical paths absent from both current trees have no file row. Only their count,
`historical_paths_absent_in_project`, is recorded. The scan schema requires a
nonnegative integer count, a matching commit on `removed_in_reference`, and permits
`gone_from_reference: true` only on `locally_modified` rows with both line deltas.
The offline schema checks exercise these constraints with rejecting controls.

The scan also records binding and whether a literal external root points at this
reference. Interface comparison supports comma-separated `>=`, `>`, `<=`, `<`, `==`
on dotted integers (trailing zeros compare equally); other syntax is `invalid`.
The verdict is `admitted`, `not_admitted` or `invalid`.

A migration report uses the newest saved scan unless `--scan` selects one. It names
every local change and both line deltas, stale files to replace, pack-only code to
keep, absent reference files, fork uncertainty and migration steps. `--out` is the
only store-output exception; it must be a new file outside git worktrees and is
created mode 0600. No existing report is overwritten. Outputs inside any registered project are
also refused, including nongit projects, as is registering an ancestor of the home. Reports end by stating that
no file in the project was changed. A separate authorized migration must decide
which local changes to retain or drop.
Local changes to removed reference files remain in the local-changes section,
marked as changes to a file the kernel no longer has.
