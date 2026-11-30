# Proof ladder

Every theoretical claim in `contracts/claims.yaml` needs a certificate under
`reports/proofs/<claim_id>/`. This module is independent of research subject and
pack mode. Empirical packs without theoretical claims pass with
`no_theoretical_claims`. A hybrid claim's registered theoretical components need
their own certificates. Registering this gate and rendering the verification
table into the manuscript are later work.

| Level | Certificate | Policy |
|---|---|---|
| P4 | Lean comparator judgement plus a bound cross-vendor statement review | Required for headline theoretical claims unless a P3 exception is recorded |
| P3 | Rerunnable symbolic script, output hash, explicit assumptions and cross-vendor statement review | A headline exception records why P4 is infeasible; it must be approved at release attestation and printed in the paper |
| P2 | Two independent derivations from different vendors and numeric falsification | Minimum for supporting theoretical claims |
| P1 | Named, dated owner attestation | Recorded, but insufficient for theoretical release policy |

## Status and review records

`status.json` follows `contracts/schemas/proof_status_v1.json`: `schema_version`
(`research_swarm.proof_status.v1`), `claim_id`, `level`, `author_vendor`,
`manuscript` (a repository-relative `path` and lowercase `sha256`), `evidence`,
and timezone-bearing `created_at` and `updated_at`. P3/P4 also reference a
hash-bound `review` artifact. A headline P3 status needs `p3_exception` with
`reason` and `recorded_at`. These records attest identity and provenance; the
kernel cannot establish that vendor identities or attestations are truthful.

A review follows `contracts/schemas/proof_review_v1.json` and records
`schema_version` (`research_swarm.proof_review.v1`), `claim_id`,
`reviewer_vendor`, `verdict`, `bound_hashes`, `added_hypotheses` and `created_at`.
The reviewer must differ from the author (case and surrounding space ignored).
`faithful` and `faithful-with-notes` pass; the latter requires nonempty `notes`.
`not-faithful` fails. List every hypothesis added by the formal statement;
use an explicit empty list when there are none.

For P4, `challenge_module` and `solution_module` must equal the status values,
and `theorem_names` must exactly equal the status list, including order.
The reviewer must record `no_auto_bound_implicits: true`, attesting that they read
every surface file and none re-enables automatic variable binding. A missing,
false or non-boolean attestation is refused as `review_schema`. This required
P4 field is enforced in Python alongside its boolean schema type, preserving P3
reviews without a Lean attestation.
`bound_hashes` must bind each statement-surface file, the manuscript statement,
`lakefile.toml`, `lean-toolchain` and `lake-manifest.json`. P4 also requires
`p4_inventory_sha256`: SHA-256 of the UTF-8 bytes of
`json.dumps(inventory, sort_keys=True, separators=(",", ":"), ensure_ascii=True)`,
without a newline. `inventory` contains `file_hashes` (mapping those required
repository-relative POSIX paths to their current SHA-256 hashes),
`challenge_module`, `solution_module` and `theorem_names` from the status.
Review fields `theorem_names`, `p4_inventory_sha256`, `challenge_module` and
`solution_module` must all occur together or all be absent. This rule is checked
in Python, because the shared schema validator ignores boolean subschemas.
A changed bound file, module selection, inventory digest or review artifact fails
with `review_stale`. This includes changed build configuration, manifest and
toolchain files, even if their new values are otherwise valid. A proof-only
solution edit requires verification again but does not require a statement
review unless that file is also part of the statement surface.

## P4 by comparator

P4 `evidence` has exactly these fields:

```json
{
  "project_dir": "reports/proofs/CLAIM/lean",
  "challenge_module": "Challenge",
  "solution_module": "Solution",
  "theorem_names": ["result"],
  "statement_surface": ["reports/proofs/CLAIM/lean/Challenge.lean"]
}
```

The challenge states the reviewed theorem with `sorry`; the solution proves the
same statement. The statement surface includes the challenge and every local
project file it imports, directly or transitively. `lakefile.toml`,
`lake-manifest.json` and the toolchain pin are always part of the effective
statement surface, copied and hashed even when omitted from the status list.
They may also be listed explicitly. Module paths use dots as
directory separators. The surface is the set of project statements the reviewer
must read. Imported dependencies and the toolchain are trusted separately.
`definition_names`, even an empty list, is refused with
`definition_names_not_supported`; definition holes are unsupported.

`verify` requires the three configuration files above. A root `lakefile.lean`
is refused as `lakefile_not_declarative`, including when a TOML file also exists.
All declared files must exist. The toolchain pin must name a released toolchain
as `origin/project:vMAJOR.MINOR.PATCH`, optionally ending in `-rcN`;
local links, aliases, nightly names and path overrides fail as
`toolchain_not_released`. The pin is already bound through `CONFIG_FILES` in
`p4_inputs`, the effective statement surface and the review inventory.
A pinned toolchain must already be installed:
the kernel resolves its binary directly under `ELAN_HOME/toolchains` or from a
matching toolchain directory on `PATH`, never through an elan download shim.
With no installed toolchain the result is `cannot_verify` with
`toolchain_not_installed`; a toolchain without comparator gives `cannot_verify`
with `toolchain_has_no_comparator`. Neither can satisfy `check`.
If comparator lacks `--challenge-from-export`, verification refuses with
`cannot_verify` / `toolchain_has_no_challenge_from_export`; a missing bundled
exporter gives `toolchain_has_no_leanexport`. It never falls back to building the
challenge beside unreviewed sources.

The kernel parses `lakefile.toml` with Python's `tomllib` and accepts only:

- Top-level metadata `name`, `version`, `keywords`, `description`, `license`,
  `homepage`, each a string or array of strings; plus `leanOptions`, `require`
  and `lean_lib`.
- Each `[[lean_lib]]`: `name` and a nonempty `roots` array of module names.
  Globs, source-directory overrides, per-library options and arguments are refused.
- Each `[[require]]`: `name`, and strings `scope`, `git`, `rev` as needed.
  Every requirement must have a same-name Git manifest entry. Transitive manifest
  entries must also be Git packages. Local `path` dependencies are refused.
- `leanOptions`: explicit `autoImplicit = false` and
  `relaxedAutoImplicit = false`; other option names must start with `pp.`,
  `linter.` or `weak.linter.`, or be `maxSynthPendingDepth`, `maxRecDepth`,
  `maxHeartbeats`, `synthInstance.maxHeartbeats`, `synthInstance.maxSize`.
  Write dotted option names as TOML dotted keys, for example
  `pp.unicode.fun = true` or `weak.linter.mathlibStandardSet = true`.
  Nested tables such as `[leanOptions.pp.unicode]` with `fun = true` have
  the same meaning. The kernel flattens these tables before applying the
  allow-list, matching `decodeLeanOptionsAux` in Lake's installed
  `src/lean/lake/Lake/Load/Toml.lean`. A quoted key component containing a dot,
  such as `"pp.unicode.fun"`, fails as `lean_option_quoted_dotted_key`:
  Lake treats it as one name component, which is a different option.

Unknown keys fail as `lakefile_key_not_allowed:<dotted key>` before any build.
Missing or enabled automatic binding fails as `auto_bound_implicits_not_disabled`.
Malformed TOML and invalid allowed-key types fail as `lakefile_invalid`;
a requirement absent from the manifest fails as
`lakefile_requirement_missing_manifest`. This allow-list is conservative and
is extended only by a kernel change. A project needing more keeps a separate,
minimal configuration for level four.

The kernel reads `lake-manifest.json` as strict JSON. Its top-level allow-list
contains exactly the keys emitted by `Manifest.toJson` in the installed source,
`src/lean/lake/Lake/Load/Manifest.lean:195–217`:

| Key | Type and accepted value |
|---|---|
| `version` | String when present; Lake serializes `StdVer` as a string (`Lake/Util/Version.lean:222`) |
| `fixedToolchain` | Boolean when present, including both `false` and `true` |
| `name` | Package-name string when present, subject to the rules below |
| `lakeDir` | String equal to `.lake` when present |
| `packagesDir` | Required string equal to `.lake/packages`; Lake can emit null for its optional path, which this kernel refuses |
| `packages` | Required array of package objects |

Within each package, the kernel allows only:

- Package fields `name`, `type`, `url`, `rev`, `inputRev`, `scope`, `inherited`,
  `configFile`, `manifestFile`, `subDir`. `type` must be `git`.
- `subDir` absent or null; `configFile` absent or exactly `lakefile`,
  `lakefile.lean` or `lakefile.toml`; `manifestFile` absent, null or exactly
  `lake-manifest.json`.
- An unescaped `name` has dot-separated components, each matching
  `[A-Za-z_][A-Za-z0-9_]*`, `0` or `[1-9][0-9]*`. Leading-zero numeric components
  such as `dep.01` and `007` fail as `manifest_value_not_allowed:name`.
  A name enclosed in guillemets keeps the existing rule: remove the surrounding
  guillemets, require only letters, digits, `_`, `-` or `.`, and exclude `.`
  and `..`. Thus `«dep.01»` names the literal directory `dep.01`.
  Every accepted spelling yields the same directory name as Lake.

Unknown keys fail as `manifest_key_not_allowed:<key>` and forbidden values as
`manifest_value_not_allowed:<key>`, before any build. Dependencies additionally
need unique names and full pinned Git revisions. Supply an existing cache via
`--packages-dir PATH`; the default is `<project>/.lake/packages`. Lake's
guillemet-escaped names such as `«package-name»` are normalized to the unescaped
directory name. Each resolved `<packages>/<name>` must remain inside the packages
directory and match a checkout verified by the dependency checks;
otherwise `dependency_path_escapes` fails. This is checked before the build,
before and after export, and before comparison.
After checking the dependencies and at each subsequent package-path check,
every entry in the packages directory must be one of the verified package
directories. Extra directories, files or aliases fail as
`unverified_package_directory`.
These name rules follow `Lake/Load/Manifest.lean:126–164` and
`Lake/Load/Materialize.lean:267–280`: JSON names are parsed and their unescaped
printed form selects the package directory. The parser and printer are in
`src/lean/Lean/Data/Json/FromToJson/Basic.lean:174–187`,
`src/lean/Init/Meta/Defs.lean:1207–1259` and
`src/lean/Init/Data/ToString/Name.lean:73–85`.
Before building, the kernel asks Git for each package's `rev-parse --show-toplevel`
and requires it to equal the resolved package directory, with
`GIT_CEILING_DIRECTORIES` set to its parent. It then checks `rev-parse HEAD`,
`ls-files -v -z` and `git --no-optional-locks status --porcelain`.
Assume-unchanged and skip-worktree flags fail as `dependency_index_flags`, so
they cannot conceal modified dependency sources. Status never refreshes the
index. Git worktrees with
indirect `.git` files are supported. Missing packages fail with
`dependency_missing`, non-checkouts with `dependency_not_git`, wrong revisions
with `dependency_revision_mismatch`, and modified work trees with
`dependency_modified`. Unpinned or duplicate entries fail with
`dependency_manifest_invalid`; non-Git entries fail with
`manifest_value_not_allowed:type`. The record lists every dependency name and revision.

The kernel writes nothing to the dependency directory. The build tool may add
compiled objects there. This directory is a dependency cache outside the
checkout's tracked files. Dependency sources are bound by revision; prebuilt
objects are trusted except as far as the comparator's export replays them.
`check` is offline and does not invoke Git against that external cache again.
Operators must preserve the verified cache when reusing it.

Two separate temporary trees are built and removed afterward:

1. The first contains only the three configuration files, declared surface files,
   and a link to the packages cache when dependencies exist. `lake build
   <challenge module>` must succeed. On failure, the pinned Lean tool's
   read-only `--src-deps` header reader checks each surface source against the
   project's source paths, without elaborating those sources. Only an import
   resolving to an existing project source outside the surface produces
   `statement_surface_incomplete`, naming that module. Other build failures
   produce `challenge_build_failed` with a bounded, path-redacted output tail
   in `observations.challenge_build_failure_tail` and the failure detail.
   No Lean import lines are parsed by the kernel.
   The reviewed challenge and configuration are trusted; this preliminary build
   is outside the comparator's sandbox. In this same surface-only tree, the
   kernel gets Lake's `LEAN_PATH` and `PATH` using `lake env`, then runs the pinned
   toolchain's `leanexport` exactly with comparator's export targets below.
   A failed or empty export gives `challenge_export_failed`. It saves the export
   outside the comparison tree's writable build directory and hashes it.
   Every copied surface file is hashed before building. After building, before
   export, and again after export before comparison, those exact files must
   remain unchanged, present and regular files. The inventory also binds
   directories and the packages link without traversing the external cache.
   New files are allowed only at `.lake/build/**` or
   `.lake/config/<index>/lakefile.olean`, `lakefile.olean.trace` and
   `lakefile.olean.lock`, where `<index>` is `0` or a positive decimal integer
   without leading zeros. Only their parent directories may be created;
   `.lake/build` and configuration-cache parents must be real directories,
   and configuration-cache files must be regular files. Every other new path,
   including an empty directory outside that allow-list, fails as
   `surface_changed_during_build`. `.lake/package-overrides.json` must be
   absent from both the original project and the temporary surface tree;
   its presence, including a dangling link, fails as `package_overrides_present`.
   Source for these shapes: `src/lean/lake/Lake/Config/Defaults.lean:20–38`
   defines `.lake`, `lakefile` and the build directory;
   `Lake/Load/Config.lean:30–33,78–84` stores the natural-number package index
   under the workspace's `.lake/config`; and
   `Lake/Load/Lean/Elab.lean:181–188,200–208` creates the compiled configuration,
   trace and lock files. Overrides are located by
   `Lake/Config/Workspace.lean:213–215` and loaded into the dependency manifest
   by `Lake/Load/Resolve.lean:594–603`.
   `observations.surface_integrity` records the baseline sorted inventory,
   its canonical JSON SHA-256 and file count, plus three comparisons after
   build, environment lookup and export. Each comparison records the number
   of surface files compared, the digest of their inventory (including the
   baseline directories and packages link), the digest of the full observed
   inventory, whether it matched, and the new cache paths that matched the
   allow-list. `cache_paths` is their sorted union. `.lake/build` contents
   are excluded from traversal; its directory is the recorded cache boundary.
2. The second contains the same configuration, every project `.lean` source
   outside `.lake` and Git metadata, and the packages link. Project compiled
   objects and any project comparator configuration are not copied. A new
   comparator configuration is written from the status. Its permitted axioms
   are fixed to `propext`, `Quot.sound`, `Classical.choice`. The invocation is
   `lake comparator --json --config <generated file> --challenge-from-export
   <surface export> --paranoid`; use
   `--no-paranoid` only for a non-headline local check. Standard input is closed.
   When `bwrap` is available, comparator uses its own sandbox. Otherwise the
   kernel supplies `--inadvisably-no-sandbox`.

Exact command shapes (`<lake>` and `<leanexport>` are absolute paths in the
pinned installed toolchain; commands 1–3 run in the surface-only tree, command 4
in the comparison tree):

```sh
<lake> build <challenge_module>
<lake> env
<leanexport> <challenge_module> -- Quot Quot.mk Quot.lift Quot.ind \
  <theorem_names...> propext Quot.sound Classical.choice \
  Nat.add Nat.sub Nat.mul Nat.pow Nat.gcd Nat.div Nat.mod Nat.beq Nat.ble \
  Nat.land Nat.lor Nat.xor Nat.shiftLeft Nat.shiftRight String.ofList Char.ofNat \
  List eagerReduce Nat String String.mk Char optParam autoParam semiOutParam outParam
<lake> comparator --json --config <generated-config.json> \
  --challenge-from-export <surface-export.ndjson> --paranoid
```

The exporter receives Lake's reported search paths and `LEAN_ABORT_ON_PANIC=1`;
its stdout is saved as the export. The target order follows `builtinTargets`,
`compareIt` and `primitiveTargets` in the installed toolchain's
`src/lean/lake/Lake/CLI/Check.lean`. Definition targets are absent because the
kernel refuses definition holes. The certificate records the actual argv for
all four commands, exporter binary hash, and
`observations.challenge_export = {"origin": "surface_only_export", "sha256": ...}`.
The export hash must match the recorded exporter stdout hash and must remain
unchanged after comparison. The comparator never builds the challenge in the
comparison tree.

Subprocesses use an empty temporary home, a minimal environment without inherited
Lean paths or comparator overrides, disabled Git transports, blocked download
commands and disabled proxy access. No toolchain or dependency is installed or
updated. The comparator allows network access during dependency resolution. In
unsandboxed mode, the Git transport restrictions reach that subprocess. In
sandboxed mode, comparator clears the environment: those Git restrictions and
proxy settings do **not** reach its resolve step. What binds resolution there
is the pre-checked, pinned, clean package cache and the reviewed manifest;
the kernel's environment is not a network-denial guarantee for that step.
Its build, export and external kernels have an empty network namespace when its
sandbox is active. The kernel neither adds a container nor claims sandboxing on
a host without it. Comparator's own assumptions also require a nonprivileged
caller, trusted challenge imports and configuration, a sound checker, and no
unknown software or hardware exploit.

The sandbox covers `/home`, `/root`, `/run/user` and `/tmp`, plus `/run` and `/var`
during build/export, then binds back the project, toolchain and Lake home. An
external packages symlink into a covered path would dangle. When sandboxing
will be used, the kernel refuses a resolved packages directory under any of
these covered paths before building or comparing, with
`packages_unreachable_in_sandbox` and the path. Prepare the cache at an
uncovered location such as `/opt/proof-packages` on Linux.

The report must be one JSON object of the documented shape. Duplicate JSON keys,
non-finite constants, wrong types, missing steps or malformed outputs fail with
`comparator_report_unreadable`. Acceptance requires exit zero, `accepted`,
`success` for resolve, solution build/export, comparison and axiom checking;
`skipped` for comparator's challenge build/export because the kernel supplied
the successful surface-only export; exact configured theorem names/modules/axioms;
and `success` for every reported kernel including `Lean default`. No additional
checker commands or definition holes may appear in the reported configuration.
Failed steps, nonzero exit, kernel failures, a missing default kernel and
configuration mismatches have separate named failures. The kernel never infers
proof validity from the source text or from a success message in process logs.

The overall result is `pass` only for an accepted judgement whose report says
`sandboxed: true`; isolation is recorded as `comparator_sandbox`. An accepted
unsandboxed run records `advisory_pass` and isolation `none`. The comparator's
own documentation says an unsandboxed build can fully compromise its result.
`verify` prints each claim id, its recorded outcome and whether it was sandboxed.
It exits 0 for `pass`, **3 for `advisory_pass`**, and 1 for failure or inability
to verify. With several claims, any failure takes exit 1; otherwise any advisory
result takes exit 3. An empty selection exits 0 with `no_theoretical_claims`.
If a claim lacks its report directory, its outcome is `fail` with the original
reason and verification continues for the remaining claims; no directory is created.
Every other outcome records `fail` or `cannot_verify` and its reasons. Timeouts
record `execution_timeout`, retain bounded diagnostics and kill the subprocess
group. Headline P4 claims additionally require `paranoid: true` at `check` time.

## Other certificates

P3 `evidence` contains `script` (artifact reference), `inputs` (artifact-reference
list), `assumptions` (string list, explicitly empty when unconditional), and
`output_sha256`. The script must actually establish the declared symbolic result;
the cross-vendor review judges that correspondence, rather than the kernel
attempting to interpret Python as a proof. It runs with the same interpreter as
the checker (`sys.executable`), with no arguments, from a temporary repository
containing the observed inputs. Hashes cover raw stdout bytes, including final
newlines; stderr is logged separately. Declare all local imports and data in
`inputs`; undeclared checkout files are unavailable in the temporary copy.

P2 `evidence` contains `derivations` (exactly two artifact references, each with
`vendor`), `journal` (artifact reference to JSONL), and `falsification` (artifact
reference to successful `scripts/falsify_claims.py` JSON output for this claim).
The ledger claim needs a `falsification_spec`; the checker also reevaluates it
using the existing kernel-sampling evaluator, without invoking a subprocess.
The journal needs exactly one `created` and one first-peer-`read` entry per
vendor. Each entry has `event`, `vendor`, `path`, `sha256` and `timestamp`.
Creation entries refer to the vendor's own derivation; read entries refer to the
other vendor's exact derivation. Timestamps must be strictly increasing in file
order, and each derivation must precede its author's first peer read. Missing,
duplicate, reordered or hash-mismatched entries fail. Journal completeness and
honest vendor identity remain provenance obligations; hashes alone cannot
establish that a person never saw another file.

P1 `evidence.attestation` references JSON with `claim_id`, `name` and `date`
(`YYYY-MM-DD`). It records the owner attestation without elevating its proof level.

## Refresh, records and offline checks

```sh
python3.11 scripts/proof_ladder.py verify
python3.11 scripts/proof_ladder.py verify --claim CLAIM --timeout 3600
python3.11 scripts/proof_ladder.py verify --claim CLAIM --packages-dir /prepared/cache
python3.11 scripts/proof_ladder.py preflight --claim CLAIM --packages-dir /prepared/cache
python3.11 scripts/proof_ladder.py check
python3.11 scripts/proof_ladder.py table
```

All commands accept `--repo-root PATH` before the subcommand. The only checkout
write is `reports/proofs/<claim_id>/verification.json`; status, reviews and source
files are never edited. All build trees and the P3 working copy are temporary.
Timeout defaults to 3600 seconds per subprocess and is recorded along with total
elapsed time. P1/P2 produce verification snapshots without launching proof tools.
Successfully refreshing a certificate does not override release policy.

`preflight --claim CLAIM` needs no review. It checks the status, declared files,
build file, manifest, toolchain file, and all addressable dependency checkouts,
returning all independently detectable problems with their rule codes in one
JSON result. It reads Git metadata and status without refreshing the index;
it never builds, exports, compares, writes a verification record, or downloads.
Unparseable input cannot yield checks of its contents; an invalid manifest can
only identify checkouts with usable names and pinned revisions. `verify` runs
these same checks first, reports all refusals, and proceeds to the review and
build only when preflight passes. The timeout and packages override apply to
both commands. Toolchain executable/comparator availability is tested by
`verify`; preflight validates the toolchain file's released-pin syntax.

A verification record contains file SHA-256 hashes for every observed source,
configuration, manuscript, review, status and ledger file; `inventory_sha256`
is the canonical JSON digest of its `file_hashes` mapping using the encoding
specified above. Kernel and schema hashes are recorded separately. P4 records the
toolchain name, Lake version output, Lake binary hash, dependency revisions,
paranoid flag, timeout, elapsed time, isolation, comparator steps and kernel
judgements. `observations.comparator_report` stores the parsed report;
`comparator_report_sha256` hashes its canonical JSON. Each recorded process or
report-output field is truncated to 16384 UTF-8 bytes (a split character is
replaced); truncation flags/field names and the limit are recorded. The raw
comparator stdout also has its own SHA-256, covering bytes before truncation.
Judgement and configuration fields are never truncated. P3's raw stdout is
retained as hex for its exact-byte output-hash check.
`observations.packages_dir` names the resolved packages directory (null without
dependencies); each `dependency_checks` entry includes its name, pinned `rev`
and resolved `directory`. These are the same checkouts linked into both trees.
A valid rejecting comparator report produces `comparator_rejected:<step>`
(or the failing kernel name), with the step's judgement and output, including
the theorem names it reports, in the failure detail. The report is retained as
before. `comparator_exit_nonzero` remains the refusal for an accepting-looking
report with a nonzero process exit. Verification records and printed claim
results include `reason_code` alongside `result` and the failure details.

`check` and `table` never execute proof tools or write files. They require a
current successful snapshot over the current file inventory and kernel hashes.
Any project-source change, addition or removal fails with `stale_verification`.
A changed reviewed P4 input also fails with `review_stale`. Failed and
`cannot_verify` snapshots fail the gate. The proof certificates and review
records are repository evidence, not signatures against someone who can rewrite
all repository records together.
An array or null review fails with `review_schema` for that claim; `verify`,
`check` and `table` continue processing the remaining claims.

An advisory snapshot fails `check` with `p4_build_not_sandboxed`. For local
inspection only, `check --allow-advisory` permits it and prints an `ADVISORY`
line naming each such claim. `table --allow-advisory` marks it
"machine-checked; build not sandboxed". A release gate must **never** pass
`--allow-advisory`. The table is stable Markdown, lists added hypotheses and P3
exceptions, and explicitly labels invalid certificates `NOT VERIFIED`.
It also prints the review verdict and notes, and the current outcome
(`pass`, `advisory_pass` or `fail`) with its reason code.

## What the certificate does not cover

A project file outside the statement surface that the challenge does not import
is never built at the challenge stage and does not prevent a fresh verification.
Adding such a file makes an earlier verification stale, and that is all. The
surface-only challenge export ensures that the file's code is not executed
during that stage; it makes no claim that the unused file is correct. A file
imported by the solution can still be built at the comparison stage.

## Tests

The offline suite uses the fake Lake executable and canned JSON under
`tests/fixtures/m8_proof_ladder/`, plus temporary real Git repositories. It needs
no Lean installation, network or model. The separate live class searches `PATH`
and `ELAN_HOME` for an already-installed named toolchain providing comparator.
Candidates whose derived pin the kernel refuses are skipped with the
`toolchain_not_released` reason printed; the search continues to other installed
candidates. It prints a skip reason when none qualifies and never downloads.
Each live case writes the installed toolchain's own name at runtime, reporting
its elapsed time. The two-module projects check
acceptance and rejections for admitted proofs, weaker statements, changed
definitions, extra axioms, native computation, missing theorems and incomplete
statement surfaces.
Live cases also build accepted TOML dotted options (including `pp.unicode.fun`
and `weak.linter.mathlibStandardSet`), distinguish a syntax error from an omitted
import, and name a nested omitted module without elaborating its code.
Live regression cases also refuse a glob configuration before building and
verify that an executable non-surface module never runs at the challenge stage.
The latter first demonstrates the fixture's marker under an unprotected
challenge build, then disables only the TOML allow-list for the verification run
to prove the surface-export mechanism independently prevents that elaboration.
The manifest redirect case places executable configuration at the redirected
target: verification refuses `subDir` before building and leaves its marker absent.
An unprotected control confirms that the same target configuration would execute.
Additional live cases accept a dependency-free manifest generated by installed
`lake update` without hand edits, and reach comparator acceptance with a real
local Git dependency whose configuration is `lakefile.lean`, observing the
compiled configuration cache. A direct Lake manifest-name probe checks that
ordinary and guillemet names compute the same directories as the kernel.
Ambiguous numeric names and an extra sibling directory are refused before
their marker-writing configurations can run.

**Sandboxed run with dependencies: not yet verified by execution.** On a Linux
host, verify it as follows, without downloading or installing dependencies:

1. Use a nonprivileged account with a working `bwrap` and an already-installed
   comparator toolchain. Put its `bin` on `PATH` and set `ELAN_HOME` as needed.
2. Prepare clean, revision-pinned Git packages (including transitive entries)
   in an uncovered cache such as `/opt/proof-packages`. Ensure the resolved
   packages directory and package targets are outside the covered paths above.
3. In a disposable research pack, prepare a reviewed challenge that imports one
   dependency and a solution that proves it. Use the minimal TOML configuration
   above, explicit `packagesDir = ".lake/packages"` in the manifest, matching
   Git requirements/revisions, all surface/manuscript hashes and a different-vendor
   review with `no_auto_bound_implicits: true`.
4. Run `python3.11 scripts/proof_ladder.py --repo-root <pack> verify --claim
   <claim_id> --packages-dir /opt/proof-packages`. Require exit 0,
   `result: pass`, `isolation: comparator_sandbox`, the surface export hash,
   `skipped` challenge steps, and success from all other steps and kernels.
5. Run `python3.11 scripts/proof_ladder.py --repo-root <pack> check` without
   `--allow-advisory`. Require exit 0. Change a dependency source and repeat
   verification; require `dependency_modified` before building. Point a packages
   symlink at a cache under `/home`, `/tmp` or `/var`; require
   `packages_unreachable_in_sandbox` before building. Preserve the command output
   and verification JSON as host evidence.

```sh
ELAN_HOME="$HOME/.local/share/elan" PATH="$HOME/.local/share/elan/bin:$PATH" \
  PYTHONDONTWRITEBYTECODE=1 python3.11 -m unittest discover -s tests -p "test_m8_proof_ladder.py"
```

## Decision record

The toolchain file is part of the statement surface and must name a released
toolchain. Locally linked and overridden toolchains are refused. This was the
owner's instruction in the previous round.

What the build tool may write during the challenge build is the allow-list of
path shapes under `.lake/` stated above. Everything else in the surface tree
must come out as it went in; copied reviewed files have no write exemption.

Every file that takes part in the challenge stage is either reviewed content,
hashed into the statement surface the review binds to, or pinned content inside
a dependency checkout that was verified clean at its manifest revision. No
setting in a reviewed file may make the build tool load anything else.

The first design scanned source text for admitted steps and extra axioms and
matched theorem names textually. Adversarial review found evasions in two
successive rounds. On 2026-11-24 the owner replaced that approach with the
Lean toolchain comparator. It establishes at kernel level that each named theorem
has the reviewed statement, depends on no axiom outside the standard three, and
is accepted by the kernel. No source-text scan is part of the certificate.

The challenge is exported in a tree containing only reviewed files and handed
to comparator as an export; comparator never builds it beside unreviewed sources.
Build configuration is reviewed content restricted by a real TOML parser to an
allow-list. Projects needing additional features keep a separate, minimal level
four configuration. Automatic variable binding is off by configuration, and the
reviewer attests that no surface file turns it back on.
The manifest has its own JSON allow-list, package paths must resolve to the
verified checkouts, and surface hashes must survive both build and export.
The review binds both module names and the theorem list in its inventory digest.
