# Program graphs and workstream briefs

This interface describes an offline research program in any of the three modes.
It validates declarations and renders prompts. It does not launch a session,
run acceptance commands, store artifacts, merge candidates or approve a graph.
The scheduler must refuse a graph with any validation failure before launch.

## Files and APIs

`scripts/program_graph.py` exports `load_policy`, `load_graph`, `load_template`,
`required_template_nodes`, `dependencies`, `scopes_overlap`, `node_binding`,
`validate_graph`, `kernel_template_path`, `ready_nodes` and `parallel_plan`. The two loaders read JSON,
including template files with a `.yaml` extension. `validate_graph` returns a
list of failures; an empty list means valid against the caller's trusted template.
Pass that template as `template_path`; without it the returned failure has
`code: "template_floor_unchecked"` and `template_floor: "unchecked"`.
Failures have `code`, `node` and
`detail`; artifact failures use the artifact id in `node`. Scope conflicts give
the second node and both prefixes in `detail`. Brief failures also give `section`.

`contracts/execution/routing/policy.json` contains aliases, backend membership,
role permissions and the principal's default effort. Its sibling `manifest.json`
contains `path` and `sha256`, calculated over the policy's exact bytes.
`load_policy` checks that pin and validates the routing schema before returning
the policy dictionary. It raises `PolicyError` on a mismatch or invalid policy.
Changing whitespace changes the pin. Backend alias membership must be unique.

Both validators use only the standard library. The private schema evaluator
implements the vocabulary actually used in the two shipped JSON schemas:
local references, types, constants, enums, patterns, minimum sizes/values,
unique items, properties, required keys, additional properties, alternatives,
conjunction, negation and conditionals. It is not a general schema engine.
When all alternatives fail, their individual diagnostics are retained alongside
`schema_any_of`, including nested missing-field codes.

## Graph fields

The complete structural contract is `contracts/schemas/program_graph_v1.json`.
Unknown fields are rejected. All top-level fields below are required.

| Field | Meaning |
| --- | --- |
| `schema_version` | `research_swarm.program_graph.v1`. |
| `program_id` | Lowercase identifier matching `^[a-z][a-z0-9_]*$`; never a task id or slash-separated ref. |
| `mode` | `empirical`, `modeling` or `hybrid`. |
| `design_lock` | Null or an object with repository-relative `path` and lowercase hexadecimal `sha256`. The lock's contents and approval are recorded here, not authenticated. |
| `template` | Repository-relative `path` and `sha256` of the JSON template floor; both must match the caller's expected kernel template. |
| `binding` | `policy_sha256` plus `roles`: every policy role maps to a `family` alias and an `effort` string or null. The first permitted family is the policy default. |
| `envelope` | `max_tokens` and `max_spend_usd`, each a number or null. Null means no declared bound. |
| `limits` | Positive integers `max_parallel`, `max_awaiting_review`, `max_attempts`. Recorded for the scheduler. |
| `shared_surfaces` | Valid repository-relative path prefixes on which unrelated nodes may overlap. They still run in separate waves. |
| `external_inputs` | Objects with unique `artifact_id`, lowercase hexadecimal `sha256` and nonempty `description`. An external input cannot also have a graph producer. |
| `nodes` | Nonempty list of nodes with unique ids. |

Every artifact id, including external inputs and verification targets, matches
`^[A-Za-z0-9][A-Za-z0-9_.-]*$`. Graph strings cannot contain control characters
(C0/C1, including newlines) or Unicode line/paragraph separators. The renderer
checks this again even when called directly, so declarations cannot forge
additional kernel context lines.

Each node has the following fields. Fields are required unless noted.

| Field | Meaning |
| --- | --- |
| `node_id` | Same identifier grammar as `program_id`. |
| `kind` | `workstream`, `synthesis`, `verification` or `integration`. |
| `role` | A policy role; required for model nodes and forbidden for integration. |
| `family`, `effort` | Optional overrides of that role's frozen binding. An explicit null effort overrides the binding; an absent effort inherits it. Forbidden for integration. |
| `template_node` | Null for an added node, or `{program_id, node_id}` naming a template node. |
| `task_kind`, `kernel_role` | Required when mapped to a template; must equal its `task_kind` and `role`. These are distinct from model routing roles. |
| `brief` | Repository-relative Markdown file; required for model nodes and forbidden for integration. |
| `allowed_paths` | Nonempty, unique path prefixes; required for model nodes and forbidden for integration. |
| `base` | `"program"` or `{"integration": "node_id"}`. The latter uses that integration candidate as the workspace base. |
| `inputs` | List of `{artifact_id, edge, requires_verified}`; `edge` is `evidentiary` or `context`. Both edge kinds create dependencies. |
| `outputs` | List of `{artifact_id, path}` with optional `verdict: true`. Artifact ids have exactly one producer. An empty output list is structurally allowed. |
| `depends_on` | Unique node ids adding ordering edges. |
| `verifies` | Nonempty unique artifact ids, required only for verification. Targets need a model-backed graph producer; external inputs have no independently checkable author backend here. |
| `integrates`, `acceptance` | Required only for integration: nonempty unique node ids and offline acceptance commands. |
| `envelope` | Session `max_tokens` and `max_spend_usd`, each a number or null. This is rendered as declared; no implicit inheritance or budget enforcement. |
| `isolation` | `none` or `confined`, recording the requested isolation. |
| `sublanes` | Nonnegative integer specifying the session's breadth allowance; zero for synthesis and verification. |
| `priority` | Integer; higher priorities sort first, then lexical node id. |

## Dependencies, readiness and parallelism

Dependencies are derived from the producer of every input, explicit `depends_on`,
the producer of every verified artifact, every `integrates` node and the
integration named in `base`. External inputs have no producing node.
Cycles are rejected. A parallelism declaration is deliberately absent.

`ready_nodes(graph, states, artifacts)` is pure. State names are `pending`,
`running`, `collecting`, `complete`, `failed`, `blocked`, `refused` and `stalled`.
Only a pending node whose dependencies are all complete can be ready. Every
input must be available and unflagged. Missing records fail closed. An input
with `requires_verified` needs `verified: "agree"`; null, `disagree` and
`cannot_verify` do not suffice. Synthesis and integration also require agreement
for any consumed artifact with an attached verification node. Integration's
implicit inputs include all outputs of its `integrates` nodes. Merely completing
the verifier does not stand in for the artifact's verdict.

`parallel_plan` computes longest dependency depth and greedily packs each depth
into pairwise disjoint waves in priority/id order. It does not enforce capacity
or budget limits. Its `serialized` list includes every overlapping node pair,
the overlapping prefix pairs and either `scope_overlap` or `dependency` as the
reason. Shared surfaces permit a graph, not concurrent writes.

For example, each fixture has four initial workstreams: `alpha`, `beta`, `gamma`
and `breadth`. `beta` and `gamma` both own `work/shared/`, declared shared.
The first wave is `[alpha, beta, breadth]`, followed by `[gamma]` at the same
depth. `verify` reconstructs `alpha_result`; `synthesis` consumes all four
results plus its verdict. `integrate_first` combines the first phase. `delta`
starts from that candidate, then `integrate_second` integrates the second phase
using the first candidate as its base. The full waves are:

```json
[["alpha", "beta", "breadth"], ["gamma"], ["verify"], ["synthesis"],
 ["integrate_first"], ["delta"], ["integrate_second"]]
```

The serialized pair is `beta`/`gamma`, with the two `work/shared/` prefixes
and reason `scope_overlap`. The three mode fixtures use the same abstract
topology; each pins its own template and names only an invented arrangement.

## Scope safety

Normalize whitespace, backslashes and leading `./` as the existing kernel does.
Reject absolute paths, parent components, empty or whole-repository scopes,
home-relative paths, drive-qualified paths and ambiguous empty/interior dot
components. Paths remain plain prefixes, not globs. Outputs must fall under an
allowed prefix (or equal that prefix without its trailing slash).

Two scope lists overlap if a prefix in either starts with one in the other.
Thus `src/a` overlaps `src/ab/`, while `src/a/` does not overlap `src/ab/`.
This intentionally over-detects: the existing write rule permits the former
prefix to write inside the latter. Treating these as independent would be unsafe.
Related nodes may overlap because dependencies serialize them. Unrelated nodes
may overlap only if their common region (the longer normalized prefix) is inside
a shared surface: the region must start with the normalized shared prefix.
Unlike an output path, a scope region cannot use trailing-slash equality:
`work/shared` is not contained in `work/shared/`, because it also grants writes
under `work/sharedX/`. They remain separated in the plan even then.

## Template floor and routing

`validate_graph(..., template_path=...)` requires a trusted expectation supplied
by the caller, rather than trusting the graph to choose its own floor. Both the
graph's template path and hash must match it (`template_not_kernel_template`).
The CLI resolves `contracts/program_templates/<mode>.yaml` under `--repo`;
`--template`, if supplied, must resolve to that same path. An API call without
an expectation returns `template_floor_unchecked` marked `template_floor:
"unchecked"`; this is a failure, never launch approval. At scheduler wiring,
the scheduler must resolve and pass the kernel's mode template before using a
graph or rendering any prompt. Fixture callers pass their fixture template
explicitly; fixture graphs are not bound to the shipped templates.

The graph pins exact template bytes. Every required node in every template
program must have a graph node carrying its mapping and producing its declared
artifact. For every represented downstream template artifact, its graph producer
must follow the producer of each upstream template artifact, directly or
transitively. Mapped task kind and kernel role must match. Added nodes with null
mapping are welcome; the template is a floor rather than a closed list.
An omitted optional upstream node creates no ordering obligation; once its
artifact has a graph producer, its downstream ordering is checked.

The policy groups families into backends: `fable`, `opus` and `sonnet` share
`claude`; `codex` and `grok` each have their own backend. Independence is at the
backend boundary. In particular, two different families in `claude` do not
independently verify one another.

| Rule | Protection |
| --- | --- |
| Frozen policy hash and a binding for every policy role | Detect routing drift before execution. |
| Role/kind/family permissions | Keep breadth, ownership, verification and judgment in their declared roles. |
| Principal uses exactly the policy default family and effort, including overrides | Prevent cost or availability from silently weakening synthesis; effort is policy data, never hardcoded in implementation. |
| Synthesis is principal with zero sub-lanes | Preserve single-context judgment. |
| Any codex-backed binding or override has null effort | Keep model/effort flags out of the later Codex-tool call. This lane makes no tool call. |
| Verifier backend differs from every artifact's author backend | Prevent same-backend self-verification. |
| Verification has zero sub-lanes and exactly one verdict-marked output | Give the later artifact layer one verdict interface. Additional unmarked outputs are allowed. |
| Every breadth output is explicitly consumed by a non-breadth model role | Keep breadth results upstream of stronger judgment. Integration alone is not a stronger model. |

## Briefs and rendering

The first line must be `# Workstream brief: node_id` with the actual node id.
Exactly these second-level sections appear once, in order:

1. `Goal`: the workstream's result.
2. `Context`: every input artifact id, plus the design-lock sha256 if present.
3. `Allowed paths`: backticked paths exactly matching the node's paths.
4. `Constraints`: execution and scientific boundaries.
5. `Non-goals`: explicit exclusions.
6. `Done`: inline backticked acceptance commands, one per bullet; no fenced blocks.
7. `Evidence obligations`: one row per output, naming its artifact id and path
   together, conventionally in a bullet with a backticked artifact id and path.

All sections need content. Backticked evidence spans identify artifact ids and
their declared output paths; references to other known graph artifacts are also caught.
Acceptance commands use the existing `gate_command_violation` function, with
`NETWORK_COMMAND_TOKENS` as an additional offline restriction. These are imported,
never copied. Interpreter spelling must obey that shared rule; fixture commands
use `make gate`. Commands are inspected, not executed.

The family suffix rule is case-insensitive: a policy alias preceded by the start
of text or a character outside ASCII letters and digits (`(?<![A-Za-z0-9])`), immediately
followed by zero or one of `-`, `_`, `.` and then an ASCII digit, is forbidden.
The diagnostic captures the remaining word/dot/hyphen suffix. Whitespace between
alias and digit is allowed, so a family followed by a sub-lane count is valid.
An underscore-joined vendor prefix does not hide a version suffix.
Tests construct forbidden examples at runtime; no versioned family is stored.

`lint_brief(text, node, graph)` reads aliases from the installed routing policy;
its signature has no repository argument. `render_brief` uses the explicitly
supplied policy for lint and binding resolution. A caller validating an alternate
repository should keep that repository's alias vocabulary aligned with the
installed policy. Graph validation always verifies the repository's policy pin.

Every caller of `render_brief` must first call `validate_graph` with the trusted
kernel template and refuse all failures. The render CLI does this before writing
anything, returning graph validation failures unchanged; existing output files
remain intact on failure. Direct rendering is not a substitute for graph validation.

`render_brief` refuses lint failures with `BriefIncompleteError`. `input_refs`
maps each artifact id to `{sha256, path}`; both are required. Hashes must be
lowercase hexadecimal SHA256 strings, and paths are local materialized paths
without control characters or line separators (including any unused reference).
An external input reference's hash must equal the graph's pinned sha256.
The renderer keeps the brief unchanged, appends `## Kernel context` with program,
node, kind, resolved role/family/effort, breadth allowance and family, input ids,
hashes, edge kinds and paths, outputs and session envelope; then each extra block
verbatim; then the charter verbatim, last. It checks required facts and unresolved
brace tokens across the full result. Returned hashes cover the original brief,
original charter and exact final prompt bytes. It does not substitute tokens.

## Failure codes

Structural failures name a schema location in `node`. Semantic failures name a
node, artifact, role or contract. Each row below has an exercised witness in this
lane; table-driven witnesses use the code itself as their subtest label.

| Graph/policy code | Rule | Test |
| --- | --- | --- |
| `schema_required` | Required field absent, including conditional fields | `test_schema_required_keys_and_enums` |
| `schema_enum` | Out-of-enum value | `test_schema_required_keys_and_enums` |
| `schema_type`, `schema_pattern`, `schema_minimum`, `schema_additional_property`, `schema_forbidden` | Types, identifier grammar, bounds, known fields and kind-specific fields | `test_structure_types_ids_and_unknown_properties` |
| `policy_manifest_mismatch`, `template_changed` | Exact pinned bytes changed | `test_policy_manifest_and_template_changes` |
| `policy_manifest_invalid` | Routing manifest must be an object | `test_malformed_policy_manifest_cli` |
| `policy_invalid` | Invalid schema, ambiguous backend alias or unknown family | `test_policy_validation_and_owner_editable_effort` |
| `policy_unreadable`, `template_unreadable` | Missing or unreadable contract | `test_template_and_policy_read_failures` |
| `template_mode_mismatch` | Wrong mode template | `test_template_mode_and_transitive_order` |
| `template_not_kernel_template`, `template_floor_unchecked` | Expected kernel floor path and hash; missing expectation is unchecked and fails | `test_kernel_template_expectation_and_unchecked_floor` |
| `graph_string_invalid`, `artifact_id_invalid` | Single-line graph strings and single-token artifact ids; schema also enforces the id pattern | `test_artifact_id_grammar_and_context_controls` |
| `duplicate_node_id` | Node ids unique | `test_graph_rejection_table` |
| `duplicate_artifact`, `duplicate_external_input`, `external_artifact_produced` | Artifact identity has one source | `test_graph_rejection_table` |
| `input_unresolved`, `dependency_unknown`, `verification_target_invalid`, `integration_target_invalid`, `base_not_integration` | All targets resolve with the required semantics | `test_graph_rejection_table` |
| `dependency_cycle` | Derived graph acyclic | `test_graph_rejection_table` |
| `invalid_scope`, `invalid_path`, `output_outside_scope`, `undeclared_scope_overlap` | Scoped writes and valid relative paths | `test_graph_rejection_table` |
| `role_binding_missing`, `unknown_role`, `role_kind_not_permitted`, `family_not_permitted`, `policy_binding_mismatch` | Frozen permitted routing | `test_graph_rejection_table` |
| `principal_downgraded`, `synthesis_role_invalid`, `synthesis_sublanes_forbidden` | Principal and synthesis constraints | `test_graph_rejection_table` |
| `codex_effort_forbidden` | Null effort for codex-backed role/node | `test_graph_rejection_table` |
| `verifier_not_independent`, `verification_verdict_invalid`, `verification_sublanes_forbidden` | Independent verifier with one verdict and no fan-out | `test_graph_rejection_table` |
| `breadth_output_final` | Stronger model consumes every breadth output | `test_graph_rejection_table` |
| `required_template_node_missing`, `template_order_violated`, `template_node_unknown`, `template_task_kind_mismatch`, `template_kernel_role_mismatch` | Template floor, mappings and ordering | `test_graph_rejection_table` |
| `template_order_violated` | Omitted optional upstream is skipped; present optional upstream is ordered | `test_optional_template_upstream_may_be_omitted` |
| `integration_acceptance_invalid` | Integration commands use the shared offline command rule | `test_graph_rejection_table` |
| `brief_missing` | Brief exists | `test_graph_rejection_table` |
| `brief_not_utf8` | Brief must decode as UTF-8, in graph and brief CLIs | `test_non_utf8_brief_cli` |
| `artifact_record_invalid` | Ready CLI requires artifact objects with boolean availability/flag and a known verdict or null | `test_malformed_artifact_record_cli` |
| `command_error` | CLI cannot load or explain its requested input | `test_command_line_json_and_exit_status` |

Additional schema diagnostics are `schema_const`, `schema_min_length`,
`schema_min_properties`, `schema_min_items`, `schema_unique_items` and
`schema_any_of`. They correspond directly to schema constraints; their dedicated
witnesses are in `test_additional_schema_diagnostics`.

| Brief code | Rule | Test |
| --- | --- | --- |
| `brief_heading_invalid` | Exact first line and node id | `test_brief_rejection_table` |
| `brief_section_missing`, `brief_section_repeated`, `brief_section_order`, `brief_section_unknown`, `brief_section_empty` | Fixed, nonempty, ordered section set | `test_brief_rejection_table` |
| `brief_placeholder` | No TODO/TBD, unresolved brace token or angle placeholder | `test_brief_rejection_table` |
| `brief_paths_widened`, `brief_paths_narrowed` | Exact backticked allowed paths | `test_brief_rejection_table` |
| `brief_input_missing`, `brief_design_lock_missing` | Context identifies inputs and design pin | `test_brief_rejection_table` |
| `brief_command_missing`, `brief_command_invalid`, `brief_command_network` | Backticked offline acceptance commands | `test_brief_rejection_table` |
| `done_fenced_block` | No backtick or tilde fenced blocks in Done | `test_brief_rejection_table` |
| `brief_output_missing`, `brief_output_unknown` | Evidence names exactly the produced interfaces | `test_brief_rejection_table` |
| `brief_family_version` | Alias-only family naming | `test_family_alias_suffix_rule` |
| `brief_command_error` | Brief CLI input/render failure | `test_brief_cli_failure` |

## Enforcement boundary

Only the properties exercised by the named tests below are claimed as enforced.
Fixtures and unit tests establish deterministic interface behavior, not live
research quality or actual isolation.

| Enforced here (test) | Recorded here | Deferred; due point |
| --- | --- | --- |
| Three mode graphs, clean briefs, added floor nodes, parallel workstreams (`test_fixture_programs_and_added_floor_node`) | Question and mode | Scientific design validity and approval; before confirmatory execution. |
| Graph structure and schema agreement (`test_schema_required_keys_and_enums`, `test_structure_types_ids_and_unknown_properties`, `test_additional_schema_diagnostics`) | Program/node ids and interfaces | Task generation and branch/claim interoperability; scheduler/wiring before first launch. |
| Caller-supplied expected template path/hash, mappings and transitive floor (`test_kernel_template_expectation_and_unchecked_floor`, `test_graph_rejection_table`, `test_template_mode_and_transitive_order`, `test_optional_template_upstream_may_be_omitted`, `test_shipped_template_loader`) | Template bytes and mappings; no expectation is explicitly unchecked | Scheduler must pass the kernel mode template at wiring; template lane updates shipped floors before real programs use them. |
| Policy pin, role permissions, independence and effort rules (`test_graph_rejection_table`, `test_policy_manifest_and_template_changes`, `test_policy_validation_and_owner_editable_effort`) | Family aliases and effort | Alias resolution to actual runtime, CLI versions and per-artifact author record; launch and collection. Binding amendments require governance at mutation time. |
| Prefix overlap and shared-surface serialization (`test_scope_prefix_table_and_shared_serialization`) | Allowed scopes, shared surfaces and bases | Enforced filesystem confinement, workspace creation and integration merges; workspace/launch and merge time. |
| Pure readiness and priority (`test_ready_nodes_table`) | Declared verdict, availability and flag state supplied by caller | Artifact storage, content verification, attached verdict production and invalidation; collection before readiness is trusted. |
| Brief lint, safe context strings, pinned external reference hashes, required facts and final charter; render CLI validates the graph (`test_brief_rejection_table`, `test_family_alias_suffix_rule`, `test_render_facts_hashes_and_charter`, `test_artifact_id_grammar_and_context_controls`, `test_render_rejects_external_hash_contradiction`, `test_render_cli_validates_before_writing`) | Design pin, declared evidence, session envelope, isolation and sub-lane count | All direct render callers validate first at scheduler wiring. Authenticating locks and actual input bytes, executing acceptance, enforcing envelopes, isolation and fan-out; prelaunch/runtime/collection respectively. |
| JSON CLI success/failure, malformed-input diagnostics and temporary render output (`test_command_line_json_and_exit_status`, `test_brief_cli_failure`, `test_malformed_policy_manifest_cli`, `test_non_utf8_brief_cli`, `test_malformed_artifact_record_cli`) | `max_parallel`, review queue and attempt limits | Actual scheduling, capacity, spend and retries; scheduler before admitting a session. |

## Commands

Run from the repository root; commands emit JSON and return zero only without
failures. `--repo` defaults to the current directory. The graph CLI always uses
the repository's kernel mode template; `--template` can only name that same file.
`--no-briefs` skips brief checks
only; it is an inspection option, not permission to launch.

```sh
python3.11 scripts/program_graph.py validate --program PATH_TO_KERNEL_BOUND_GRAPH
python3.11 scripts/program_graph.py plan --program PATH_TO_KERNEL_BOUND_GRAPH
python3.11 scripts/program_graph.py explain --program PATH_TO_KERNEL_BOUND_GRAPH --node NODE_ID
python3.11 scripts/workstream_brief.py lint --program tests/fixtures/m10_graph_briefs/empirical/program.json --node alpha
```

`ready --program FILE --state FILE` takes a JSON object containing `states` and
`artifacts` mappings in the shapes described above. `render --program FILE
--node ID --inputs FILE --charter FILE [--extra FILE]... --out FILE` writes the
exact prompt to the requested destination and emits its hashes as JSON. Use a
temporary destination for validation; rendering itself never launches anything.
For fixture inspection in Python, explicitly pass its independent fixture floor:
`validate_graph(graph, repo=repo, template_path="tests/fixtures/m10_graph_briefs/empirical/template.yaml")`.
