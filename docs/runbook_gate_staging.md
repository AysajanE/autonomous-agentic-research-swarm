# Gate staging and disclosure

Run `make gate` during ordinary work. Each result has `stage_status` (`due` or
`not_yet_due`) and a machine-readable `due_when`. The printed summary counts
successful due checks, successful deferred checks, and failures separately, then
lists every deferred check and its condition. A deferred check still validates
any evidence already supplied; staging never excuses malformed evidence.

| Gate | Deferred obligation | Becomes due |
|---|---|---|
| `prereg_conformance` | A locked hypothesis or modeling proposition has no reported outcome yet | A linked testing task reaches `done`; only if no task links that hypothesis, any non-exempt analysis task reaches `done`; reporting starts; release refuses every remaining deferral |
| `statistical_reporting` | Analysis under the active analysis lock has not produced its regime manifest yet | The same completion rule over its locked hypotheses, a new estimate is registered, or reporting starts; release refuses any remaining deferral |
| `program_conformance` | Required mode-template nodes have not all been declared | Reporting starts, or release is requested |
| `program_conformance` | A required upstream node has not yet been declared | That upstream node is declared, reporting starts, or release is requested |

`State:` in the task body is authoritative, regardless of projection folder.
Reporting starts when any non-exempt task with kind `writing`/`manuscript`
(or node `results`, `exhibits`, `claims_map`, or `compliance_package`) leaves `backlog`.
Both `hypothesis_ids` and scalar `hypothesis_id` links are accepted. Historical tasks
are exempt only while their bytes match the historical-exemption ledger.
Missing, unreadable or ambiguous tree evidence makes the gates due.
The templates are required floors: additional nodes and programs are permitted;
required node kinds, roles, workstreams and dependency edges remain enforced.

For a release check, run `python3.11 scripts/quality_gates.py --release`.
`gate_release_readiness(results)` rejects every failing or deferred result and
names each gate. The existing
`gate_program_conformance(release_perimeter=True)` entry point also applies this
full-suite check, so the release assembler refuses failing and deferred work,
including due hypotheses without outcomes. Its required list explicitly includes
`prereg_conformance` and `statistical_reporting`; `--allow-gate-failures` cannot
bypass the program perimeter. Completion cannot weaken release requirements.

## Decision record

- **A gate reads only evidence that travels with the tree.** Outcome and
  statistical-reporting stages use task state, kind, exemptions, hypothesis links
  and reporting-stage evidence in committed files; the machine-local event journal
  never triggers a stage. A hypothesis outcome is due when a linked task is done;
  only if no task links that hypothesis does any done, non-exempt analysis task
  make it due. Statistical reporting uses the same rule over its locked hypotheses.
  Reporting makes both due; unreadable or malformed tree evidence makes them due.
  The same commit must give the same stage results in a primary checkout, linked
  worktree and clean clone.
- **Before an active working-tree lock is committed, its boundary is HEAD.**
  Claims present at `HEAD` retain their pre-lock rules, giving the same eligibility
  before and after committing the lock on top of that commit.
- **At release nothing is deferred and nothing is failing.** The release
  perimeter fails if any gate in the full set is not ok, or reports
  `not_yet_due`, whichever command or assembler asks. Completing work can never
  make a release easier to pass than leaving it undone.

## Lock activation

The starter file is `docs/prereg/analysis_plan.lock.md`. Review its statistical
choices and add hypotheses before activating it. The exported function
`quality_gates.validate_analysis_lock_body(body, repo=repo)` returns a list of
failures, empty on success. It validates the fenced `statistical_reporting`
object and duplicate hypothesis IDs using the active gates' body checks.
Outcomes, claims and generated artifacts remain downstream stage obligations.
The runtime must call it before
writing an activation or amendment; rejected drafts must consume no amendment.

Content-identical claims in a committed pre-lock snapshot retain their earlier
statistical-reporting rules. The gate reports `registered_before_lock`, the
rule set and the evidence commit for each such claim. The first activation is
the cutoff; amendments do not renew it. The gate walks the lock's full history,
including all merge parents, and requires a locked snapshot whose commit is an
ancestor of every other locked snapshot's commit. If independent copies provide
no such common registration commit, no claim is grandfathered. Registration commits
must be ancestors of that boundary; committer dates cannot establish ordering.
When no commit records an activation yet, claims present at `HEAD` are the pre-lock
claims. A caller-supplied date
alone is insufficient, and changed or newly added claims follow the active
lock. The independent claim-ledger gate continues to verify their evidence.

## Disclosure regeneration and journals

Run `python3.11 scripts/generate_disclosure.py` after changing a disclosed fact.
The compliance gate regenerates this projection in memory and names that exact
command on mismatch. An unrelated heartbeat or status event needs no refresh.
The journal digest covers canonical disclosed records, sorted independently of
line order: lock events, attestations, `binding_accepted` and `binding_restored`
facts. Run manifests supply executor/model fields. The machine-local
`reports/status/binding/` directory is never read. Run manifests, reviews and
annotations retain full file-byte sha256 digests, including fields outside the
rendered summaries. Only the journal uses a projection digest, excluding transport
timestamps and unrelated events. Regeneration migrates the reference disclosure.
Malformed journal lines produce a named `journal_malformed` compliance failure;
the suite continues and release is refused.

The compliance journal is `reports/status/events/events.jsonl`. It is machine-local
runtime state (`swarm_events.is_kernel_runtime_path`) and is never a stage trigger.
Its lock and amendment records supply disclosure provenance and amendment counts.
`gate_prereg_lock_coverage` still requires the active lock's matching journal
event. A clean clone or linked worktree of a locked program remains red until
that lock event is present; tree-only stage decisions do not waive this check.
Escalation delivery
uses `reports/status/events/escalations.jsonl`. Drill events use the ignored
`reports/status/drills/drill_events.jsonl`; they are never compliance evidence.
At this revision no journal file exists in the tracked reference pack; event
and escalation paths are not ignored, so a naive `git add -A` would track runtime
traffic. Ordinary appends do not invalidate the disclosure unless a disclosed
fact changes. A lock or attestation command must refresh the disclosure before
its result is ready for review.

## Interface 3.0.0 migration

Packs migrating to interface 3.0.0 must accept gate results with `not_yet_due`
and inspect their `due_when` conditions. A release refuses every deferred or
failing gate. Analysis-lock bodies must validate before activation or amendment.
The worker-invocation lane raises `contracts/kernel_interface.json` and the
reference pack's `contracts/pack.json` range to major 3 in this milestone;
the owner integrates this lane on top of that migration. This lane adds the
matching gate staging changelog entry without editing either version file.

## Integration hand-offs and limits

- The gate job needs full git history (`fetch-depth: 0`). With an active lock,
  a shallow repository reports `prereg_history_shallow`; no claims are
  grandfathered from incomplete history.
- The runtime owner must call the shared lock validator and regenerate the
  disclosure after journaled changes to disclosed facts, and commit the activated
  lock. It must separate
  machine-local event traffic from retained scientific journal records so
  ordinary commands do not dirty a tracked journal in the primary checkout.
  This lane cannot edit `scripts/swarm.py` or `scripts/swarm_events.py`.
- Scripts without a help parser are explicitly listed, with reasons, in
  `tests/test_scripts_help.py`. Every other script is exercised with `--help`
  in a fresh subprocess from a disposable repository root.

## Regression evidence

The eleven new test methods were run against the unchanged base implementation
in a disposable copy. Every method fails there; mode subtests cover empirical,
modeling and hybrid where applicable. The four missing-API errors below are
expected base failures, not passing controls.

| Method (under `tests/test_m6_gate_staging.py` unless noted) | Base failure |
|---|---|
| `test_every_result_and_summary_exposes_stage` | Stage metadata absent |
| `test_starter_validation_matches_active_gate` | Shared validator absent; starter lacks reporting object |
| `test_partial_programs_and_added_nodes_in_each_mode` | Partial programs require the entire template |
| `test_declared_required_edges_and_all_task_projections` | Correct partial edges still fail completeness; intermediate projections are ignored |
| `test_release_refuses_any_deferred_gate` | Release-readiness API absent |
| `test_hypothesis_outcomes_stage_in_all_research_modes` | Outcomes demanded at activation in all three modes |
| `test_registration_policy_requires_unchanged_committed_evidence` | Registration-policy API absent |
| `test_journal_action_is_stable_and_disclosed_fact_names_regeneration` | Unrelated journal append changes disclosure |
| `test_disclosure_canonical_order_and_projection` | Journal record order changes raw-file digest |
| `test_operated_reference_pack_outcome_transition` | Starter activation makes the suite fail |
| `test_every_script_help_in_a_fresh_subprocess` (`tests/test_scripts_help.py`) | `estimate_regimes.py --help` cannot import `inference` |

The existing empirical/modeling outcome tests now supply a completed testing
task before demanding its outcome. The existing added-program golden control
now accepts the added node while still requiring the complete template floor
under strict/reporting checks.

The round 1 regressions are in `tests/test_m6_gate_staging_round1.py`. All twelve
methods fail against the inherited, uncorrected implementation (17 failing
subtests and four expected malformed/unreadable-evidence errors).

| Review item | Regression method(s), without the `test_` prefix |
|---|---|
| 1 | `binding_baseline_is_invisible_in_primary_worktree_and_clone` |
| 2 | `release_refuses_failed_and_deferred_results_with_names`, `release_outcome_transition_reaches_all_entrypoints` |
| 3 | `kernel_completion_after_lock_makes_unlinked_outcome_due`, `scalar_hypothesis_and_untagged_reporting_are_due`, `missing_or_unreadable_stage_evidence_is_due` |
| 4 | `malformed_journal_is_a_named_failure_without_traceback` |
| 5 | `prelock_registration_uses_ancestry_for_nested_pack` |
| 6 | `interface_migration_and_decision_record_are_explicit` |
| 7 | `done_tasks_are_counted_once` |
| 8 | `lock_validator_rejects_duplicate_hypotheses_before_activation` |
| 9 | `disclosure_inventory_hashes_all_source_file_bytes` |

Round 2 regressions are in `tests/test_m6_gate_staging_round2.py`. All six methods
fail on the inherited round-1 candidate, as does the operated-reference integration
test after removing its extra lock commit. The round-1 completion and missing-evidence
fixtures now use task-tree evidence under the decision above.

| Review item | Regression method(s), without the `test_` prefix |
|---|---|
| 1 | `linked_outcomes_advance_independently`, `estimation_plan_does_not_advance_linked_hypotheses`, `unlinked_fallback_requires_non_exempt_analysis`, `journal_completion_is_not_tree_evidence_in_primary_or_clone` |
| 2 | `working_tree_lock_uses_claims_present_at_head`, `operated_reference_pack_outcome_transition` (original test file, with no lock commit) |
| 3 | `forged_identical_lock_on_branch_cannot_grandfather_claim`, plus the retained round-1 backdated-branch test |

## Release perimeter entry points

- `gate_release_readiness(results)` evaluates the supplied full set, and
  `quality_gates.py --release` supplies the complete mode union.
- `gate_program_conformance(release_perimeter=True)` checks the full template
  floor and the full collected gate set through that same readiness evaluator.
- `release_assembly._collect_stage4_gate_results` calls the program perimeter,
  the paper-registry perimeter and the replication-package perimeter.
  `assemble_release_manifest` refuses a failed program perimeter unconditionally.
  `check_release_integrity` also refuses it even when required-gate previews
  are enabled. `write_release` and the assembler CLI use these entry points;
  `bt2a_rehearsal.exercise_release_perimeter` uses the integrity check.
- Component checks remain in `check_program_conformance(..., release_perimeter=True)`
  (also used by venue compliance for declared submissions),
  `check_paper_registry(..., release_perimeter=True)` and
  `check_replication_package_audit(..., release_perimeter=True)`.
  The assembler's artifact perimeter is additionally checked by
  `validate_release_manifest` and the render-input checks. These component
  checks do not substitute for full-suite release readiness.
