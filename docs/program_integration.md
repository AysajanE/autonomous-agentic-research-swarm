# Program integration

`scripts/program_integration.py` admits finished branches from their actual diffs and builds an isolated candidate. It requires Python 3.11, Git, POSIX process groups and only the Python standard library. It does not choose workstreams, resolve conflicts or publish anything. The scheduler supplies the request; the merge queue and Judge retain responsibility for landing a candidate on the base branch.

## Request and admission

`research_swarm.integration_request.v1` identifies the program, integration node, base ref, shared-surface prefixes, scope-exempt `ignore_paths`, acceptance commands and branches. Each branch supplies its node id, branch ref, allowed prefixes, dependencies on other requested nodes, and interface outputs (`artifact_id`, repository-relative `path`, expected `sha256`). See `contracts/schemas/integration_request_v1.json`.

`admit(repo, request, store=None)` resolves the base commit and each branch tip. It requires exactly one merge base between each tip and the base commit, and every merge base between a pair of tips must be an ancestor of the base commit. Multiple bases are refused as `multiple_merge_bases`; shared history beyond the base is `tips_share_history`, naming both nodes. A node takes another node's output through the artifact store, never by merging its branch. Admission records changed paths since each branch's merge base with the base, with rename detection disabled. A rename therefore exposes both its old and new paths to scope checks. An admission includes `ok`, `failures`, the resolved commits, per-branch paths/classes, and a canonical request hash binding assembly to that request.

`path_in_scope` preserves the kernel's normalization (strip whitespace, replace backslashes, remove leading `./`) and literal-prefix rule: equality with a prefix stripped of its trailing slash, or `startswith(prefix)`. Thus `src/a` permits `src/ab.py`; use `src/a/` for directory containment. Request validation and the schema reject entries in `allowed_paths`, `ignore_paths` and `shared_surfaces` that normalize to empty, including empty strings, whitespace and `./`.

A changed path must be inside allowed prefixes or the explicitly listed ignore prefixes. Ignore prefixes exempt only scope, never collision checks. Two branches cannot touch the same path, or paths where one is a directory ancestor of the other, unless **both** paths lie under declared shared surfaces. With rename detection off, path disjointness excludes conflicts between independent branches cut from the admitted base. Promised scopes alone do not prove this: the real Git diffs and history are authoritative, and assembly checks the resulting content after every merge. Disjointness between requested branches alone cannot prevent a conflict with an independently advanced base: assembly records that as `unexpected_conflict`, aborts it, and leaves the base untouched. Even a clean merge with an advanced base can fail the content invariant below. Interface hashes are checked against blobs at the resolved branch tip. If a store is supplied, each interface reference must additionally verify there by hash and size and have a filing with the same artifact id and requested program id. Identical bytes filed under another id or program do not establish publication. See [artifact store](artifact_store.md): a reference identifies bytes and deliberately contains no producer or consumer path.

Classes are assigned from changed paths and request dependencies:

1. `interface`: another requested branch depends on this node.
2. `disjoint`: no dependent branch and no shared changes.
3. `shared_surface`: any changed path lies under a shared prefix; this class takes precedence.

`merge_order(request, admission)` is topological by `depends_on`. Among currently free nodes it chooses interface, disjoint, then shared surface, breaking ties by node id. Cycles are refused. A dependency that would require a non-shared node after a shared node is refused; the scheduler must split such a request to retain the required shared-surface tail.

## Candidate assembly and record

`assemble(repo, request, admission, worktree_dir=..., branch_name=..., interpreter=None, timeout_seconds=600)` refuses failed/stale admissions and destinations inside the primary checkout or the checkout supplied as `repo`. It creates a new branch and worktree from the admitted base commit. It merges **admitted commit ids**, so later movement of a source branch cannot change the candidate. Only the named base must still resolve to its admitted commit. Each branch is merged with `--no-ff`, rename detection disabled. Shared surfaces run strictly in sequence at the end. On conflict the current merge is aborted; the failed node and all remaining nodes are `queued`. The candidate retains earlier successful merges. A non-shared conflict is an `unexpected_conflict` and explicitly states that admission should have made it impossible. No conflict is resolved automatically.

Every non-fast-forward admission rests on this invariant: **After a node's merge, the candidate differs from the candidate before it only in that node's admitted paths, and on each of those paths that is not a declared shared surface it holds exactly the node's tip content (or the path is absent in both).** Assembly compares the previous candidate to `HEAD` with rename detection off, then compares the tree entries (including blob identity and mode) at each admitted non-shared path against the node's tip. Shared surfaces permit combined content but cannot change unadmitted paths. A violation resets only the candidate to its previous commit, records `merge_outside_admitted_paths` or `merge_content_mismatch` with offending paths, and queues the failed node and remainder. Acceptance does not run. This also protects assembly of an older admission that failed to exclude shared branch history.

Acceptance runs only after all merges succeed, inside the candidate worktree. Commands are checked using the imported `gate_command_violation` from `swarm_taskfile.py`. Execution uses argv, no shell, closed stdin, and an environment containing only inherited `PATH`, `HOME`, `LANG`, `LC_ALL`, `TMPDIR` entries. Python itself can initialize locale variables on startup. `python` and `python3` are replaced with the absolute path returned by interpreter lookup, preserving symlinks so virtual environments retain their packages. The record's interpreter `path` is the executable used; `resolved_target` identifies its symlink-resolved target, and `version` comes from executing `path --version`. A timeout terminates, then kills, the entire process group, including descendants. Output is clipped to 16,000 characters. Each accepted command runs even if an earlier acceptance command failed, allowing a complete command record. The candidate tip is captured before acceptance; afterwards, a moved `HEAD` or dirty index/worktree (including untracked files) records `candidate_moved_during_acceptance`. Ignored acceptance evidence under `.swarm/` remains allowed. The argv policy is not filesystem or network confinement; acceptance scripts remain trusted repository code.

The returned `research_swarm.integration_record.v1` contains the base commit, candidate branch/tip, interpreter, merged branches with admitted tips/classes/one-based positions, command results, failures, queued node ids and `ok`. It is also written to the candidate's `.swarm/integration_record.json`. The CLI mirrors it to `--out`, which must be outside the main/supplied checkout. A candidate is not the base branch. Assembly never checks out, merges into, resets or pushes the base. It writes candidate files and shared Git worktree/ref metadata, but no files in the primary working tree. A dirty primary working tree is permitted and preserved.

## Exact Git commands

Every invocation uses this prefix (no shell, closed stdin, inherited `GIT_*` redirection removed):

```text
git --literal-pathspecs -C <repo-or-candidate> -c core.hooksPath=/dev/null <arguments below>
```

Admission and `changed_paths` use:

```text
rev-parse --verify --end-of-options <ref>^{commit}
merge-base --all <resolved-base> <resolved-tip>
diff --no-renames --name-only -z <merge-base> <resolved-tip> --
ls-tree -z <resolved-tip> -- <interface-path>
show <resolved-tip>:<interface-path>
merge-base --all <left-tip> <right-tip>
merge-base --is-ancestor <tip-pair-merge-base> <resolved-base>
```

Assembly uses:

```text
worktree list --porcelain -z
rev-parse --show-toplevel
rev-parse --verify --end-of-options <base-ref>^{commit}
worktree add -b <new-branch> <external-worktree-dir> <admitted-base>
-c merge.renames=false -c diff.renames=false merge --no-ff --no-edit --no-gpg-sign -X no-renames <admitted-tip>
rev-parse --verify MERGE_HEAD          # after a merge failure only
merge --abort                         # if MERGE_HEAD exists
rev-parse --verify --end-of-options HEAD^{commit}  # before/after merges and final tip
diff --no-renames --name-only -z <previous-candidate> HEAD --
ls-tree -z HEAD -- <admitted-non-shared-path>
ls-tree -z <admitted-tip> -- <admitted-non-shared-path>
reset --hard <previous-candidate>      # only candidate, on invariant violation
status --porcelain -z --untracked-files=all  # after acceptance
```

Git does not create a merge commit when a tip is already an ancestor of the candidate (the already-up-to-date case). Assembly records `merge_failed` and queues that node and the remainder rather than claiming a merge commit exists. Normal divergent workstream tips receive merge commits. The tested directory move plus addition remains at the addition author's `d/new.txt` path, rather than being relocated by directory rename inference. Git identity must be configured by the caller; operational Git failures report `git_error` before candidate creation or `merge_failed` in an existing candidate. There is no network command and no push.

## CLI

```text
python3.11 -B scripts/program_integration.py admit --repo DIR --request FILE [--store DIR]
python3.11 -B scripts/program_integration.py assemble --repo DIR --request FILE --admission FILE --worktree-dir DIR --branch NAME --out FILE
```

Admission JSON goes to stdout; save it outside the checkout. Assembly JSON goes to stdout and `--out`. Non-ok records and refusals exit nonzero. A precondition refusal raises `IntegrationError` in the API; merge/acceptance failures return a non-ok durable candidate record.

## Refusals and failure records

| Code | Rule |
| --- | --- |
| `scope_violation` | Real changed path outside allowed and ignore prefixes. |
| `scope_collision` | Equal or nested touched paths across branches, without both paths on shared surfaces. |
| `multiple_merge_bases` | A tip has more than one merge base with the admitted base. |
| `tips_share_history` | A merge base of two tips is not an ancestor of the admitted base; names both nodes. |
| `interface_hash_mismatch` | Interface is missing, not a regular blob, or has different bytes. |
| `interface_not_published` | Supplied store cannot verify the reference or has no matching artifact/program filing. |
| `invalid_request` | Wrong request shape, unknown dependency, invalid interface path/hash, duplicate node id or a prefix that normalizes to empty. |
| `dependency_cycle` | No topological ordering exists. |
| `shared_surface_dependency` | Dependencies force a non-shared branch after a shared one. |
| `admission_failed` | Assembly given a failed admission. |
| `admission_request_mismatch` | Request differs from the admitted request. |
| `worktree_inside_checkout` | Candidate directory or CLI output resolves inside the main/supplied checkout. |
| `base_moved` | Base ref no longer resolves to the admitted base commit. |
| `shared_surface_conflict` | Shared merge conflicted; aborted, remainder queued. |
| `unexpected_conflict` | Non-shared merge conflicted despite admission; aborted, remainder queued. |
| `merge_failed` | Git merge failed without an active merge to abort, or created no required merge commit because the tip was already integrated. |
| `merge_outside_admitted_paths` | Merge changes an unadmitted path; candidate reset, offending paths recorded, failed/remainder queued. |
| `merge_content_mismatch` | An admitted non-shared path differs from its tip entry; candidate reset, offending paths recorded, failed/remainder queued. |
| `candidate_moved_during_acceptance` | Candidate HEAD moved or index/worktree is dirty after acceptance. |
| `acceptance_command_rejected` | Imported gate argv rule rejected the command; no process launched. |
| `acceptance_failed` | Acceptance exited nonzero. |
| `acceptance_timeout` | Acceptance exceeded its per-command timeout; process group killed. |
| `acceptance_execution_error` | Acceptance executable could not start. |
| `invalid_timeout` | Timeout is not positive. |
| `interpreter_unavailable` | Interpreter cannot be found or queried successfully. |
| `git_error` | Git operation failed outside a recorded merge. |
| `io_error` | CLI JSON/filesystem failure without another code. |

## Enforcement boundary

All named tests are in `tests/test_m10_store_integration.py`; no models or network are used.

| Enforced property | Test |
| --- | --- |
| Positive empirical/modeling/hybrid candidates, four merge commits, interface first, shared last, acceptance cwd, stdin/env, preserved dirty primary checkout/HEAD/base tip | `IntegrationTests.test_positive_per_mode` |
| Literal prefix semantics including `src/a` versus `src/ab.py` | `test_path_scope_table` |
| Real scope including both sides of renames | `test_scope_violation`, `test_rename_out_of_scope` |
| Equal and file/directory path collisions | `test_path_collision`, `test_file_directory_collision` |
| Independent branch history and a unique merge base with the base | `test_tips_share_history`, `test_multiple_merge_bases` |
| Each merge preserves earlier unadmitted content and matches non-shared tip content, with candidate-only rollback and queueing | `test_merge_revert_cannot_undo_earlier_node`, `test_merge_content_matches_tip` |
| Declared shared content may combine cleanly | `test_shared_surface_content_can_combine` |
| Interface byte hashes and artifact/program-specific publication | `test_interface_hash_mismatch`, `test_interface_not_published`, `test_interface_requires_matching_filing` |
| Executed interpreter preserves a symlink; its real target is recorded separately | `test_interpreter_symlink_is_executed` |
| Candidate commit captured before acceptance; moved commit, tracked/index changes and untracked files fail | `test_candidate_moved_during_acceptance` |
| Empty normalized scope/ignore/shared prefixes rejected by code and schema | `test_empty_normalized_prefixes` |
| Acceptance result and exact gate rule, including version-qualified Python rejection | `test_acceptance_failed`, `test_gate_command_rejected` |
| External worktree, successful admission and unmoved base required | `test_worktree_inside_checkout`, `test_failed_admission`, `test_base_moved`, `test_deleted_base_is_base_moved` |
| Shared conflict aborted, prior candidate retained, failed/remainder queued | `test_shared_surface_conflict` |
| Directory rename inference disabled for merge and diff | `test_directory_rename_does_not_relocate_addition` |
| Ignore prefixes exempt only listed scope paths, never collisions | `test_ignore_only_listed_prefixes`, `test_ignored_paths_still_collide` |
| Dependencies are acyclic and shared work can remain last | `test_dependency_cycle`, `test_shared_surface_dependency` |
| Request binding and frozen source tips | `test_admission_request_mismatch`, `test_moved_branch_uses_admitted_tip` |
| Process-group timeout including a child ignoring SIGTERM | `test_timeout_kills_process_group` |
| Exact argv/env/stdin spawn contract | `test_acceptance_spawn_contract` |
| Free-node interface priority | `test_free_interface_precedes_free_disjoint` |
| Unexpected conflict with an advanced base is aborted and recorded | `test_unexpected_conflict` |
| Already-integrated tip cannot claim a merge commit | `test_already_integrated_tip_cannot_claim_merge_commit` |
| Make commands and output clipping | `test_make_acceptance`, `test_clipped_command_output` |
| CLI admission, assembly and output record | `test_cli_admit_and_assemble` |

| Only recorded | Owner |
| --- | --- |
| Program/node ids, requested dependencies, declared shared surfaces | Scheduler chooses the integration request. |
| Interface artifact ids and optional store publication | Caller chooses artifacts; store verification checks bytes, not scientific validity. |
| Interpreter identity/version, command output and candidate commit | Evidence for Judge review; this module grants no scientific approval. |

| Deferred | Due point |
| --- | --- |
| Directory artifacts, remote sync, pointers to external stores | Portfolio data plane, M12. |
| Label derivation over store records | Wiring the fabrication-firewall gate. |
| Choosing streams, conflict resolution, landing on the base, release approval | Scheduler, responsible owner, merge queue and Judge respectively, before landing/release. |
| Live runtime and confinement proof | Runtime integration before unattended execution; these tests are local offline Git/store evidence. |
