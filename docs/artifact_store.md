# Artifact store

`scripts/artifact_store.py` provides a local, standard-library-only file store for Python 3.11 on POSIX. File locks are POSIX facilities. The caller must supply the store root; there is no default location.

A reference has exactly `schema_version: research_swarm.artifact_ref.v1`, `artifact_id`, `sha256` and `size_bytes`. It carries no path: the hash identifies bytes independently of the producer's worktree and the consumer's destination. The artifact id names the work product; it is not a pathname or proof of its scientific status. It must be one safe component matching `^[A-Za-z0-9][A-Za-z0-9_.-]*$`, with no separators or newlines; both reference and filing schemas enforce this, including input references.

The root must be outside every Git worktree. This separates immutable objects from branch state and permits a consumer to retrieve bytes even after the producing worktree has been removed. Keep the root on a local filesystem with POSIX locking and atomic rename semantics. This is not a sandbox against hostile filesystem mutation or filesystem administrators.

## Layout and API

```text
<explicit store root>/
  objects/sha256/<64 lowercase hex digits>   # read-only object bytes
  records.jsonl                            # append-only filing records
  records.lock                             # flock, shared readers/exclusive writers
  tmp/<temporary name>                     # in-progress writes, removed on exit
```

Constructing `ArtifactStore(root)` checks the location without creating files. Only `put` initializes the store directories. All other operations require an existing `objects/sha256` directory or refuse with `store_not_found`, creating nothing. Journal readers open the existing lock read-only.

`ArtifactStore(root).put(path, program_id=..., artifact_id=..., author=..., inputs=(), labels=None, declared_sha256=None, source_path=None)` streams the file into a temporary object, computes its hash and size, flushes and fsyncs it, then renames it under its hash and makes it read-only. Repeated bytes share one object and receive separate filing records. Publication and journal append happen under one process lock. An existing object is re-hashed before another filing is appended. The journal is flushed and fsynced; a process crash between publication and journal append can leave an unreferenced object. Garbage collection and power-loss recovery are not provided.

Each record carries program and artifact ids, size/hash, `kind: file`, repository-relative `source_path`, author, input references with `edge`, caller labels (or null), and UTC creation time. The author records `node_id`, `session_id`, `role`, `family`, `backend`, `resolved_model` and `resolved_effort`; the last two may be null. Without an explicit source path, a source in Git is recorded relative to its worktree root after resolving its parent directory, preserving the leaf for the no-follow open. A symlink alias to a worktree therefore remains valid; a source outside the reported top is refused with `source_path_outside_worktree`. Another source uses its filename. Inputs flatten the four reference fields beside `edge: evidentiary|context`. Labels have `data_origin`, `execution` and `evidential_status`; their string values are preserved without interpretation.

- `verify(ref)` re-hashes an object and checks its size; it returns its local object path.
- `verify_all()` checks every object and every journal line, returning a list of failures, empty on success. A damaged journal line does not stop inspection of later lines.
- `resolve(program_id, artifact_id)` returns filings in append order, oldest first. `record_for(ref)` filters by artifact id, hash and size across programs.
- `materialize(ref, dest, workspace=...)` verifies the stored bytes, copies into a temporary file beside the destination, verifies the copy, and publishes a read-only copy without overwriting different content. The final inode is independent of the store; an exclusive link from the temporary **copy**, followed by unlinking that temporary name, prevents accidental replacement of a concurrent destination. No link to a store object is created.
- `check_file(ref, path)` checks consumer bytes against the reference.
- `collect_outputs(store, workspace, outputs, program_id=..., author=..., inputs=..., labels=None)` files each `{artifact_id, path}` and returns references. Missing files and escapes name the artifact. The caller should retain references only after the complete call succeeds; this is not a multi-output transaction.
- `prepare_inputs(store, workspace, inputs)` consumes `{ref, materialize_as?}` and returns `{artifact_id, sha256, path}`. Its default is `.swarm/inputs/<artifact_id>/<source filename>` and must resolve strictly under the workspace's `.swarm/inputs/` directory; an escaping symlink is refused with `input_path_outside_inputs`. In Git, every destination must pass `git check-ignore -q -- <relative path>`, so prepared bytes cannot enter the consumer's branch by accident. Explicitly tracked files do not pass this check.

All destinations resolve symlinks before checking workspace containment. A file input/output symlink itself is refused. Read-only permission bits guard accidental writes, not an owner's deliberate chmod; hashes remain the integrity check after mutation.

## CLI

All commands require `--store DIR`. References use `--ref FILE`, whose contents are the reference JSON. JSON results go to stdout; failures exit nonzero with a code.

```text
python3.11 -B scripts/artifact_store.py put --store DIR PATH --program-id ID --artifact-id ID --author JSON [--inputs JSON] [--labels JSON] [--declared-sha256 HASH] [--source-path PATH]
python3.11 -B scripts/artifact_store.py verify --store DIR --ref FILE
python3.11 -B scripts/artifact_store.py verify --store DIR --all
python3.11 -B scripts/artifact_store.py materialize --store DIR --ref FILE --dest PATH --workspace DIR
python3.11 -B scripts/artifact_store.py check-file --store DIR --ref FILE PATH
python3.11 -B scripts/artifact_store.py resolve --store DIR --program-id ID --artifact-id ID
```

## Refusals

| Code | Rule |
| --- | --- |
| `store_inside_worktree` | The root resolves inside a Git worktree; error names its top level. |
| `store_not_found` | An operation other than put has no existing `objects/sha256` directory; creates nothing. |
| `declared_hash_mismatch` | Computed bytes disagree with the declared hash. |
| `store_object_corrupt` | A stored object's hash differs, or it is a symlink/non-file. |
| `store_object_missing` | The referenced object is absent. |
| `size_mismatch` | Object or consumer file size differs from the reference. |
| `file_hash_mismatch` | Consumer bytes differ from the reference hash. |
| `path_outside_workspace` | A resolved output/input/destination escapes the workspace or names its root. |
| `input_path_outside_inputs` | A default input destination resolves outside `.swarm/inputs/` or names that directory. |
| `source_path_outside_worktree` | The source parent resolves outside the worktree top when deriving its source path. |
| `destination_content_mismatch` | A destination already contains different bytes. |
| `symlink_refused` | A source file is a symlink. |
| `output_missing` | A declared output is missing or is not a regular file. |
| `input_path_not_ignored` | A Git consumer destination is not ignored. |
| `file_missing` / `not_regular_file` | A local source/check-file path is absent or not a file. |
| `invalid_reference` | Reference shape, version, hash, id or size is invalid. |
| `invalid_metadata` | Author, input edge, labels, program id or relative source path is malformed. |
| `store_record_corrupt` | Journal JSON or a swept record is malformed. |
| `store_record_missing` | A default destination cannot be determined because the reference has no filing. |
| `io_error` | CLI filesystem/JSON failures without a more specific code. |

## Enforcement boundary

Test names below belong to `tests/test_m10_store_integration.py` and run offline in temporary directories.

| Enforced property | Test |
| --- | --- |
| Round trip in empirical, modeling and hybrid fixtures; exact authors, edges, labels; independent copy and read-only bits | `StoreTests.test_round_trip_per_mode` |
| Declared hash refused before publication | `test_declared_hash_mismatch` |
| Corruption refused by verify, materialize, repeated put and sweep | `test_corrupt_object_verify`, `test_corrupt_object_materialize`, `test_put_rehashes_existing_object`, `test_corrupt_object_sweep` |
| Modified consumer, absent object and wrong reference size refused | `test_modified_materialization`, `test_missing_object`, `test_wrong_size` |
| Store outside primary and linked worktrees | `test_store_inside_worktree` |
| Absolute, parent and symlink destination escapes refused | `test_absolute_destination_escape`, `test_parent_destination_escape`, `test_symlink_destination_escape` |
| Different destinations refused; equal bytes reusable | `test_overwrite_different_content`, `test_overwrite_equal_content` |
| Output symlinks, absent outputs and escapes refused | `test_symlinked_output`, `test_symlink_put`, `test_missing_output`, `test_output_escape` |
| Ignored input required; handoff survives producer removal and leaves consumer clean | `test_input_not_ignored`, `test_across_worktrees` |
| Eight processes, intact journal, one object per distinct byte sequence | `test_concurrent_filings` |
| Filing order and null labels | `test_resolve_append_order_and_null_labels` |
| Corrupt record detected | `test_record_corruption_sweep` |
| Public CLI round trip | `test_cli_round_trip` |
| Safe artifact components in code and schemas; the containment-attestation traversal cannot materialize | `test_unsafe_artifact_ids`, `test_artifact_id_schema_patterns`, `test_containment_attestation_attack` |
| Default input destinations remain strictly under `.swarm/inputs/` even with symlinks | `test_default_input_stays_under_inputs` |
| Source paths through worktree symlinks are valid; a remaining containment failure has a code | `test_default_source_path_through_worktree_symlink`, `test_default_source_path_outside_reported_top` |
| Read-only API and CLI calls refuse missing stores without creating files | `test_read_only_api_does_not_create_store`, `test_read_only_cli_does_not_create_store` |

| Only recorded | Interpretation owner |
| --- | --- |
| Author identity, family/backend, resolved model/effort | Caller supplies provenance; no identity attestation here. |
| Evidentiary/context edges and all three label values | Caller supplies declarations; no label derivation, propagation or scientific judgment here. |
| Source path and creation time | Filing metadata, not consumer location or a clock attestation. |

| Deferred | Due point |
| --- | --- |
| Directory artifacts, remote sync, pointers to external stores | Portfolio data plane, M12. |
| Label derivation over store records | Wiring the fabrication-firewall gate. |
| Garbage collection and crash/power-loss recovery tooling | Before a deployment requires automatic reclamation or stronger recovery guarantees. |
