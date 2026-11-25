# Compute adapters

`scripts/compute_adapter.py` is a standard-library driver independent of the portfolio
home and project registry. It ships only `local`. Unknown names fail with
`adapter_not_available:<name>`. It executes explicit argv lists without a shell and
makes no network calls. Jobs are trusted local code: process groups are execution
and cancellation boundaries, not a filesystem or network sandbox.

```sh
python3.11 scripts/compute_adapter.py estimate --batch /scratch/batch.json --workspace /scratch/work
python3.11 scripts/compute_adapter.py run --batch /scratch/batch.json --workspace /scratch/work --record /scratch/record.json --as-of 2026-01-03T00:00:00Z
python3.11 scripts/compute_adapter.py check --record /scratch/record.json --workspace /scratch/work
```

Batch, estimate and record inputs/outputs are JSON. `run` writes a new record and
returns 2 if it is incomplete; preflight-refused batches also get a record and start
no jobs. Before submitting any job, the driver refuses an existing destination with
`record_already_exists` and creates a temporary file in the record's directory;
failure is `record_prepare_failed:<error>` and starts no jobs. After the run, the
record is written there, flushed and fsynced, then published atomically with a hard
link that cannot overwrite a competing destination. The temporary is then unlinked.
A publication failure keeps the temporary and reports its path in
`record_publish_failed:<temporary>:<error>`. An aborted run leaves no empty destination.
`estimate` returns 2 when total caps cannot be met. `check` is entirely
offline. Tests always fix timestamps with `--as-of`; runtime durations and enforcement
still use the monotonic clock. In a run with fixed `as_of`, job timestamps are the
fixed epoch plus elapsed time.

## Batch and caps

A `research_swarm.compute_batch.v1` contains `batch_id`, `adapter`, `caps`, and `jobs`.
Each job has `job_id`, a nonempty string-list `argv`, workspace-relative `cwd` and
`outputs_dir`, declared `inputs` (path and sha256), and an `env` string mapping.
Job ids are unique. All five caps are mandatory; absence is `cap_missing:<name>`.

| Cap | Checks |
| --- | --- |
| `max_parallel` | Positive integer; submission never has more active handles than this. |
| `max_wall_seconds_per_job` | Positive seconds, enforced while jobs run; the whole local process group is killed. |
| `max_output_bytes_per_job` | Nonnegative integer; local output-directory bytes plus full captured stdout/stderr bytes, polled every 0.02 seconds. Exceeding it kills the group. Collection rechecks final size. |
| `max_bytes_scanned_total` | Nonnegative integer; sum of estimates before any submission, estimates reserved for in-flight jobs, then actual completed usage. Stop when the next estimate would exceed the cap; equality is allowed, including zero-input jobs at zero. |
| `max_spend_usd_total` | Nonnegative number; the same preflight/reservation/completed-usage check, plus no new submissions once positive actual spend reaches the cap. Estimates summing exactly to the cap are allowed, as are zero-spend jobs at zero. |

Estimates exceeding either total refuse the entire batch before any job starts.
Missing/invalid estimates fail closed with `estimate_unavailable`, including for a
charging adapter. Path/input-access errors refuse the affected job without preventing
other safe jobs. Input hashes are checked immediately before local submission;
a mismatch is `refused:input_hash_mismatch`. Bytes scanned mean declared-input sizes,
not observed system I/O. They count for each job that declares that input. Local
spend is zero with `pricing: "local_no_charge"`.

Completed usage is added before filling newly available slots. Unstarted jobs after
the next estimate would exceed a total, or positive actual spend reaches its cap,
are `not_started:cap_reached`; in-flight jobs are collected. Estimated
reservations avoid knowingly submitting over budget. An adapter's underestimated
actual usage can exceed a total during already-running jobs: the record states the
actual usage, stops new submissions and the offline check rejects the overrun.
Remote adapters therefore need service-side hard limits too. Polling output caps
can overshoot by the bytes written between polls; the interval and actual bytes are
recorded, never labelled a hard storage quota.

## Adapter interface

`register_adapter(name, cls)` registers a class instantiated with `workspace` and
`caps` keyword arguments. Every adapter implements:

- `capabilities()`: `kind`, `charges_money`, `can_estimate`, `can_cancel`; extra
  provenance such as enforcement and isolation belongs here.
- `estimate(job)`: `bytes_scanned`, `spend_usd`, and `basis`, or null when unavailable.
- `submit(job)`: returns an opaque handle, or raises a refusal before submission.
- `poll(handle)`: returns `{"done": true|false}` and, while running,
  `usage.bytes_written`. The driver checks this output count and elapsed wall time
  and calls `cancel` on a cap breach. Missing running usage fails closed. Local
  enforcement additionally counts directory and stream bytes inside its poll.
- `cancel(handle)`: cancels all execution represented by the handle.
- `collect(handle)`: `state`, `exit_status`, `outputs` (workspace-relative path,
  sha256, size_bytes), `usage` (wall_seconds, bytes_scanned, bytes_written, spend_usd),
  with optional streams and cap provenance.

Network calls and credentials of future implementations stay inside the adapter.
The driver has no service-specific branches. Adapters must report honest usage and
support cancellation; unavailable control planes must fail closed.

## Local execution and records

The workspace must exist and cannot be `/` or a home directory. Resolved cwd,
outputs and input paths must stay inside it, otherwise `path_outside_workspace`.
Submission refuses an existing non-empty output directory with `outputs_dir_not_empty`.
A batch whose resolved output directories are equal or nested is refused before any
job starts with `outputs_dir_overlap`. Existing files are never claimed as job outputs.
Each process starts in its own process group with stdin at EOF, closed inherited
file descriptors and no inherited environment. Only declared variables and a minimal
`PATH` (`os.defpath`) are received; declaring PATH is refused. Output links are
failed with `failed:output_listing` rather than traversed. Entries that disappear
between a parent's listing and their own scan, stat or read are skipped; other listing failures after submission
also use `failed:output_listing`, keeping start time and exit status. Descendants are killed when the leader finishes so
collection cannot race a surviving child. Process groups cannot contain a deliberately
detached process; stronger confinement is a separate execution substrate.

The `research_swarm.compute_record.v1` binds the batch's absolute path and sha256,
adapter/capabilities, caps and summed estimate to ordered per-job records. Jobs include
argv, start/finish UTC times, exit status, output hashes/sizes, actual usage and state:
`succeeded`, `failed`, `failed:output_listing`, `killed:wall_cap`, `killed:output_cap`, `refused:<reason>` or
`not_started:<reason>`. Unstarted jobs have null times/exit and zero usage. Local
streams are captured outside the workspace in temporary files, hashed in full, and
represented by byte count, hash and at most 4096 bytes of base64 preview. Stream files
are closed after collection; previews may be truncated. `peak_output_bytes` records
the highest sampled/final size. Nothing claims to preserve a complete stream transcript.
Finish times and wall usage are stamped when exit is detected, before hashing outputs.
An already-exited process is reaped before group signalling and is never killed for
wall time. Wall usage includes polling latency up to exit detection; collection time
is excluded. Cleanup attempts cancellation on every active handle even if one fails.
An adapter error stops submission, preserves finished rows and records remaining
jobs as failed or `not_started:adapter_error`. Submit exceptions other than ordinary
path/input refusals produce `refused:adapter_submit_error` for that job. Collection
exceptions produce `refused:adapter_collect_error`; invalid actual usage produces
`refused:actual_usage_invalid`. Both stop new submissions. Rejected usage is discarded
and the row carries zero usage; it is not recollected or added to totals. Every batch
job has exactly one row in batch order. A wall-cap exit race can turn a collected
`failed` state into `succeeded` for exit status zero; collected output-cap and
output-listing failures retain their states.

Job rows may include `adapter_metadata`, an object with string keys and only string
or number values, without nesting. Later adapters can use it for scheduler job ids,
price sources and dates.

Totals are sums of the per-job usage. `overall` is `complete` only when every job
succeeded; otherwise `incomplete`. A refused batch starts no jobs and has zero actual
usage. The offline checker rehashes every file output and checks size, recomputes
totals, rejects exceeded byte/spend totals, checks successful output caps and verifies
that `overall` agrees with the states. It does not rerun jobs, execute batch argv,
claim outputs are scientifically valid or retrieve remote results.
Wall enforcement relies on polling a still-running process; an exit detected after
the wall threshold is not evidence that the process was still running at that threshold.

## Requirements for later adapters

A batch-cluster adapter must submit, poll and cancel through the scheduler's command
line behind one function. Records must contain the scheduler's own job ids. It must
honour `max_parallel` as a throttle, compute hashes where outputs live and fail closed
when the scheduler cannot be reached.

A warehouse adapter must estimate with a dry run returning bytes scanned. Every job
must set the service-side limit on bytes billed in addition to driver checks. Spend
is bytes times a price with its source and date recorded. Results must be bound by
a snapshot hash. Credentials come from the environment and never appear in records;
network access stays inside the adapter. Neither adapter is implemented here.
