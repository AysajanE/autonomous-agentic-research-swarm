# Venue reviewer panel

The panel asks how a target journal's editors and referees would judge a manuscript
or study design at first submission. It complements the kernel's artifact referee.
Its forecasts are **advisory until validated against real editorial decisions**;
this module does not gate designs or releases.

Prepare plain UTF-8 text, including appendices. Strip markers of the manuscript's
fate before review: journal headers, submission/received/accepted dates, DOIs,
acceptance lines, forthcoming notes, replies to referees and author blocks. These
can reveal the outcome or identity and undermine a blind forecast. Instructions
also tell reviewers to ignore such clues, but removal is safer. Reviewers receive
the instruction text with their role and venue profile filled in, the document,
and whatever their CLI loads from the operator's user-level configuration.
Working-directory paths are visible to the reviewer. Seat directories use neutral
random names outside the output directory; seat ids and document filenames/paths
are not added to the prompt. They never receive another seat's output.

## Write a plan

The contract is `contracts/schemas/venue_panel_plan_v1.json`. For example:

```json
{
  "venue": "management_science",
  "out_dir": "panel-run-001",
  "timeout_seconds": 3600,
  "seats": [
    {
      "id": "editor",
      "role": "department_editor",
      "backend": "claude",
      "model_alias": "sonnet",
      "document": "blinded-manuscript.txt",
      "document_providers_allowed": ["anthropic"]
    },
    {
      "id": "methods",
      "role": "referee_methods",
      "backend": "codex",
      "model_alias": "default",
      "document": "blinded-manuscript.txt",
      "document_providers_allowed": ["openai"],
      "timeout_seconds": 1800
    }
  ]
}
```

All paths in a plan are relative to the plan file (absolute paths also work).
`run --out-dir <dir>` overrides the plan's output path, relative to the current
directory. `out_dir` must not exist: a second run into an existing directory fails
with a message to choose a new output directory, preserving the earlier records.
Output inside a git work tree is refused unless `--allow-in-repo` is given.
Seat ids are unique path-safe names. Venue names are the
profile basenames under `contracts/venues/profiles/`, without `.md`.
Roles are `department_editor`, `associate_editor`, `referee_methods` and
`referee_domain`; choose the roles and family aliases needed for the experiment.
Model aliases contain lowercase letters separated by hyphens or underscores, with
no digits or version components. Claude uses aliases such as `fable`, `opus` or
`sonnet`. Codex uses its configured default; its plan alias is a record label and
is never passed as a CLI option. Resolved models and cost are recorded when the
CLI supplies them; unavailable values remain empty/null.

Each live seat sends its document to its backend's provider: `claude` to
`anthropic`, `codex` to `openai`. The provider must appear in that seat's explicit
`document_providers_allowed`. A refused seat is recorded and other seats continue;
any refusal or failure makes `run` return nonzero. Timeouts are mandatory: the
default is 3600 seconds per seat, overridden by the plan or the individual seat.
Live runs require installed, authenticated CLIs and permission to send the text.
Provider labels assume the CLIs' normal routing. If an affected backend's routing
override variable is set (including an empty value), its live seats are refused
with `refused_provider_routing_override`, recording the variable names: Claude
checks `CLAUDE_CODE_USE_BEDROCK`, `CLAUDE_CODE_USE_VERTEX`,
`CLAUDE_CODE_USE_FOUNDRY` and `ANTHROPIC_BASE_URL`; Codex checks `OPENAI_BASE_URL`
and `OPENAI_API_BASE`. Other backend seats can continue. User-level configuration
still loads and may affect behavior; these checks do not isolate CLI profiles.

```bash
python3.11 scripts/venue_panel.py run --plan plan.json --max-parallel 4
python3.11 scripts/venue_panel.py validate --run-dir panel-run-001
python3.11 scripts/venue_panel.py summarize --run-dir panel-run-001
```

## Isolation and evidence

- `enforced_no_tools`: Claude runs with `--tools ""`, strict empty MCP config,
  and an empty per-seat working directory. This label describes tool restrictions,
  not an isolated user profile.
- `audited_read_only_sandbox`: Codex runs in a read-only sandbox from an empty
  per-seat directory. Its final output goes outside that directory. Every recorded
  shell command is listed in `meta.json`. Only lifecycle events and items of type
  `agent_message`, `reasoning` and `command_execution` are accepted. Other item types
  (including web search, MCP calls and file changes) are flagged with their type
  and a short excerpt. Outside paths, interpreter/code invocations, git commands,
  malformed logs and opaque shell constructs also set `audit_clean: false`.
  Every simple shell command is inspected, including commands after control
  operators; repeated events are deduplicated by both id and command.
  This conservative audit
  can require manual investigation; it is not proof of every possible program's
  file access. A flagged seat makes the run fail and cannot enter the aggregate.
- `mock_fixture`: no child process or provider call. A mock seat requires `fixture`
  (a canned report JSON file) and `vendor` (`anthropic` or `openai`, simulated).
  Mock vendors participate in the same averaging so tests can exercise disagreement.
  Any mock seat forces `contains_mock: true` and `live_run: false` in the summary.

Children receive the prompt on stdin, which is closed after input, and always have
a timeout. Each working directory is created by `tempfile.mkdtemp()` with a neutral
random name and removed afterward; its path is retained as `working_directory` in
`meta.json`. Before launch, any `.git`, `CLAUDE.md` or `AGENTS.md` in that directory
or an ancestor causes `refused_context_contamination`. Children receive
`GIT_CEILING_DIRECTORIES` set to the working directory's parent. Every live seat
records `host_configuration: "user_level_loaded"`; no options change which host
configuration the CLI loads.
Prompts are not saved. Each seat stores prompt/document/instruction/profile
SHA-256 files, raw stdout (`raw.json` or Codex `events.jsonl`), stderr, extracted
`report.md`, parsed `report.json` when available, and `meta.json`. Child outputs may
quote the document, so treat the entire run directory as manuscript-sensitive.
Instruction and selected-profile hashes must match `contracts/venues/manifest.json`
before any seat runs. The supplied source text and authoring note are preserved.

The run saves its normalized `plan.json` and input hashes. `invocations.jsonl`
appends a start record before each launch (seat, prompt hash, argv without prompt,
start time) and an end record (exit status, output hash, end time), including failed
or refused attempts. Validation requires a paired journal, checks hashes and seat
metadata, binds the journal's backend and live argv to the seat's launch builder,
and rejects reports copied into a run without an invocation. Hashes are checked
against that run's `inputs.json`, so later profile revisions do not invalidate
earlier runs. `validate` and `summarize` report current manifest differences
separately as non-fatal `manifest_drift` and `manifest_drift_files` fields. This is an
audit trail, not a cryptographic signature against deliberate record rewriting.

Validation uses the supplied report schema and cross-field checks: probabilities
sum to 1 within **1e-6** (the schema comment's suggested looser tolerance is not
used); decision attains the maximum probability (ties are allowed); concern ids
are unique; the top three ids exist; and the role matches the assigned seat.
Summarization refuses an incomplete or invalid run. It writes and prints
`summary.json`: a row per seat with vendor, alias, role, decision and all five
probabilities, vendor means, and panel probabilities. It averages seats within
each vendor, then averages vendor means, giving each vendor equal weight.

## Offline example

From the repository root, create a temporary parent and a fresh run path:

```bash
panel_tmp=$(mktemp -d)
python3.11 scripts/venue_panel.py run --plan tests/fixtures/m7_venue_panel/plan_mock.json --out-dir "$panel_tmp/run"
python3.11 scripts/venue_panel.py validate --run-dir "$panel_tmp/run"
python3.11 scripts/venue_panel.py summarize --run-dir "$panel_tmp/run"
PYTHONDONTWRITEBYTECODE=1 python3.11 -m unittest discover -s tests -p "test_m7_venue_panel.py"
```

This uses a synthetic manuscript and canned reports only, writes no run artifacts
inside the repository and leaves git status unchanged. The fixture plan's default
output is also outside the repository (`/tmp/venue-panel-mock`). Use a fresh
temporary path each time: existing run directories are never overwritten.
