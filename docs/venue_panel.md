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
and any host configuration their backend loads, as recorded below.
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
      "effort": "high",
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
directory. A plan may omit `out_dir`, in which case `--out-dir` is required.
`out_dir` must not exist: a second run into an existing directory fails
with a message to choose a new output directory, preserving the earlier records.
Output inside a git work tree is refused unless `--allow-in-repo` is given.
Seat ids are unique path-safe names. Venue names are the
profile basenames under `contracts/venues/profiles/`, without `.md`.
Roles are `department_editor`, `associate_editor`, `referee_methods` and
`referee_domain`; choose the roles and family aliases needed for the experiment.
Model aliases and `effort` values must appear in the pack-owned
`contracts/venues/models.json`, pinned in the venue manifest. Claude ships aliases
`fable`, `opus` and `sonnet`. Codex and Grok ship only `default`, which passes no
model flag and uses the CLI's own default; other aliases are refused for these
backends even if added to the allowlist. An omitted alias defaults to `sonnet`
for Claude and `default` otherwise. Gemini ships with no aliases: the pack owner
must add an entitled model identifier and update the `models.json` SHA-256 in
`contracts/venues/manifest.json` before using `gemini_api`. The harness embeds no
model identifiers. Unknown aliases and efforts fail plan validation before launch.
Claude receives effort as `--effort`, Grok as `--reasoning-effort`, and Gemini as an
uppercase `thinkingLevel`. Codex forbids an effort setting and receives no effort
or model option. Grok requires an explicit effort; its discovery probe uses `low`.
Claude and Gemini may omit effort to use the provider default. CLI `meta.json`
records `applied_settings` (model and effort) read from the built argv; a flag that
was not passed is null. Resolved models and cost are recorded
when supplied; unavailable values remain empty/null.

Each live seat sends its document to its backend's provider: `claude` to
`anthropic`, `codex` to `openai`, `grok` to `xai`, and `gemini_api` to `google`.
The provider must appear in that seat's explicit `document_providers_allowed`.
This check precedes routing-override checks, including when both would refuse.
A refused seat is recorded and other seats continue;
any refusal or failure makes `run` return nonzero. Timeouts are mandatory: the
default is 3600 seconds per seat, overridden by the plan or the individual seat.
Live CLI runs require installed, authenticated CLIs and permission to send the text.
Grok resolves `GROK_BIN` or `grok` on `PATH`; its prompt is passed through a
transient absolute-path file outside both the working and output directories,
with stdin closed and `GROK_MEMORY=0`. It first discovers tools with a fixed trivial
probe, cached per process, executable and CLI version; the seat disables the union
of discovered and known tools. Probe cost and usage are recorded separately with
the seat that paid for discovery (`probe_cost_usd: 0` on cache reuse).
Gemini uses a direct HTTPS request with `urllib`, no declared tools, and
`GEMINI_API_KEY` in the `x-goog-api-key` header. The key is never journaled or saved.
Missing authentication records `refused_not_authenticated` without retrying.
Gemini records `usageMetadata` and `modelVersion`; HTTP failures record a status
code without a traceback or response body. Unusable responses, including missing
candidate content and incomplete reads, fail the seat with
`provider_response_unusable`, preserve the available raw response with the key
redacted, and record the finish reason when supplied. Grok authentication messages
are checked on stderr and non-object stdout lines; JSON report text may quote them.
Provider labels assume the CLIs' normal routing. If an affected backend's routing
override variable is set (including an empty value), its live seats are refused
with `refused_provider_routing_override`, recording the variable names: Claude
checks `CLAUDE_CODE_USE_BEDROCK`, `CLAUDE_CODE_USE_VERTEX`,
`CLAUDE_CODE_USE_FOUNDRY` and `ANTHROPIC_BASE_URL`; Codex checks `OPENAI_BASE_URL`
and `OPENAI_API_BASE`. Other backend seats can continue.
Claude and Grok load user-level configuration, recorded as
`host_configuration: "user_level_loaded"`. Codex records
`host_configuration: "user_config_ignored"`; machine-managed configuration and
instruction files still apply. Gemini loads no CLI profile (`not_loaded`).

```bash
python3.11 scripts/venue_panel.py run --plan plan.json --max-parallel 4
python3.11 scripts/venue_panel.py validate --run-dir panel-run-001
python3.11 scripts/venue_panel.py summarize --run-dir panel-run-001
```

## Isolation and evidence

- `enforced_no_tools`: Claude runs with `--tools ""`, strict empty MCP config,
  and an empty per-seat working directory. Codex runs with `--ignore-user-config`,
  the read-only sandbox, and repeated `--disable` flags from the `codex` entry's
  `disable_features` in `models.json`. A pack can extend that list when new tool
  features appear. Its event audit must pass before it receives this label.
  Grok's own streaming `init` event must list no tools. Non-empty tools terminate
  the child immediately with `refused_tools_present` and the tool names; a missing
  init records `refused_no_init_event`. Loaded MCP entries and statuses, skill count
  and slash-command count are recorded. Connected MCP servers cause
  `refused_mcp_connected` even with no tools. Unknown MCP statuses also fail closed;
  recognized inactive statuses are `needs-auth`, `pending`, `disconnected`,
  `disabled`, `failed`, `error` and `unavailable`.
  Gemini has no tools because the request declares none. These labels describe
  tool restrictions, not an isolated host profile. Unverified/refused launches
  retain `unverified` until isolation is established.
- Codex's audit fails if the seat runs **any command at all**, including arithmetic,
  `ls`, `bash -lc ls` or `/bin/zsh -lc pwd`. Such a seat is excluded from the vote
  and retains the label `audited_read_only_sandbox`. Commands and path checks remain
  in `meta.json` as detail, including shell-wrapped commands and mid-word `#`.
  Only lifecycle events and items of type `agent_message` or `reasoning` are clean;
  other items (including command execution, MCP calls, web search and file changes),
  malformed logs and unknown types fail closed. Repeated commands are deduplicated
  by id and command. Path inspection is conservative, not proof of arbitrary
  program behavior; a failed audit still writes metadata and an end journal line.
- `mock_fixture`: no child process or provider call. A mock seat requires `fixture`
  (a canned report JSON file) and a simulated `vendor` (`anthropic`, `openai`, `xai`
  or `google`). Mock vendors participate in the same averaging. Any mock seat
  forces `contains_mock: true` and `live_run: false` in the summary.

Claude and Codex receive the prompt on stdin, which is closed after input. Every
live invocation has a timeout. Each working directory is created by
`tempfile.mkdtemp()` with a neutral random name and removed in its own `finally`,
including after audit errors; its path is retained as `working_directory` in
`meta.json`. Before launch, any `.git`, `CLAUDE.md` or `AGENTS.md` in that directory
or an ancestor causes `refused_context_contamination`. CLI children receive
`GIT_CEILING_DIRECTORIES` set to the working directory's parent.
Prompts are not saved. Each seat stores prompt/document/instruction/profile
SHA-256 files, raw output (`raw.json` or Codex/Grok `events.jsonl`), stderr, extracted
`report.md`, parsed `report.json` when available, and `meta.json`. Child outputs may
quote the document, so treat the entire run directory as manuscript-sensitive.
Instruction, selected-profile and models-allowlist hashes must match
`contracts/venues/manifest.json`
before any seat runs. The supplied source text and authoring note are preserved.

The run saves its normalized `plan.json`, input hashes and the models allowlist
snapshot in `inputs.json`. `invocations.jsonl`
appends a start record before each seat launch (seat, prompt hash, argv without
prompt, start time; Grok prompt-file path elided, Gemini URL without the key) and an
end record (exit status, output hash, end time), including failed
or refused attempts. Validation requires a paired journal, checks hashes and seat
metadata, binds the journal's backend and live argv to the seat's launch builder,
and rejects reports copied into a run without an invocation. Hashes are checked
against that run's `inputs.json`, so later profile revisions do not invalidate
earlier runs. `validate` and `summarize` report current manifest differences
separately as non-fatal `manifest_drift` and `manifest_drift_files` fields. This is an
audit trail, not a cryptographic signature against deliberate record rewriting.
Runs predating the models snapshot use the current manifest-pinned models file;
`validate` and `summarize` label this `models_snapshot: absent_used_current`.
Runs with a saved snapshot report `models_snapshot: present`.

Validation uses the supplied report schema and cross-field checks: probabilities
sum to 1 within **1e-6** (the schema comment's suggested looser tolerance is not
used); decision attains the maximum probability (ties are allowed); concern ids
are unique; the top three ids exist; and the role matches the assigned seat.
`validate` reports every failed/refused/invalid seat and exits nonzero. By default,
`summarize` excludes seats whose recorded status is not `completed` and records
each excluded seat's id, vendor, role and reason. Any invalid evidence on a seat
recorded `completed`, including output hashes, report hashes and journal binding,
refuses the whole summary with a named reason, with or without `--strict`.
Use `summarize --strict` to refuse a run with any failed seat. Broken run-level
inputs or journal structure still prevent aggregation.

The written/printed `summary.json` includes valid seat rows, vendor means and
panel probabilities. Seats are averaged within each vendor, then vendor means are
averaged, giving each participating vendor one equal vote. `vendor_seat_counts`
states how many valid seats voted per planned vendor, including zero;
`missing_vote` lists vendors with none. `insufficient_vendors: true` means fewer
than two vendors have valid votes. With no valid votes the panel probabilities
are null. None of these advisory summaries changes release acceptance policy.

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
inside the repository and leaves git status unchanged. The fixture plan omits
`out_dir` and requires the explicit override above. Repeat
the whole example to obtain a fresh temporary path each time; existing run
directories are never overwritten.
