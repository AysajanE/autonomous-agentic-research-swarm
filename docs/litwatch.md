# Literature watch

The watch turns a project's design into repeatable source queries, captures each
response, and raises inspectable lexical candidates for a named adjudicator. It
supports empirical, modeling and hybrid designs with the same rules. It performs
no model calls and makes no scientific judgment. The Principal adjudicates; a
verdict from any other role is explicitly preliminary.

## Decision record

- Preliminary verdicts never close alerts or supersede the Principal. The latest
  non-preliminary entry is in force; preliminary entries remain visible beside
  it. Collision-level preliminary overlap and dismissal proposals are listed
  separately in facts.
- Each new profile starts unscanned. Only a complete scan whose profile hash
  matches the current profile counts for scheduling or a recorded collisions
  fact. Previously seen papers are evaluated again, with qualifying alerts
  marked `resurfaced_under_new_profile` once per profile.
- A lock naming `chosen_candidate` binds the profile to that candidate's memo.
  A listed but rejected memo is refused with `memo_not_chosen_design`. An opaque
  lock without a choice records `lock_binding: "memo_listed_in_lock"`; listing
  the hash alone cannot establish that the memo was the chosen design.
- Write nothing until ready: stage responses and serialize every alert, seen
  row and scan record before writing any of them. Write `scan.json` last. A
  serialization failure produces a partial scan with failed rows and no alerts
  or seen rows. Operator interrupts and exits propagate and stop further queries.
  An abort during a query is clean: no scan files or sightings have been written
  before the final write block. This is serialization safety, not a multi-file
  filesystem transaction against disk failure or process termination during writes.

## Private home and records

The owner first creates a private directory outside all repositories, with mode
0700. Supply `--home <dir>` or set `SWARM_PORTFOLIO_HOME`; the flag takes
precedence. There is no default and the command never creates the home. Missing
configuration, a missing directory, a `.git` entry in the resolved directory or
any ancestor, and group/other permission bits are refused with, respectively,
`portfolio_home_not_configured`, `portfolio_home_missing`,
`portfolio_home_in_git_worktree`, and `portfolio_home_permissions` (exit 2).

All store content is under `<home>/litwatch/`. New directories have mode 0700 and
new files mode 0600. Store descendants cannot be symlinks; existing store files
and directories must also be private. The owner should save `sources.json` with
mode 0600. Commands never edit a repository or an existing record. Journal lines
have sorted keys, are appended, flushed and fsynced. A directory lock serializes
commands, including first sightings and adjudications.

Profiles, scans and alerts use UTC timestamp identifiers with a sequence suffix
to avoid replacement. Profiles are ordered by their `created_at`, then filename;
the newest is current. Fact snapshots use
`facts/<project>/<YYYYMMDDTHHMMSSZ>.json`. If that filename already exists, its
allocation timestamp advances one second until a new filename is available;
`as_of` still records the requested time. Nothing once written is edited or
deleted. Changes to profiles, queries or decisions are new records.

Every command verifies the hashes of `policy.json` and `stopwords.txt` in
`contracts/litwatch/manifest.json` before parsing arguments. A changed file yields
`manifest_mismatch:<file>`. Every command accepts `--as-of
YYYY-MM-DDTHH:MM:SSZ`; without it the command uses the current UTC time. Project
ids must match `^[a-z][a-z0-9_-]{1,39}$`.

## Sequence

1. Derive a profile from a design memo and its lock:

   ```sh
   python3.11 -B scripts/litwatch.py derive --project velora \
     --memo /private/design/memo.json --lock /private/design/lock.json \
     --corpus-manifest /private/design/corpus.json \
     --as-of 2026-01-03T00:00:00Z
   ```

   `--corpus-manifest` can repeat. Use `--unlocked` instead of `--lock` only for a
   draft. The profile and scans carry `basis: "unlocked_draft"`; alerts carry
   `design_basis: "unlocked_draft"` alongside their fixed `basis: "lexical_v1"`.
   A locked profile uses `design_locked`. `--cadence-days N` overrides the
   default 14 days. A manual query requires all four attribution arguments:

   ```sh
   --add-query 'Extra invented phrase' --reason 'Broaden the search' \
     --by-role principal --by-family reasoner
   ```

2. The owner writes `<home>/litwatch/sources.json` as a JSON list and checks it:

   ```json
   [
     {
       "id": "fixture",
       "adapter": "recorded",
       "config": {"dir": "/private/recordings"}
     },
     {
       "id": "remote",
       "adapter": "http_json",
       "config": {
         "url_template": "https://source.invalid/search?q={query}&since={since}&limit={limit}",
         "items_path": "data.items",
         "fields": {
           "key": "record.key",
           "title": "record.title",
           "abstract": "record.abstract",
           "date": "record.date",
           "url": "record.url",
           "doi": "record.doi",
           "authors": "record.authors"
         },
         "timeout_seconds": 10,
         "headers_env": {"Authorization": "LITERATURE_HEADER"}
       }
     }
   ]
   ```

   ```sh
   python3.11 -B scripts/litwatch.py sources --check
   ```

   Source ids are unique nonempty strings. Recorded directories are resolved
   from their configured paths (use absolute paths). An index maps each exact
   query string to a payload filename within that directory:

   ```json
   {"Velora talven patterns": "payload.json"}
   ```

   A recorded payload is a JSON array of papers. Each paper has `key`, `title`,
   `abstract`, `date`, `url`, `doi`, and `authors`. The title must be nonempty;
   nullable string fields are supported, missing abstracts become empty strings,
   and absent/null authors become an empty list. Authors are strings. Keys from
   a source are used for matching design literature keys, while the watch's
   canonical paper key is computed separately. A missing query recording yields
   `no_recording`. This adapter never accesses the network.

   **Configuring a source is the owner's permission to disclose the project's
   queries to that source.** Queries can reveal unpublished contribution claims.
   No source is built in. Without `sources.json`, scans refuse with
   `no_source_configured`; an unlisted id yields `source_not_configured`.

3. Scan every profile query against each selected source:

   ```sh
   python3.11 -B scripts/litwatch.py scan --project velora --source fixture \
     --since 2026-01-01 --limit 100 --as-of 2026-01-03T00:00:00Z
   ```

   Repeat `--source` for multiple sources. An HTTP source also requires
   `--allow-network`, or the entire scan is refused with `network_not_allowed`
   before any adapter call. Templates must begin `https://`; only `{query}`,
   `{since}` and `{limit}` substitutions are accepted. The query is UTF-8 percent
   encoded. Items and all seven field mappings are dotted paths (numeric list
   indexes are supported); the items path can be empty for a root array. Missing
   mapped fields or invalid JSON fail that query. `since` and `limit` are request
   parameters; adapters do not silently filter or trim recorded payloads.

   Header values are read from their environment variables at call time. Keep
   credentials out of URLs. Request records contain no headers, and exceptions
   expose only fixed reason codes. A request description or URL containing a
   configured header value refuses the scan with `secret_in_request` before
   sending that request or writing any scan files. The unsafe request is never
   stored or printed, including through a source configuration snapshot.
   A response reflecting a configured header
   value is refused as `secret_in_response` without storing it. Redirects are
   refused to avoid disclosing queries or headers to unconfigured destinations.

   Each query captures at most `max_response_bytes + 1` bytes. That extra byte
   detects an oversized response, which fails `response_too_large` before any
   JSON parsing. UTF-8 decoding accepts an initial byte-order mark. JSON nesting
   is bounded to 64 levels before decoding. Every
   paper string must encode as UTF-8; invalid strings and malformed JSON fail
   `malformed_payload`. Recorded malformed payloads are retained for evidence.
   HTTP payloads must first pass bounded decoding and credential-reflection
   checks before they can be retained, so failures there have no saved payload.
   Other failures, such as an unavailable credential or transport error, have a
   null response reference when no safe payload was obtained.

   A scan records its profile and lock references, design basis, every query and
   source, safe request description (including on failure), response reference/hash/size, result count,
   per-paper classification and overlap, unique paper count, new keys, known
   overlaps, alerts, transport and failures. `network: "live"` means an HTTP
   adapter was selected; `recorded` means all adapters were recorded. Per-query
   transport is recorded when a response was safely obtained. Missing profiles,
   missing locks and changed lock bytes refuse before a scan is started, with
   `no_profile`, `lock_missing` and `profile_stale`. Changed derivation policy or
   stopwords also require a new profile.

   `sources_config` records the path and SHA256 of `sources.json`.
   `source_configurations` records each selected source's id, adapter and config,
   including header environment-variable names, never their secret values.
   Adapter construction and execution are isolated per query; unexpected
   exceptions become `failed:query_failed` without exception text.

   A scan is `complete` only if every query succeeded at every selected source.
   Otherwise it is `partial`, with each failed query named. A partial scan still
   records sightings and lexical alerts from successful queries; it never resets
   the scheduling clock. Inspect the returned status even when the CLI exits 0:
   the command successfully recorded a partial result.

4. Inspect and adjudicate candidates, preserving earlier decisions:

   ```sh
   python3.11 -B scripts/litwatch.py alerts --project velora --status open --json
   python3.11 -B scripts/litwatch.py adjudicate --alert <alert-id> \
     --verdict related_not_overlapping --reason 'Distinct contribution' \
     --by-role principal --by-family reasoner
   ```

   Verdicts are `overlaps_contribution`, `related_not_overlapping`, and
   `not_relevant`. Attribution is recorded as supplied, not authenticated. The
   latest appended non-preliminary adjudication is in force; earlier entries
   remain. Only a non-preliminary verdict changes display status to
   `adjudicated`. `preliminary_adjudications` lists preliminary entries alongside
   the verdict in force, or null `adjudication` when none is in force.
   `--as-of` filters out later alerts and
   later adjudications.

## Query and overlap rules

The single text rule is NFKC normalization, then casefolding, then splitting on
every non-alphanumeric character, dropping tokens shorter than three characters
and tokens in the pinned general English stopword list. Underscores split words;
Unicode letters and numbers are alphanumeric. There is no stemming.

`derive_v1` produces the title **as written**, then the eight most frequent terms
in `title`, `question`, `central_claim` in that order, joined by spaces. Frequency
ties use first occurrence. Both queries have `origin: "derived"`; a manual query
has `origin: "added"` with reason, role and family. `claim_terms` is the distinct
set of terms from the same three fields, stored in sorted order.

The synthetic empirical fixture has:

- Title: `Velora talven patterns`
- Question: `Do velora talven patterns reveal neral shifts?`
- Claim: `Velora talven patterns reveal neral shifts beyond lumer drift.`

The nine claim terms are `velora talven patterns reveal neral shifts beyond lumer
drift`. The first three occur three times, the next three twice, and the final
three once. The queries are `Velora talven patterns` and `velora talven patterns
reveal neral shifts beyond lumer`. The first three terms in a paper give coverage
`3/9 = 0.333333`, hence `near`; all nine give `1.000000`, hence `collision`.

Coverage is the fraction of distinct claim terms found in the combined title and
abstract. Store it to six decimals; compare the unrounded fraction with policy
thresholds. Collision requires coverage at least 0.5 **and every anchor group
hit**. Near requires coverage at least 0.3, **or** defined anchors with every group
hit. With no anchors only coverage thresholds apply. Collision takes precedence.

Optional `--anchors-file` takes this JSON, supplied by the Principal:

```json
{
  "by_role": "principal",
  "by_family": "reasoner",
  "groups": [
    {"name": "mechanism", "any_of": ["velora talven", "neral shifts"]},
    {"name": "boundary", "any_of": ["lumer drift"]}
  ]
}
```

An anchor phrase must occur as a contiguous sequence **after the same text
rule**. Each group needs any one of its phrases. Evidence records the first
matching phrase in supplied order, its first occurrence, and up to 240 characters
around it in normalized text; missing hits have null phrase and excerpt. Even a
paper covering every claim term is only `near` if it misses a required group.

A paper key is the stripped, lower-case DOI when present, otherwise SHA256 of its
normalized title (terms joined by single spaces). A corpus DOI, normalized title,
or a memo/corpus literature key matching the source key makes it `known`. An
earlier sighting by canonical key makes it `seen`; otherwise it is `new`. A
recognized known identity applies to that canonical paper across all sources in
the scan, even when another source uses a different source key. Every
first sighting, including known papers, is journaled once. Each new canonical key
gets at most one alert per scan; if several responses differ, collision evidence
is preferred over near evidence. Known papers at either level appear as
`known_overlap` in the scan and receive no alert. Empty DOI, key and normalized
title identities are skipped during derivation and cannot make a paper known.
`skipped_empty_identities` counts skipped identities separately for `dois`,
`keys` and `titles` (including absent/null corpus DOIs).
Seen papers receive no additional alert under the same profile. Under a new
profile they are evaluated again, and collision or near results raise alerts
marked `resurfaced_under_new_profile: true`. Successful query results from partial
scans also prevent duplicate resurfacing on a retry.

An alert establishes a lexical candidate among returned papers. It does not
establish pre-emption, priority, validity, novelty, or substantive contribution
overlap. An absent alert means no lexical overlap was found among the papers the
configured sources returned under these rules; it does not mean that no competing
work exists. Breadth outputs are inputs to the Principal's judgment.

## Scheduling and portfolio facts

`due --json` lists each current profile's cadence, last complete scan, next UTC
due time and whether it is due at `--as-of`. A never-completely-scanned project is
due from the profile's creation time. Otherwise the due time is the last complete
scan time plus cadence days. Only scans matching the current profile SHA256
count; an old profile's scan cannot postpone the new profile's due time.
At the boundary it is due. Partial scans never count.
The command does not schedule execution or send notifications.

`facts --project <id>` saves an immutable
`research_swarm.portfolio_facts.v1` snapshot with `producer: "litwatch"` and:

- `litwatch:collisions`: open alert ids by level and non-preliminary
  `overlaps_contribution` verdicts with alert ids and preliminary flags (false).
  `preliminary_dismissals` lists all collision-level preliminary
  `not_relevant` or `related_not_overlapping` proposals with their attribution.
  `preliminary_overlaps` likewise lists collision-level preliminary
  `overlaps_contribution` proposals; those alerts remain open pending the Principal.
  Until a
  complete scan exists, this fact is `unknown`, with null value and
  `reason: "no_complete_scan"`. After re-derivation, it uses
  `reason: "profile_not_yet_scanned"` only if an earlier profile has a complete
  scan at `--as-of`, until the current profile has a complete scan.
- `litwatch:litwatch_last_scan`: id, status, time, sources and failed queries;
  unknown with `reason: "no_scan"` if none exists.
- `litwatch:litwatch_next_due`: date and overdue boolean (true at the boundary).

Each fact includes source paths and SHA256 hashes, including the profile, relevant
scans, alerts and adjudication journal. Scan time comparisons exclude records
after `--as-of`. Profiles always use the current newest profile, so historical
`--as-of` does not restore an older profile configuration.

## Adapter contract

Adapters are registered in `ADAPTERS` and implement:

```python
search(query_text, *, since, limit)  # -> (safe_request, raw_bytes, "recorded" | "live")
parse(payload)                     # -> [{key, title, abstract, date, url, doi, authors}, ...]
```

A new adapter, such as one reading a feed in another format, must provide both
methods, a recordable request description with no secret, raw payload capture,
and a recorded fixture for every test. Network imports and calls must remain
confined to a single call function; this module's sole network entry is
`_http_get`. Adding a live adapter requires maintaining that confinement and the
scan's pre-call `--allow-network` check. Tests use only recordings or a stubbed
`_http_get`; no tests use live models or network access. Adapters must not write
store content themselves. Extend `safe_request` to describe the request before
adapter construction or execution, so failed queries retain their request.

## Memo and lock interface assumptions

The memo is a UTF-8 JSON object with nonempty top-level string fields `title`,
`question`, `central_claim`, `claim_type`, `mode`, and a `closest_work` list. Mode
is `empirical`, `modeling`, or `hybrid`. Extra design fields are ignored. The watch
does not validate mode-specific design content or interpret claim types.
`closest_work` entries are either literature-key strings or objects with a
`literature_key`; empty keys are skipped and counted. Extra fields such as
`adds_beyond` are ignored.
Keys match source keys or canonical DOI keys case-insensitively. Bare citekeys
cannot identify a returned paper unless its source supplies a matching key or a
corpus manifest binds its DOI/title.

The lock is valid JSON of any shape. The memo's exact SHA256 must appear as a
string **value**, not a key or substring, anywhere recursively in it. This binds
bytes; it does not establish approval, lock-schema validity or approval authority.
If the lock has top-level `chosen_candidate`, the memo's top-level `id` must
equal it, and its exact hash must be the value of some `candidates/*.json` entry
in the lock's `sha256` inventory, regardless of the filename's stem. Such a
profile records `lock_binding: "chosen_candidate"`. With no named choice the
binding is `memo_listed_in_lock`, which proves hash inclusion only; unlocked
profiles have null `lock_binding`.
The profile stores absolute resolved memo and lock paths and exact file hashes.
Scan checks the lock's existence and unchanged hash; it does not reread the memo
or reinterpret the lock. A moved lock requires deriving a new profile. Corpus
inputs have schema `research_swarm.literature_manifest.v1` and `entries` with
`citekey`, `title`, and nullable `doi`. Their paths/hashes and normalized identities
are frozen in the profile; later corpus changes require a new profile.

## Fixture samples and verification

The three fixture directories each contain a memo, hash-bearing opaque lock,
corpus manifest, recording index and four-paper payload. The sample scan and
alert files alongside them show a complete empirical-fixture run, with portable
placeholder paths. Their corresponding sample profile and `sample_sources.json`
are included so every
sample hash can be verified after substituting the same paths. These are examples,
not store content or scientific evidence.

Run the focused suite by discovery:

```sh
PYTHONDONTWRITEBYTECODE=1 python3.11 -m unittest discover -s tests -p "test_m12_litwatch.py"
```

Tests run commands in a temporary git checkout, hold all mutable inputs and
private state in temporary directories, and verify that the checkout is
byte-for-byte unchanged after every test.
