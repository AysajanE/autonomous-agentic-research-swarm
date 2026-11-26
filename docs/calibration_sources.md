# Private calibration sources

This tool makes a rule-bound sample and text-only calibration cases in a private
corpus. It does not prepare keys, freeze a scientific protocol, or run seats.
The shipped source is named only in its pack definition at
`contracts/calibration/sources/reviewed_preprints_life_science.json`.
All examples below use invented ids. Python 3.11 and its standard library suffice.

## Sequence

Choose an existing directory outside every checkout with mode 0700 and set
`SWARM_CALIBRATION_HOME`, or pass `--corpus DIR` before the command. `Corpus`
validates the directory; source operations use the core's same exclusive `.lock`
and `Corpus.journal`. Source artifacts live in `sources/`, case artifacts in
`cases/`; directories are 0700 and files 0600. Inputs may be read from elsewhere,
but the plan being frozen must resolve inside the corpus. Runtime documents
never belong in git. The command prints fixed codes and content-free metadata.

1. Prepare a plan conforming to `calibration_sampling_plan_v1.json`, including
   the byte SHA-256 of the definition. `sampling freeze --plan FILE --as-of DATE`
   freezes it before listing or drawing. A definition can be found by its hash
   in the pack source directory, or registered by a previous probe. A private
   byte copy of both definition and plan is retained. Every later command checks
   every frozen plan's original bytes and its private copy.
2. `probe --source FILE --item ID --version 1 --listing-page PAGE --allow-network`
   checks one article and one listing page containing exactly that item.
   `--listing-page` defaults to 1 and identifies a known one-item page in the
   definition's probe ordering; it does not cause a search. A page that no longer
   contains the named item fails. Probe one article with a single version and
   the first version of one with two versions, both outside the sampling window
   or already excluded. Every probed id, including a failed probe, is removed
   from all subsequent draws. A passing probe must bind the current definition
   hash. The tool requires one passing probe, while this two-probe practice is
   the operator's pre-listing check.
   A probe first journals `results.request: started`, before any request, then
   journals its final facts or fixed failure; an interrupted probe id therefore
   remains excluded. An id in any frozen listing without a draw is refused as
   `item_in_listing`, before requests or probe events.
3. `listing fetch --plan-id ID --allow-network` records the window's pages and
   freezes `sources/plans/ID/listing.json` only when row counts, unique ids and
   every page's stated total agree. A failed attempt retains its responses and
   request log; retrying uses the same frozen seed. No second successful listing
   is allowed. The adapter also checks returned publication dates are in-window.
4. `draw --plan-id ID` creates `draw.json` once. It retains the complete eligible
   order, positions starting at zero, strata, modes and all previously probed ids.
   A drawn item's case id already present in the corpus refuses as `case_id_taken`.
5. `item fetch --plan-id ID --item ITEM --allow-network` records the next drawn
   candidate's one fixed version. `build-case --plan-id ID --item ITEM` builds
   that candidate offline. Alternatively, `build-next --plan-id ID
   --allow-network` repeats just those two operations until no candidate remains
   to fill the strata, stopping with nonzero `consecutive_exclusions` after three
   consecutive exclusions; rerunning continues the same selection walk, and a
   successful build resets the counter. It does not fetch candidates skipped by
   filled strata. After two failed attempts, at least one with an HTTP response,
   building records `fetch_failed`; there is no operator exclusion or exemption
   command. A refusal by the source aborts the
   command without such an exclusion. If both attempts have no HTTP status, the
   command fails as `source_unreachable`, without an item receipt or exclusion.
6. Prepare keys separately. A `key_prep_failed` kernel event carrying the built
   `case_id` excludes that candidate and frees its stratum's place. Run
   `build-next` again to fill any freed places. `select finalize --plan-id ID`
   refuses short strata, unbuilt selected candidates, and missing or invalid keys
   when `require_keys` is true. Finalization closes further building for this plan.
7. `select verify --plan-id ID` recomputes the draw and selection and checks their
   byte bindings. It does not trust edited JSON. A later key failure makes an
   earlier finalized selection fail verification; a new sampling plan is needed
   rather than rewriting that selection.
8. Give the protocol's `population` the source id, definition hash, plan hash,
   listing hash, draw hash, selection hash and corpus-relative selection path.
   The v2 core consumes `selection_complete` and requires the selected case ids
   to equal its protocol's test case ids. This tool leaves protocol preparation
   and any externally anchored plan hash to the operator.

A plan contains `id`, `source_definition_sha256`, optional date `window`, typed
`eligibility`, reasoned `excluded_ids`, string `seed`, ordered `strata`, integer
`item_version`, ordered `mode_rule` ending in exactly one `default`, separate
`providers` lists, exact `licence_allow`, `timing`, `outcome_kind`,
`venue_profile_id`, character `limits`, `leak` lengths, `require_keys`, and
`training_cutoff_assumed`. The shipped adapter supports graded outcomes only.
The assumed training cutoff is recorded and compared to the public date solely
for the `public_before_assumed_cutoff` label; it establishes no training history.
The window is required exactly when the definition says the listing is selected
by date. All dates used against today accept `--as-of`; tests supply it.
An `--as-of` later than the current UTC date refuses as `as_of_in_future`.

If a build stops while writing its case directory but before journaling
`case_built`, rerun `build-case` for that same next candidate, or `build-next`.
The builder accepts an existing subset of the expected files only when every
existing file's bytes equal the would-be output; any difference or extra entry
still refuses as `case_exists`. After checking all existing files, it writes
the missing files exclusively. Matching source-side leak references and build
records are reused without rewriting, then `case_built` is journaled once and
construction proceeds.

For single-valued fields the operators are `eq`, `in`, `not_in`, `gte`, `lte`;
for list-valued fields they are `any_in`, `none_in`. Set operators take arrays.
All eligibility entries must pass. An eligible row belongs to the first matching
stratum, with an empty `where` matching every row. Its key is the hexadecimal
SHA-256 of the UTF-8 string `seed:item_id`; keys sort ascending and a collision
refuses the draw. Mode comes from the first matching `mode_rule`, without reading
an article. The selection walk maintains one count per stratum, skips filled
strata and excluded ids, and counts every other candidate until all strata fill.
During construction the next candidate is the first selected by that same walk
that has neither been built nor excluded.

## Exact rules

1. All runtime outputs are exclusive private corpus artifacts except append-only request logs and core journal/lock state, and network requests require explicit opt-in, an allowed HTTPS host, no redirects or credentials, bounded responses, the configured agent and interval, two recorded lines per attempt, immediate stop on 403/429, and at most one retry for every other failed request.
2. Listing requires a passing probe of every pinned fact for the current definition hash, every probe journals its start before requests and checks the configured listing and layout facts without printing content, every probed id is excluded from later draws, and an id already in any draw or any frozen listing without a draw cannot be probed.
3. Sampling freezes an immutable schema-valid plan before listing with past dates and field-kind-correct operators, and a changed frozen plan refuses subsequent commands.
4. Listing, seeded draw, next-candidate construction and final selection obey the frozen hashes and ordered stratum walk with only recorded fixed-code exclusions, and selection verification recomputes their contents.
5. A case is built only from the configured structural manuscript parts and mapped decision bodies after bounded standard-library XML parsing, entity/depth checks, exact licences, recognised lowest-ranked grades and balanced character accounting, with all omitted material counted without text.
6. The exact seat manuscript passes NFKC/casefold/whitespace-normalised checks against every decision and leak reference for full windows and qualifying short paragraphs, and against pinned markers outside reference-list paragraphs, or it is excluded without exemption.

## Adapter interface

The definition's `adapter` matches `^[a-z][a-z0-9_]*$` and resolves only to
`scripts/calibration_adapter_<adapter>.py`, beside `calibration_sources.py`.
No search path or operator-supplied module location is used. Definitions share
id, adapter, allowed hosts, agent, interval, response cap, normalised field
kinds/paths, listing date-selection flag/page size and markers. JATS configuration
uses the documented structural properties in `calibration_source_v1.json`;
another format may omit them and use `adapter_config`. Its validation exports
must validate its own required configuration. A second adapter need not use
XML, a JSON listing, or this adapter's transport implementation.

Exports are ordinary functions and two constants:

| Export | Inputs and return contract |
|---|---|
| `EXCLUSION_REASONS` | A `frozenset` of additional fixed build exclusion codes; empty for this adapter; the coordinator rejects unknown codes. |
| `PROBE_FACTS` | A tuple of required fact names; listing requires every named fact to be present and `ok` in a probe event for the current definition hash. |
| `validate_definition(definition)` | Validates format-specific selectors, roles, scales and configuration; returns `None` or raises a fixed `calibration.Refusal`. |
| `validate_plan(definition, plan)` | Rejects unsupported scientific combinations before freezing; returns `None` on success. |
| `request(url, *, definition, allow_network)` | Transport callable used only by the recorder, returning `(status_or_None, bytes, failure_or_None)`; the shipped wrapper enters `_http_get`, the sole function whose source refers to network modules. |
| `probe(definition, item_id, version, recorder, *, listing_page=1)` | Fetches one article and one known one-item listing page; returns a nonempty mapping of pinned fact names to `ok` or fixed codes; no content; source refusals and unreachability propagate immediately. |
| `listing(definition, window_or_None, page, recorder)` | Fetches one page and returns `(rows, stated_total)`; normalised rows carry the response SHA-256; `page` starts at one. |
| `item(definition, item_id, version, recorder)` | Fetches just that item/version and returns `(bytes, response_record)` from `recorder.get`. |
| `build(definition, bytes, plan)` | Pure offline build returning the result below or raising a fixed exclusion code. |

`recorder.get(url)` is the adapter's sole permitted route to remote bytes; an
adapter never writes files or reaches the network elsewhere. It may refuse with
fixed codes before entering its network function. The recorder independently
checks opt-in and URL policy before invoking `request`, spaces starts of attempts
across all recorded commands, stores capped bytes exclusively and returns their
record. It never reuses a filename. Both before and after lines carry attempt and
request numbers; the before line has URL and time, and the after line has status,
byte count, hash, relative stored path and failure code. A URL with `@` anywhere
or a query key exactly `token`, `key`, `password`, `secret`, `auth` is refused,
including percent-encoded keys. There are no source secrets or authentication
headers. The transport independently enforces opt-in and the destination policy.
The transport reads at most the response cap; an exact-cap response is
conservatively refused too, without a further byte read to distinguish EOF.
A present `Content-Length` that differs from the bytes read yields `fetch_failed`
only when no failure is already set; a capped response retains
`response_too_large` and becomes the build exclusion `xml_too_large`.
Both receive the same single retry as other HTTP failures.

Build result keys:

- `manuscript`: exact text for seats, with paragraphs separated by a blank line.
- `marker_text`: the same emitted paragraphs excluding those from `ref-list`.
- `documents`: ordered `{id, role, text}` records, with one paragraph per line.
- `leak_references`: `{text}` records checked like documents but stored only in
  `sources/`; they never become case decision documents.
- `grades`: dimension-to-`{terms, level}` mapping, with level lowest on its scale.
- `licence`: the exact manuscript licence value, checked against the plan.
- `manuscript_public_since`, `decision_date`: ISO dates from configured date elements.
- `parser`: `{name, version}` and optional format-specific metadata.
- `facts`: a text-free mapping including `accounting` with
  `selected_nonwhitespace`, `manuscript_nonwhitespace`, `dropped_nonwhitespace`.

A retrospective case receives the documents and known graded outcome; a
prospective case permanently receives pending outcome and no decision documents,
while already public documents are retained only under `sources/` and used in
the same leak check. For a different source with supplementary public reviews,
return those as `leak_references` too. Adapter results must not put document text
in `facts`, grades, exception messages or record metadata.

The normalised listing schema requires `item_id`, latest `version`, `published`,
`version_date`, `status`, `subjects`, `strength_terms`, `significance_terms`, and
`response_sha256`; extra primitive/list fields can support eligibility or strata.
A field path uses dot-separated dictionary keys with `*` for one list expansion;
list grade terms are trimmed and casefolded. A missing assessment term array is
retained as an empty normalised array with `assessment_terms_missing`, and an
empty array with `assessment_terms_empty`, in the row's `ineligibility_reasons`
mapping keyed by scale (`strength` or `significance`). Such rows still count
toward the listing total and unique ids, are never drawn, and appear with those
per-scale reasons in `draw.json`'s `ineligible` accounting. These are listing
ineligibility reasons, separate from build exclusions. Other missing required
fields refuse the page. A passing probe still requires both nonempty term arrays.
No content classification is performed. A different listing format must produce
the same row contract. The recorder interface accommodates a different standard
library HTTPS transport with the same policy and returned triple.

The JATS `decision_date` and `publication_history` selectors share one schema:
`path` is an element-name path from the article root to the date element,
`attribute` and `value` filter that element by exact attribute equality, and
`date_attribute` names the ISO date attribute to read; exactly one element must
match. For the decision date, the path is `front/article-meta/pub-date`, filtered
by `date-type="original-publication"`, reading `iso-8601-date`. Only when that
attribute is absent does extraction fall back to exactly one each of `year`,
`month` and `day` children; an empty or invalid attribute fails without fallback.
The build's `facts.decision_date_source` records `iso-8601-date` or
`year_month_day` so that fallback is explicit. The assessment's `front-stub`
needs no date. For first preprint posting, the path is
`front/article-meta/pub-history/event/date`, filtered by `date-type="preprint"`,
reading `iso-8601-date` without fallback; the parent event needs no `event-type`.
The article's `history/date` for sending to review is neither of these dates.

## What probe checks

The pinned facts are `listing_fields`, `file_served`, `xml_parse`, `root`,
`children`, `article_type`, `assessment`, `grade_groups`, `reviews`, `licence`,
`publication_history`, `decision_date`, `assessment_separate`. Missing dependent facts say
`not_checked`, which is not a pass. The article is parsed with byte, entity and
depth limits; it must have the configured root/type, exactly one each of front,
body and back, and only permitted root children. Exactly one mapped assessment
must contain both configured keyword groups, with every term on the configured
scales; at least one mapped review must exist. The configured licence element
and expanded-name attribute and exactly one configured preprint-history date
must exist. The assessment body's flattened text must not occur in front, body
or back. The `decision_date` fact runs the same shared extraction helper as the
build: the configured article-level date selector must yield one valid ISO date,
using year, month and day children only when the attribute is absent as described
above. The publication-history fact uses the build's same preprint-date helper.
The listing page must expose every configured
required path and normalised field, name the requested item, and show a latest version at least as
large as the requested version. The listing's `version` must be a positive JSON
integer (strings, floats and booleans are refused), retained as an integer and
compared numerically with the requested integer version. The assessment object
the definition names has `significance` and `strength` arrays of grade strings.
Anonymous access and response size are exercised
through the real recorder; a refusal stops the command. No probe output contains
article content.

An aborted probe records its fixed error under `results.request`, without
continuing requests; its item is still excluded from later draws.

This is a structural probe, not a claim about all items: it does not compare two
versions to establish whether the first publication date is invariant, prove the
server honours every listing parameter, validate a publisher's DTD against an
external schema. The decision-date selector is checked both by probe and build
through the same helper. A declared external DTD is ignored and never fetched;
entity declarations and references cannot load its contents. The optional live
test needs `SWARM_LIVE_SOURCE_TESTS=1`, `SWARM_LIVE_SOURCE_ITEM`, and optionally
`SWARM_LIVE_SOURCE_PAGE`; it runs the probe once through this same path. The
operator must perform the live pre-listing probes on the host in either case.

## Structural text and build records

Only configured title, untyped abstracts, body, and direct back children
`app-group`, `ref-list`, and sections of configured `sec-type` contribute to the
manuscript. Multiple untyped abstracts and appendices are included and counted;
typed abstracts and other front/back/floats material are omitted and counted.
Unexpected root children, multiple assessments, missing required roots, or a
`sub-article` or `response` anywhere inside a selected part fail closed.
Unmapped root sub-article types contribute no text and are counted by type,
including author responses. All sub-articles carrying their own permissions,
even unmapped ones, must have exact allowed licence values. Another article type
is excluded rather than interpreted as a research manuscript.

The pinned block list is `title`, `p`, `list-item`, `tr`, `ref`, `disp-formula`,
`caption`, `def`, `term`. The pinned drop list is `graphic`, `inline-graphic`,
`media`, `object-id`. A leaf block has no block descendant and yields one
paragraph. A container handles block-bearing children recursively and emits each
maximal remaining inline run as a paragraph; a dropped element contributes no
text and does not break the run. All text remains in document order, whitespace
runs collapse, cells gain separating spaces, empty paragraphs disappear, and no
non-whitespace character is inserted. Reference labels and citations can thus
share one paragraph, rows are linearised, and a figure's label, caption title
and caption paragraph remain separate paragraphs. No image is emitted.

The accounting counts selected characters, emitted characters and dropped
characters, each without whitespace; the first must equal the other two summed.
Omitted front/back/floats characters are separately grouped by local element
name, counted once against the element owning the direct text or child tail;
ancestor and descendant counts do not duplicate text. Records include counts
of unknown sub-article types, role documents, own licences, selected parts,
typed abstracts and root responses, along with all hashes and parser versions.
`source.json` is the build record, copied byte-for-byte to
`sources/plans/ID/builds/ITEM.json`; `case.json` and `case_built` bind its hash.
Neither build nor leak record holds article, assessment or review text.

Exclusion codes shared by the coordinator are `fetch_failed`, `xml_unparseable`,
`xml_entity_declaration`, `xml_too_large`, `xml_too_deep`,
`article_type_not_allowed`, `unexpected_structure`, `no_assessment`, `no_reviews`,
`unknown_grade_term`, `licence_not_allowed`, `manuscript_too_short`,
`manuscript_too_long`, `leak_overlap`, `leak_paragraph`, `marker_present`,
`key_preparation_failed`. A source refusal, invalid plan, out-of-order item or
changed artifact is a command failure, never an exclusion. `build-case` journals
exactly one `case_built` or `candidate_excluded` for each candidate. Key-lane
failure events add exclusions through the selection walk without a second build
event. There is no exemption route.

## What this does and does not establish

The source is a publisher, not an adversary. These checks address three ordinary
failures: outcome documents reaching seats because of file layout; choosing a
sample after looking; and a parser hurt by malformed or oversized payloads.
They do not establish that a manuscript is unrecognisable: self-citations and
writing style remain. They do not detect paraphrased review content or establish
absence from any model's training data. A preprint may have been public before
reviews existed; its first-public date is recorded. Whether the first-version
file is later rewritten and whether it is exactly the text the reviewers read
remain unknown here; the latter relies on the publisher's statement. Rate limits
and terms of use are also unknown, so requests are deliberately spaced at least
one second apart, and refusals terminate the command without a workaround.

Seats receive text only: figures are absent, tables are linearised and mathematics
is the markup's raw text. The leak check's whole claim is verbatim carry-over
above the configured length and pinned marker strings. It compares NFKC,
casefolded, whitespace-collapsed exact seat text against every decision document
and leak reference for every `window_chars` window, and for each paragraph whose
normalised length is at least `min_paragraph_chars` and below that window. Grade
terms are ordinary words and are not markers. Markers are checked on the same
manuscript with reference-list paragraphs removed; overlap checks still include
references. The record contains lengths/counts, parameters and SHA-256 values,
never the compared text.

The plan/listing/draw order is the kernel journal's order, which a third party
cannot check unless the plan's hash was anchored elsewhere. Nothing stops an
operator from freezing several plans with different seeds. The journal shows
every plan, listing and draw made through this tool, and a protocol names exactly
one. The journal and immutable-write conventions do not protect against a corpus
owner rewriting all private files outside the tool.

## Verification map

| Rule | Code | Offline tests in `test_m7b_sources.py` |
|---|---|---|
| 1 | `exclusive`, `private_path`, `locked`, `Recorder`, adapter `_http_get` | `test_rule1_*`, corpus escape and unchanged-checkout tests |
| 2 | `probe`, `fetch_listing`, adapter `probe` | `test_rule2_*`, one failing control for each fact |
| 3 | `freeze`, `check_frozen`, `predicate` | `test_rule3_*` |
| 4 | `draw_value`, `walk`, `next_candidate`, `state`, `select` | `test_rule4_*`, independent ten-row hash order and two-stratum hand walk |
| 5 | adapter `parse_xml`, `selected_parts`, `paragraphs`, `build`; coordinator `build_case` | `test_rule5_*`, all three modes and a hand-written fixture key accepted by `Corpus.case` |
| 6 | `normalize`, `leak_check`, adapter marker-text construction | `test_rule6_*`, records-without-text test |

Fixtures are invented and written under temporary private corpora. The fixture
README and text-free sample build record and selection under
`tests/fixtures/m7b_sources/` show the output shapes; hashes are from that example
run, not a portable corpus or evidence about a live source. These tests establish
mechanics only. Run by discovery:

```sh
python3.11 -m unittest discover -s tests -p 'test_m7b_sources.py'
python3.11 -m unittest discover -s tests
make gate
```
