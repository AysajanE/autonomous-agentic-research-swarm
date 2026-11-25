# World-facts check

## What this check is and is not

This deterministic check is a tripwire against unregistered statements about the
world outside the repository written as ordinary prose: ethics approvals,
licences or data agreements, funding, acknowledgments, submission or venue status,
affiliations, and data or code deposits. The observed failure this addresses was a
draft citing an ethics protocol number and a data licence that did not exist,
and acknowledgments nobody could verify. An attested registry statement is an
owner's assertion with hash-verified evidence, not independent proof of truth.

The check normalises common ways text differs without looking different:
compatibility forms, invisible code points, dash variants, and case. It does not
claim to defeat deliberate obfuscation beyond that normalisation. A claim phrased
with none of the pinned triggers is outside the deterministic tripwire by design;
finding those claims is the independent vendor's model sweep, whose bound record
is required for a release `pass`. A record's asserted vendor and owner attestations
are trusted inputs, not authenticated identities. No network or live model is run.

## Renderer boundary

The module never reads Markdown or any other markup. A hand-written parser is
not a trust boundary: emphasis, comments inside a word, spans around letters,
link text, heading attributes, and soft wrapping have hidden visible claims in
previous source sweeps. The renderer is the authority on what a reader sees.
The caller supplies UTF-8 plain text; every character is treated literally.
No extension or filename causes syntax interpretation.

Produce text with the renderer's plain-text export and wrapping disabled, for
example `pandoc -t plain --wrap=none`, and export its ordered headings as JSON:

```json
[{"level": 1, "text": "Results"}, {"level": 2, "text": "Availability of replication materials"}]
```

At release, both exports must come from the artifact actually released, including
all metadata the template prints (title-block notes, acknowledgment fields, and
similar surfaces). Merely converting source with pandoc is not proof that a
release artifact's contents were checked. The later gate must produce and bind
these exports and the result to that artifact. This module neither invokes a
renderer nor binds exports to a built artifact. A falsely incomplete export or
heading list is outside its boundary.

## Exact rules

A paragraph is a maximal run of non-blank lines in one text file, with its lines joined by single spaces.

Within a paragraph, a unit ends after `.`, `!` or `?`, plus any immediately following closing quotes or brackets (Unicode categories Pe/Pf or the ASCII quotes `"` and `'`), when whitespace or the end of the paragraph comes next; any remaining text is the final unit, and there is no abbreviation handling.

The match text of a string is produced, in order, by Unicode NFKC, mapping the blank-looking code points U+115F, U+1160, U+3164, U+FFA0 and U+2800 to spaces, removal of every code point in the pinned Unicode 14.0.0 default-ignorable and Cf range table, mapping every dash (category Pd, U+2053 and U+2212) to `-`, casefolding, and collapsing whitespace runs to one space and stripping.

A unit is triggered if and only if its match text contains a pinned stem at a word start, or a pinned identifier pattern, or a mixed-script word.

A triggered unit is covered if and only if it lies in a run of consecutive units of the same paragraph whose match texts, joined by single spaces, equal the match text of the statement of an attested registry entry.

The same coverage predicate applies to units selected by sections or the model
sweep. No substring, identifier ownership, category restriction, or punctuation
removal grants coverage. A fragment is uncovered; adding a rider to a sentence
makes it uncovered; a statement of two sentences must appear consecutively and
complete in one paragraph. Coverage is independent of the segmentation chosen:
only equality of a complete run can grant it. Putting a blank line between two
sentences changes paragraphs and prevents their joint coverage. A single newline
does not. Positions use one-based paragraph numbers within each file, the
paragraph's first line number, and one-based unit indices within the paragraph.

The pinned table `IGNORABLE_RANGES` in `scripts/world_facts.py` is the union of
Unicode 14.0.0 `Default_Ignorable_Code_Point` from `DerivedCoreProperties.txt`, all
Unicode 14.0.0 Cf ranges, and U+E0000–U+E0FFF. It includes the non-Cf fillers,
U+034F, variation selectors, and reserved ignorable ranges. See the
[Unicode 14 UCD](https://www.unicode.org/Public/14.0.0/ucd/DerivedCoreProperties.txt).
The implementation targets Python 3.11's Unicode 14 database; this table is
explicit rather than a dependency or downloaded property lookup.

## Pinned triggers

`contracts/world_facts/triggers.json` contains stems, regular-expression
identifier patterns by class, and section words. `manifest.json` pins its bytes
with SHA-256 and is verified before any other supplied input is interpreted.
These repository files are trusted policy; replacing both requires policy review.
A stem starts where the preceding character is neither a letter nor a digit;
`_` is neither. Several-word stems match single spaces in match text. There is
no end-of-word restriction. The preserved deposit class is `archive_deposit`;
its registry category is `other`. Identifier patterns only trigger units.
They never establish which entry or stem owns an identifier.

The retired lane's stems and section words are preserved. It had procedural
identifier extraction, not pinned identifier regexes; this lane pins explicit
protocol/IRB, agreement/licence, grant, DOI, accession and arXiv forms instead.
The list is finite and intentionally broad, not a universal identifier recogniser.
Every pinned identifier pattern is listed below with a match and a near-miss
for that pattern; examples are tested after match-text normalisation, and a
near-miss can still trigger a separate stem or pattern.

| Class | Identifier pattern | Matches | Near-miss |
|---|---|---|---|
| `ethics_approval` | `(?<![^\W_])(?:irb\|rec\|iacuc)[-:/ ]+[a-z0-9][a-z0-9/-]*\d[a-z0-9/-]*` | `REC-AB12` | `REC-AB` |
| `ethics_approval` | `(?<![^\W_])nct\d{8}(?![^\W_])` | `NCT01234567` | `NCT0123456` |
| `licence_or_data_agreement` | `(?<![^\W_])(?:dua\|nda)[-:/ ]+[a-z0-9][a-z0-9/-]*\d[a-z0-9/-]*` | `DUA-AB12` | `DUA-AB` |
| `licence_or_data_agreement` | `(?<![^\W_])cc[- ]by(?:[- ](?:nc\|nd\|sa))*[- ]\d(?:\.\d)?` | `CC-BY-NC-4.0` | `CC-BY-X` |
| `funding` | `(?<![^\W_])(?:r01\|r21\|u01\|p01\|k99)[a-z]{2}\d{6}(?![^\W_])` | `R01AB123456` | `R01AB12345` |
| `funding` | `(?<![^\W_])(?:grant\|award)[-:# ]+\d[a-z0-9/-]*` | `grant#1234` | `grant#AB` |
| `archive_deposit` | `(?<![^\W_])10\.\d{4,9}/[^\s]+` | `10.1234/example` | `10.123/example` |
| `archive_deposit` | `(?<![^\W_])(?:gse\|prjna\|e-mtab-)[0-9]+(?![^\W_])` | `GSE12345` | `GSE12345x` |
| `archive_deposit` | `(?<![^\W_])arxiv:\s*\d{4}\.\d{4,5}` | `arXiv:2601.12345` | `arXiv:2601.123` |

`mixed_script_word` uses the retained Unicode 14 script-name exception table:
a word is a letter/digit/mark run, punctuation (including `_`) separates words,
and Common/Inherited letters do not contribute a script.

## Registry, exemptions and sections

The registry uses `research_swarm.world_facts.v1` and an `entries` list. Each
entry has a unique `id`, `category`, full `statement` (at least three match-text
tokens), `evidence` with `path` and `sha256`, `attested_by`, and a timezone-aware
`attested_at`. Evidence paths resolve relative to the registry file; missing or
changed evidence and unattested entries refuse the check. Categories and fields
are defined by `contracts/schemas/world_facts_v1.json`. No registry for the
repository's own project is supplied by this lane.

An exemptions file uses `research_swarm.world_facts_exemptions.v1` with `entries`
of `unit_sha256`, `reason`, `reviewed_by`, `attested_by`, and timezone-aware
`attested_at`. The exemption covers exactly the unit hash, regardless of which
trigger class selected it; duplicate hashes are refused. Result references use
the exemption's one-based position. A changed character that changes match text
voids the exemption. Changes erased by the specified normalisation retain it.

```sh
python3.11 scripts/world_facts.py unit-hash --text-string 'Funding rises in the toy economy.'
```

This helper hashes the entire supplied string as match text; supply exactly one
unit. It does not split a multi-sentence string into separate hashes.

A sections file uses `research_swarm.world_fact_sections.v1` and `sections`, a
list of exact renderer heading texts. Equality uses match text.

For every distinct heading match text, the number of paragraphs in the text files with that match text must equal the number of headings with that match text in the headings file; otherwise the check refuses, reporting the heading match text's SHA-256 and both counts: with `heading_not_found` when the text has fewer such paragraphs than the headings file has headings, and with `heading_ambiguous` when it has more.

With equal counts, the in-order embedding is unique; the check locates headings by that embedding and refuses with `heading_not_found` if the order cannot be satisfied.

A caller must exclude a table of contents from the supplied text, or ensure its
entries are not whole paragraphs. A paragraph merely repeating a heading's text
causes refusal rather than a guess. Text files are concatenated in `--text` order for heading
scope, while coverage never crosses paragraphs or files. A section extends from
after its heading to the next heading of the same or a higher level; subordinate
headings remain inside it. All non-heading units in a declared section require
coverage or exemption, including units without triggers. A heading containing a
pinned section word must be declared, otherwise
`undeclared_world_fact_section` fails the check. A declaration that is absent
from the supplied heading list also fails.

Headings themselves still receive the ordinary trigger rule; section declaration
alone does not attest heading text. A short triggered heading such as `Funding`
can use an attested unit-hash exemption. The section rule excludes all located
heading paragraphs from its additional coverage requirement.

Without `--headings`, sections are `unchecked` and the outcome is at most
`advisory_pass`, even when a sections file is supplied. `--require-headings`
refuses an absent heading file. An empty heading list is valid for an actually
heading-free document; the caller is responsible for its completeness.

## Independent model sweep

Use `research_swarm.world_fact_model_sweep.v1`, `vendor`, `manuscripts` (a list
of `file`/`sha256` bindings for exactly all text files), and `sentences` (a list
of `file`, `paragraph`, `unit_index`, `unit_sha256`, `pattern_class`). The field
name `sentences` is retained, but references are now plain-text units, not physical
lines. A finding spanning several units lists each one. Paths resolve relative
to the record. Each listed unit must be a member of the bound text at that exact
position and hash and must be covered or exempted. Extra/missing files, changed
bytes, duplicate files or duplicate unit/class pairs refuse consumption. Multiple
classes for one unit are allowed and produce one result row.

Supply `--author-vendor` independently of the sweep record. The sweep vendor must
differ after match-text normalisation. No vendor default is inferred from the
runtime or manuscript. Vendor aliases must be supplied consistently by the caller.
The result records the supplied flag verbatim in `author_vendor` and the sweep's
asserted vendor in `model_sweep_vendor`, including a vendor-separation refusal;
an absent flag or unavailable sweep vendor is null.
Model findings select units without changing the deterministic trigger predicate:
`classes` contains only deterministic triggers; `model_classes` records the sweep.
An empty findings list is valid and attests that the vendor found none.
`--require-model-sweep` refuses an absent record; without a record the outcome is
at most advisory. The module validates and consumes a record, never performs a
sweep itself.

## Outcomes and invocation

```sh
python3.11 scripts/world_facts.py check --registry registry.json \
  --text paper.txt --headings headings.json --sections sections.json \
  --model-sweep sweep.json --author-vendor codex \
  --require-headings --require-model-sweep --out /tmp/world-facts-result.json
```

`fail` means an uncovered selected unit or invalid input. `advisory_pass` means
no uncovered selected unit and no validation error, but headings or the model
sweep are absent. `pass` requires both and all checks succeeding. `fail` exits
nonzero; `advisory_pass` also exits nonzero unless `--allow-advisory` is supplied.
The result schema is `contracts/schemas/world_facts_result_v1.json`.

The result contains hashes of every input, including the trigger manifest and
registry evidence, plus selected-unit positions, hashes, classes, coverage
references, counts, section/sweep state and error codes. Model-only findings also
get rows. It contains no manuscript text or exemption reasons. Uncovered units
are printed on standard output for human inspection. Keep that output private if
the manuscript is private. Refused inputs produce `fail` and may have incomplete
unit counts; an unreadable input has a null digest. Unexpected input errors produce
`internal_error:<exception class>` and a failing result without exception details.
The command writes only the named `--out` path. Before reading anything, it refuses
`output_would_overwrite_input` if the resolved output equals any input argument,
the trigger file or its manifest; a later comparison also protects registry evidence.
The output must not exist (`out_exists`); it is created exclusively, so an earlier
or concurrently created result is never overwritten. A protected or existing
output is refused without writing a result. Tests use temporary folders.

## Worked synthetic examples

The following fixtures are fictional. Their evidence files explicitly attest to
synthetic examples, not real approvals, deposits, sponsors or people.

| Mode | Fixture directory | Full attested sentence |
|---|---|---|
| empirical | `tests/fixtures/m8_world_facts/empirical/` | The synthetic observations were provided under the fictional Example licence. |
| modeling | `tests/fixtures/m8_world_facts/modeling/` | The toy solver code is deposited in the fictional Example archive. |
| hybrid | `tests/fixtures/m8_world_facts/hybrid/` | The fictional Example sponsor funded this synthetic demonstration. |

Each directory contains `paper.txt`, `headings.json`, `sections.json`,
`registry.json`, `sweep.json`, and `evidence.txt`. For example:

```sh
python3.11 scripts/world_facts.py check \
  --registry tests/fixtures/m8_world_facts/empirical/registry.json \
  --text tests/fixtures/m8_world_facts/empirical/paper.txt \
  --headings tests/fixtures/m8_world_facts/empirical/headings.json \
  --sections tests/fixtures/m8_world_facts/empirical/sections.json \
  --model-sweep tests/fixtures/m8_world_facts/empirical/sweep.json \
  --author-vendor codex --require-headings --require-model-sweep \
  --out /tmp/empirical-world-facts.json
```

For the modeling example substitute `modeling` in all paths and use
`/tmp/modeling-world-facts.json`; for the hybrid example substitute `hybrid` and
use `/tmp/hybrid-world-facts.json`. All three produce `pass`. Altering one word
in their attested sentence makes it uncovered (and invalidates the old sweep's
text binding). Tests refresh that binding after mutation to demonstrate that
exact coverage independently rejects the altered sentence.

## Deferred items

| Item | Owner / boundary |
|---|---|
| Produce text and headings from the released artifact, including rendered metadata, and bind exports and results at the release gate | Later gate lane; no gate or renderer integration here |
| Attested registry for this repository's own project | Project owner; only synthetic fixture registries are provided here |
