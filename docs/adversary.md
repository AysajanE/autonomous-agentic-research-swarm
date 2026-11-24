# Executed rivals

A rival is a concrete alternative explanation for a registered claim. It names
an executable test and a decision rule stating both what would support the rival
and what would rule it out. The adversary comes from a different vendor than the
author. Its findings are executed tests, never opinions. A reasoned exception
addresses coverage but does not count as a tested rival.

The decision rule is declared before the result. Otherwise the adversary could
choose a favourable threshold after seeing the numbers. `declare` appends the
rule's UTF-8 SHA256, a hash of the full declaration, and a UTC time to
`declarations.jsonl`. `record` appends a result event, binding the evidence,
classification and claim-statement hash. Both journal order and time must put
the declaration before the result. IDs cannot be reused. Declared claim, family,
explanation, test and rule are immutable; recorded results are immutable. Use a
new ID for a new test. The journal is append-only in this interface; it is not a
cryptographic attestation against someone rewriting both files. Preserve it in
the program's durable history.

## Program layout and commands

Run with Python 3.11, using only its standard library. The nearest ancestor of
the registry containing `contracts/project.yaml` is the program root. Its
top-level `mode` selects `empirical`, `modeling` or `hybrid`. The claim ledger is
`contracts/claims.yaml`, using the repository's JSON-in-YAML convention, with
`claim_id`, `statement` and optional boolean `headline` (absent means false).
The registry follows `contracts/schemas/rival_registry_v1.json` and normally
lives at `reports/adversary/rivals.json`. Its journal is always the sibling
`declarations.jsonl`. A program must carry `contracts/adversary/manifest.json`
and all three batteries. Script and output paths are relative to the program
root; absolute paths, parent traversal and symlinks escaping that root fail.

Create an initial registry with the actual vendor identities:

```json
{
  "schema_version": "research_swarm.rival_registry.v1",
  "adversary_vendor": "opponent_vendor",
  "author_vendor": "author_vendor",
  "rivals": []
}
```

Use canonical provider identities, not model names or aliases. Vendor comparison
ignores surrounding whitespace and case; this interface does not authenticate
the supplied identities.

```sh
python3.11 scripts/adversary.py declare --registry reports/adversary/rivals.json \
  --rival '{"id":"R1","claim_id":"C1","family":"other","rival":"A nuisance input explains the result.","test":"Run scripts/check_nuisance.py with the nuisance input removed.","decision_rule":"Support if the contrast is nonpositive; rule out if it is positive."}'

# Run the declared test before recording its observed result.
python3.11 scripts/check_nuisance.py
python3.11 scripts/adversary.py record --registry reports/adversary/rivals.json \
  --id R1 --result '{"result":"The contrast remains two units.","script":"scripts/check_nuisance.py","output":{"path":"reports/adversary/contrast.json","sha256":"REPLACE_WITH_OUTPUT_SHA256"},"classification":"ruled_out"}'

python3.11 scripts/adversary.py check --registry reports/adversary/rivals.json
python3.11 scripts/adversary.py coverage --registry reports/adversary/rivals.json
python3.11 scripts/adversary.py report --registry reports/adversary/rivals.json \
  --out reports/adversary/report.md
python3.11 scripts/adversary.py rerun --registry reports/adversary/rivals.json --id R1
```

The example needs an existing claim, test script and its actual output hash.
`--rival` and `--result` accept inline JSON objects. The record command supplies
`recorded_at` and `claim_statement_sha256` itself. Registry mutations require an
existing registry and parent directory. Reports write only the supplied output
file, whose parent must exist. Coverage and reports have stable sorting and no
generation timestamp.

For an exception, declare the rival first, then use:

```sh
python3.11 scripts/adversary.py mark --registry reports/adversary/rivals.json \
  --id R2 --status untestable --reason 'Independent units needed for this test are unavailable.'
```

`not_applicable` requires an explanation of why the family does not apply;
`untestable` requires an explanation of what prevents testing. Neither is a
finding that rules out the rival. The interface is for a single writer per
program; journal-first writes fail closed if interrupted and need owner repair.

## Classifications and author obligations

- `ruled_out`: report the executed test and retain the decision rule, numbers
  and hashed output. The conclusion is limited to that test's resolving power.
- `supported`: narrow or revise the headline statement in the claim ledger.
  `check` fails while its SHA256 equals the statement hash captured at record
  time. A changed hash proves a textual revision; whether that revision
  adequately responds to the finding remains a review judgment.
- `undecidable_with_this_data`: state a concrete `deciding_experiment`. Report
  the unresolved rival alongside the claim; it has not been ruled out.

For every headline claim, every battery family needs at least one `tested`
rival, or a `not_applicable` / `untestable` entry with a nonblank reason. A
`declared` entry alone cannot satisfy coverage. `other` accommodates additional
rivals and cannot replace any required family. Every tested rival, including
one on a non-headline claim, needs a journaled declaration and result, an
existing script, and an output matching its SHA256. No-headline programs return
`no_headline_claims` after registry, battery and evidence integrity checks pass.
Failures identify claim, family and violated rule; `*` means program-wide.

## Batteries

`contracts/adversary/batteries/empirical.json` covers reverse causality or
simultaneity, omitted common shocks, measurement/proxy validity, estimator/error
process/functional-form dependence, windows/regimes, multiplicity, placebo or
pre-trend failure, the unit of inference, and external validity.

`modeling.json` covers trivial baselines (both bounds, a myopic rule and the
starting point), benchmark error, discriminating instances, tuning/compute
budgets, inherited initialisation, policy-class confounds, duplicated units or
shared seeds, selective metrics, stopping rules, tested range, and alignment
between theoretical assumptions and experiments.

`hybrid.json` contains every family from both, plus propagation of parameter
uncertainty, calibration/validation overlap, and counterfactual support. Each
family has a stable ID, description and adversary prompt. The manifest pins all
three files by SHA256; a changed battery refuses operation until an explicitly
reviewed contract revision updates its pin.

## Reproduction and limits

`rerun` runs each tested script with the invoking project interpreter
(`sys.executable`), a 60-second limit, and the temporary program copy as working
directory. Scripts take no arguments, obtain inputs relative to that directory,
and write the registered output path. Each rival gets a fresh copy; its old
output is removed before execution, so a script doing nothing cannot pass.
The resulting bytes must match the recorded SHA256. Any output drift, missing
output, timeout or nonzero exit fails. Omit `--id` to rerun all tested rivals.

The copy excludes `.git`, `.xv`, `.venv`, Python caches and symlinks. Bytecode
generation is disabled, Python path overrides are removed, and home/temp paths
point into the temporary directory. The command writes no registry or journal
and directs script writes into the copy. This is a working-copy isolation
mechanism, not an OS security sandbox for untrusted scripts: scripts must use
relative paths and stay offline. No models, network access or live adversary
agent are involved. This module is not yet wired into `rigor_sections` or any
new gate; the fixtures establish plumbing, not live scientific acceptance.
