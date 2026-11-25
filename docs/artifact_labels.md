# Artifact labels and sealed partitions

This module provides offline checks for empirical, modeling and hybrid programs.
It does not register gates, change existing manifests or build a manuscript. A
later integration must enumerate every source behind every reported value,
exhibit and claim, then run these checks before accepting a paper.

## Three labels

Every graph node records `path`, `sha256`, `declared_labels` and
`producing_run_id`. Paths resolve relative to the graph file. All three labels
are required, including on artifacts used only as context.

| Label | Values and meaning |
| --- | --- |
| `data_origin` | `observed`: measured in the world; `synthetic_by_design`: generated as part of the study by a declared command and seed; `illustrative`: invented to demonstrate a format; `fixture`: test data |
| `execution` | `executed`: a producing run id is recorded; `not_executed`: no execution evidence |
| `evidential_status` | `confirmatory`: reserved confirmation evidence; `exploratory`: exploration evidence |

`mixed_observed_synthetic` is a derived origin, never a root origin. A synthetic
root also requires a nonempty `generator_command` and an integer or nonempty
string `seed`. Zero is a valid seed; a boolean is not. An executed artifact
requires a nonempty `producing_run_id`, even when it is a derived artifact.
Run ids identify the producing records; this module checks their presence, not
the authenticity of an external execution service.

`derive --graph /tmp/run/graph.json` rewrites that graph with `derived_labels`
beside `declared_labels`. It checks file hashes and graph structure first and
leaves the graph untouched on those failures. `check` always recomputes labels;
edited or stale `derived_labels` do not influence acceptance. Both commands
reject missing nodes/files and cycles, including cycles containing context
edges. Two paths resolving to the same file cannot define separate nodes.

## Evidence and context

Edges point from input `source` to output `target`, with `kind` equal to:

- `evidentiary`: the output was computed from this input. For example, a raw
  measurement feeds a panel, which feeds an estimate.
- `context`: the input informed specification. For example, an exploratory
  probe informs a design memo, which specifies a confirmatory estimation run.

Only evidentiary inputs propagate labels. A node with no incoming evidentiary
edge is a root for label derivation, even if it has incoming context edges.
Roots take their declared labels. Every other node takes the componentwise join
of its evidentiary inputs' derived labels:

- `observed` and `synthetic_by_design` are incomparable. Their join is
  `mixed_observed_synthetic`; either alone remains itself. Mixed evidence stays
  mixed when combined with either. `illustrative` overrides all three;
  `fixture` overrides everything.
- `not_executed` overrides `executed`.
- `exploratory` overrides `confirmatory`.

Any disagreement between a declared and derived label fails `check`, including
a declaration that is more restrictive. Introduce a synthetic generator/seed
root as an evidentiary input when generation introduces synthetic data; do not
try to turn observed inputs into synthetic outputs by changing an output label.
An exploratory partition is an exploratory root. `check` takes a seal and refuses
any root declaring `confirmatory` whose SHA256 is absent from that seal, with
`unsealed_root_declared_confirmatory`, including roots outside paper lineages.
Context edges cannot turn an exploratory result into confirmatory evidence.
This module checks labels against the edges it is given. Neither the kind nor
the existence of an edge is authenticated here: a fabricated evidentiary edge
from a sealed file can pass these checks. The gate that integrates this module
must build the graph's edges from run records and refuse a hand-written graph.
Scientific provenance review must also check whether a declared context edge
actually carried computed data.

## Claim rules and paper sources

`check --graph /tmp/run/graph.json --claims /tmp/run/claims.json
--paper-sources /tmp/run/paper_sources.json --seal /tmp/run/seal.json
--mode hybrid` reads JSON. A `.yaml` extension is
also usable when the file contains JSON, as in the current claim ledger; this
stdlib module does not implement YAML parsing.

The claims ledger is an object with a nonempty `claims` list. Each claim has a
unique `claim_id` and a `type`. Additional ledger fields are ignored. The
paper-sources format is a JSON list:

```json
[
  {
    "claim_id": "C1",
    "claim_type": "computational",
    "source_artifacts": ["results/output.json", "exhibits/figure.csv"]
  }
]
```

Every ledger claim requires exactly one mapping with at least one graph path.
The mapping's type must equal the ledger type. Unknown claims and unsupported
types fail closed; this interface supports the six types below. Existing
`methodological` claims need a policy decision in the integrating lane; this
lane does not silently assign them a type or edit the existing ledger.

Every listed source **and every evidentiary ancestor** must be executed,
confirmatory, and free of illustrative or fixture origin. Context ancestors are
excluded. Diagnostic failures identify `artifact`, `claim` and `rule`; a graph
or seal failure without a specific claim uses `claim=<none>`.

| Claim type | Permitted origins |
| --- | --- |
| `descriptive`, `associational`, `causal` | `observed` only |
| `theoretical`, `computational` | `observed` or `synthetic_by_design` |
| `counterfactual`, empirical/modeling mode | `observed` or `synthetic_by_design` |
| `counterfactual`, hybrid mode | Must have both observed and synthetic evidentiary ancestry; `mixed_observed_synthetic` is allowed |

The graph has a required `mode`: `empirical`, `modeling` or `hybrid`. `check`
requires an independent `--mode` argument and refuses a graph whose declaration
differs (`graph_mode_mismatch`). The integrating gate must supply that argument
from project configuration, rather than reading it from the graph under check.
A hybrid counterfactual cannot pass with only synthetic inputs, even if its
declaration and cached labels appear consistent. At least one cited source
artifact must have both an observed root and a synthetic-by-design root in its
own evidentiary lineage. Citing an unrelated observed artifact alongside a
synthetic-only output does not establish this bridge. A claim may cite an
observed calibration estimate alongside a model output computed from synthetic
instances calibrated from that estimate. Every cited source is checked separately:
a source with synthetic-only evidentiary roots is refused, even when co-cited
with a bridged artifact. Observed-only sources remain allowed. Mixed evidence is refused for every other
mode/type pairing. Describe synthetic results as synthetic wherever reported;
checking that wording belongs to manuscript/panel integration.

## Seal before exploration

At program start, before any probe or design, reserve the confirmation partition
by a declared rule. Seal the held-out files for empirical work or the reserved
seed/instance files for computational work:

```sh
python3.11 scripts/artifact_labels.py seal --rule 'Reserve partition B before exploration' --files /tmp/run/partition_b.csv --out /tmp/run/seal.json
python3.11 scripts/artifact_labels.py verify-workspace --seal /tmp/run/seal.json --workspace /tmp/run/exploration
python3.11 scripts/artifact_labels.py verify-confirmatory --seal /tmp/run/seal.json --graph /tmp/run/graph.json --artifact results/estimate.json
```

`seal` writes the rule, timezone-aware UTC creation time, paths relative to the
seal, and the SHA256 of every listed file. It refuses to overwrite a record.
The caller must enumerate the entire partition, preserve the first record and
enforce ordering before exploration. A new timestamp alone cannot prove that
earlier exploration did not occur.

`verify-workspace` hashes regular files recursively, including symlinked files
and directories, and refuses any content matching a sealed hash even after a
rename. The original files need not be readable from exploration. Unreadable
members fail; symlink directory loops are visited only once. This is a snapshot
check, not operating-system isolation or a detector of partial/modified copies.

`verify-confirmatory` validates graph hashes and declarations, requires an
executed target with at least one sealed-content evidentiary ancestor, requires
every evidentiary root in the target's lineage, regardless of origin, to have a
SHA256 in the seal, and refuses any derived exploratory label in that
lineage (including the target). A sealed context input does not qualify. The
sealed ancestor can be several transformations upstream. Relabelling an
unsealed exploration partition therefore fails even when sealed evidence also
feeds the target. Bytes, root origins, edge kinds and the supplied seal still
need provenance review; these checks do not authenticate their authorship.
The seal timestamp is a durable record; runtime ordering and filesystem access
restrictions remain the caller's responsibility.

The world-facts check is a separate module, `scripts/world_facts.py`, documented
in `docs/world_facts.md`.

## Worked examples

The three fixture packs under `tests/fixtures/m8_artifact_labels/` contain
invented test bytes only. Their `observed` labels test policy, and make no claim
of real measurement. Tests materialize each pack into temporary directories.

1. **Empirical:** exploratory raw rows feed a panel and probe. The probe informs
   a design memo through context; the memo specifies an estimate through context.
   Separately, sealed confirmation rows feed a confirmation panel and estimate
   through evidence. The estimate derives observed/executed/confirmatory and
   supports a descriptive claim. Changing the probe-to-estimate connection into
   evidence taints the estimate as exploratory and fails confirmation checks.
2. **Modeling:** a declared generator with seed 17 produces reserved instances.
   Its source code is recorded as context, while instances feed experiment
   outputs as evidence. The output derives synthetic/executed/confirmatory and
   supports a computational claim. Presenting it as descriptive fails. Tests
   rerun the tiny generator offline and verify the reserved instance bytes.
3. **Hybrid:** observed rows feed an estimate. That estimate and a declared
   synthetic draw root jointly feed calibrated instances, which feed a model
   output. The result derives mixed/executed/confirmatory and supports a
   counterfactual claim. Deleting the observed evidentiary bridge fails even if
   every remaining synthetic declaration is internally consistent.

## Reproduction and limits

```sh
PYTHONDONTWRITEBYTECODE=1 python3.11 -m unittest discover -s tests -p "test_m8_artifact_labels.py"
PYTHONDONTWRITEBYTECODE=1 python3.11 -m unittest discover -s tests
PYTHONDONTWRITEBYTECODE=1 make gate
```

Tests and command examples place outputs in temporary directories. No model,
network, dependency installation, manuscript parse for claim sources, or
operating-system seal enforcement is involved. The schemas describe the v1
interfaces; graph/claim consistency, file integrity
and provenance joins are checked by the command implementation.
