# Calibration analysis

This standard-library module reads the private calibration journal and adds one
protocol-bound analysis record. It asks seats nothing new. Reviewer instructions
and the report schema ask for five decision probabilities; those probabilities
have no realised counterpart at a graded venue. Reinterpreting a rejection as a
low grade would contradict the instructions the seat reads. Graded analysis
therefore measures whether the existing severity signal orders real grades.
Only the kernel maps that signal to grade probabilities. It never scores a graded
case's five decision probabilities.

## Frozen definitions

`DEFINITIONS[1]` in `scripts/calibration_analysis.py` is exactly the following
mapping. A protocol must copy it into `analysis.definitions`, set
`analysis.version` to `1`, and freeze the whole `analysis` block before outputs
are read. Every command refuses differing definitions with
`analysis_definition_mismatch`, including a one-character difference.

```json
{
  "cases": "Unless stated otherwise a measure uses the rows of the latest journaled score of the protocol whose split is test and that are not unscorable.",
  "severity_weights": "Severity weights are fatal 1, major 0.5 and minor 0.",
  "evidence_severity": "The evidence_severity index sums severity weights for identification_causal_inference, data_measurement, robustness_inference and theory_model concerns per counted seat, then averages within each vendor with a counted seat and equally across those vendors.",
  "contribution_severity": "The contribution_severity index sums severity weights for contribution_novelty, relevance_generalizability and fit_scope concerns per counted seat, then averages within each vendor with a counted seat and equally across those vendors.",
  "top_three_severity": "The top_three_severity index is the mean severity weight of a counted seat's three top concerns, averaged within each vendor with a counted seat and equally across those vendors.",
  "rejection_probability": "For decision protocols only, rejection_probability is the row's pooled probability of the outcome group rejection.",
  "criterion": "The criterion grade:<dimension> ranks the case's level on that scale lowest first, while decision_group ranks rejection below every other group, and the prediction is always that a higher index goes with a lower rank.",
  "concordance": "Over unordered pairs of cases with different criterion ranks, score 1 when the lower-ranked case has the higher index, 0.5 when their indices are equal and 0 otherwise, and take the mean, undefined when there is no such pair.",
  "permutation": "List cases by id and, for k from 1 to permutations, order them by the hexadecimal sha256 of the UTF-8 bytes of <seed>:<k>:<case_id>, hand index values taken in id order to cases in that order, and set p to (1 + the number of permutations with concordance at least the observed one) / (permutations + 1).",
  "discrimination": "Discrimination passes if and only if the case count is at least min_cases, concordance is defined and at least concordance_min and p is at most p_max, otherwise failing with the first applicable reason insufficient_cases, no_informative_pairs, below_minimum or not_significant.",
  "decoy": "Order fault-finding-eligible cases by sha256 of <seed>:<case_id> and rotate their keys one position forward with wraparound, call every protocol scoring pass with scorer_payload(decoy key, this case's counted reports), verify against the decoy key and compute counted scores and decisive recall exactly as the core does, and pass decoy if and only if at least min_cases and at least two eligible cases have mean true decisive recall minus mean decoy decisive recall at least margin_min, with no payload field identifying a decoy.",
  "ranked_probability_score": "For levels 1 to K, cumulative probabilities F_1 through F_(K-1) and realised level l, ranked probability score is the sum over k of (F_k - 1[l <= k]) squared, lower is better, and skill is the base-rate score minus the forecast score.",
  "base_rate_shift": "From training cases set B_k = (count at or below level k + 0.5) / (n + 1), m to the mean index and F_k = sigmoid(logit(B_k) + b (x - m)), choosing b by 200 ternary-search iterations on [-20, 20] to maximise the sum of ln(max(1e-15, F_l - F_(l-1))) minus penalty / 2 times b squared, so b = 0 gives the base rates.",
  "leave_one_out": "Forecast each case from a base-rate-shift map fitted on the others, record mean score, mean base-rate score, mean skill, every fold's b and the map fitted on all cases, and label it diagnostic with no verdict.",
  "frozen_map": "For a protocol-frozen map giving dimension, index, levels, cumulative_base, mean_index, slope and source protocol hash, forecast every case from that map against cumulative_base alone and pass grade_forecast if and only if at least min_cases are scored and mean skill is strictly positive and at least skill_min, requiring a different frozen source protocol with no case shared with this protocol or refusing frozen_map_not_held_out."
}
```

## Commands and evidence

All evidence and result files written by this module remain inside an owner-only
corpus outside git. Numeric score inputs retain the core's outside-git path
semantics. Set
`SWARM_CALIBRATION_HOME`, pass `--corpus` before the command, or let the command
find the corpus ancestor of its protocol or analysis directory. No command needs
network access unless the owner has configured live scorers for `decoy run`.
Fixture scorers use their registered argv in a neutral `calibration-scorer-` working directory;
`panel_backend` scorers use the core's `blind_call`. No model choice is introduced
by this module.

```sh
python3.11 scripts/calibration_analysis.py --corpus "$PRIVATE_CORPUS" decoy run \
  --protocol "$PRIVATE_CORPUS/protocol.json"
python3.11 scripts/calibration_analysis.py --corpus "$PRIVATE_CORPUS" analyze \
  --protocol "$PRIVATE_CORPUS/protocol.json" --out "$PRIVATE_CORPUS/result"
python3.11 scripts/calibration_analysis.py --corpus "$PRIVATE_CORPUS" report \
  --analysis "$PRIVATE_CORPUS/result" --out "$PRIVATE_CORPUS/result.md"
```

`analysis.parameters` has these seven required keys; optional measures use null.
Bars in this invented example illustrate syntax and are not recommendations.
Secondary pairs inherit the primary permutation seed and permutation count.

```json
{
  "discrimination": {
    "criterion": "grade:quality", "index": "evidence_severity",
    "concordance_min": 0.7, "p_max": 0.05,
    "permutations": 999, "seed": "invented", "min_cases": 20
  },
  "secondary": [{"criterion": "grade:quality", "index": "top_three_severity"}],
  "decoy": {"seed": "invented", "margin_min": 0.3, "min_cases": 20},
  "base_rate_shift": {"dimension": "quality", "index": "evidence_severity", "penalty": 1},
  "frozen_map": null,
  "grade_forecast": null,
  "training_cutoff_assumed": "2025-01-01"
}
```

For a frozen test, `frozen_map` contains `dimension`, `index`, `levels` (the
protocol scale, lowest first), `cumulative_base`, `mean_index`, `slope` and
`protocol_sha256` (the source protocol hash); `grade_forecast` contains
`skill_min` and `min_cases`. The source must be present and frozen in this corpus,
different from the current protocol, with no case id shared across their full
case lists, including development cases. The map must equal the `fitted_map` in
a hash-verified, journaled `analysis_complete` record for that source protocol,
with the same dimension and index, or the command refuses
`frozen_map_unverified`. The current protocol freezes those numbers. This
binding does not prove that an owner did not inspect outcomes outside the journal.

The latest `score_complete` must match the core-loaded scores and cover every
`judge_complete` of the protocol. The module reuses `prepare_run` to check bound
runs and counted seats, `scorer_payload` to construct prompts,
`verify_judgments` to verify quotes, `counted_scores` to exclude self-judgments
and take other-vendor minima, and `measures_v2` to compute decisive recall.
It does not replace any of these core definitions.

Before any decoy call, all case/pass pairs are checked for permission to send
the rotated case's decision documents and the current case's manuscript to the
registered scorer provider. Every scorer also passes backend-specific routing,
model-alias and effort checks against the models file, and a binary-presence
check before any start. A preflight refusal journals nothing and uses a fixed
error code. Both `margin_min` and `penalty` must be strictly positive or the
command refuses `invalid_analysis_parameters`. Prompts, raw output and
verified judgments stay under
`analysis/<protocol_id>/decoy/<case_id>/<pass>/<attempt>/`.
`decoy_start`, `decoy_end` and `decoy_complete` contain identifiers and hashes,
never report, key or document text. Prompt and judgment hashes use canonical JSON,
as in the core; raw-output hashes use bytes. A start has a null output hash because no output exists yet.

A completed pair never runs again. Each pair has at most two counted attempts.
A `decoy_end` recording `launched: false` proves a pre-launch refusal and does
not consume that allowance. Other unsuccessful or interrupted starts count,
including verification failures. Each start has a unique attempt directory,
even when it does not count. Prompts are written after journaling the start;
an identical orphan prompt from an earlier interrupted run is accepted. A start
with no completion can be retried on the next invocation, under the corpus lock.
After two counted attempts without a completion the pair is closed as failed.
All other pairs still run. `decoy run` prints each pair's state, last
`decoy_end` status (`last_end_status`) and `attempts_remaining`; a completed or
closed pair has zero attempts remaining. Analysis refuses an
incomplete pair with `decoy_incomplete`; any closed failed pair makes the global
control fail with `decoy_call_failed`, and its unobserved recall and margin are
null rather than estimated. Fewer than two eligible cases makes no decoy calls
and fails `insufficient_cases`.

The result is `analysis.json`, validated against
`contracts/schemas/calibration_analysis_v1.json`. Its completion event pins file
bytes, protocol hash, canonical score hash, path and controls. If decoy is
requested, every event emitted here includes all required controls, marking
uncomputed controls fail; the analysis event sets decoy to its actual verdict.
Without decoy the controls map is empty. The record is fixture evidence when
any panel, key, true scorer or decoy scorer is a fixture. No raw report, key,
manuscript or decision prose enters the analysis record or Markdown report.

An existing `analysis_complete` for the same protocol and score hash after the
latest `score_complete` refuses `analysis_already_complete`, before writing or
journaling anything. Re-issuing an identical score permits analysis at a new
output directory to satisfy the core's ordering requirement. The core retains
every earlier control failure on that score hash: even a later passing analysis
cannot clear one. The core alone decides authority.

Global verdicts use all eligible test cases, across research modes. Mode figures
and secondary pairs carry no verdict. For decision protocols, a separately
labelled sensitivity analysis adds every case whose core score says `no_decision`,
counting it as rejection, including originally development cases as required by
the sensitivity exception; unscorable cases are still excluded. This is necessary
because the core itself marks `no_decision` rows development. Normal
discrimination continues to use only test rows.

Undefined concordance has null concordance and p with zero informative pairs.
Leave-one-out needs at least two cases to have a nonempty training fold; with
fewer cases it records `insufficient_cases`, empty folds and null means, retaining
the all-case map when possible. No diagnostic verdict is invented. Decoy has no
ordinal criterion, so its informative-pair field is null. Missing publication
dates or a null assumed cutoff enter an `unknown` descriptive group; a date
equal to the cutoff enters `on_or_after`. Missing key-preparer vendor is labelled
`manual`. These tables describe core consensus recall, with no pass bars.

Equal fit objectives resolve toward slope zero; a fit with no index variation
returns zero exactly, including singleton leave-one-out training folds.

## Worked examples with invented numbers

### Severity indices and pooling

A seat has fatal identification and minor theory concerns, major novelty and
fatal fit concerns, and a major exposition concern. Evidence severity is
`1 + 0 = 1`; contribution severity is `0.5 + 1 = 1.5`; exposition contributes
to neither. If its top three are fatal, major and minor, top-three severity is
`(1 + 0.5 + 0) / 3 = 0.5`. With two seats from vendor A at evidence severity
`1` and `0`, and one from vendor B at `0`, pooling is `((1+0)/2 + 0)/2 = 0.25`.
A missing seat supplies no index. A decision row with pooled rejection
probability `0.8` has rejection_probability index `0.8`.

### Concordance, permutation and discrimination

Three cases A, B and C have criterion ranks `1, 2, 3` and indices `3, 2, 1`.
All three pairs are correctly ordered, so concordance is `1`. Replacing the
first two indices by `2, 2` gives pair scores `0.5, 1, 1`, hence `5/6`.
If A and B instead share a criterion rank, their pair is excluded. If all
ranks are equal there are no informative pairs and concordance is undefined.

For seed `fixture`, case ids `a,b,c` and three permutations, the SHA-256 orders
are `a,c,b`, `b,c,a`, `c,b,a`. Taking index values `3,2,1` in id order and
handing them to those orders never reproduces perfect concordance, so
`p=(1+0)/(3+1)=0.25`, the smallest attainable p with three permutations.
With bars `min_cases=3`, `concordance_min=0.9`, `p_max=0.25` the perfect example
passes with three cases and three informative pairs; with `p_max=0.05` it fails
`not_significant`. Binary decision ranks use rejection below every other group.

### Decoy recall

Suppose the SHA-256 order is A, C, B: A receives C's key, C receives B's and B
receives A's. True decisive recalls `1, 0.5, 1` and decoy recalls `0, 0.5, 0`
have means `5/6` and `1/6`, giving margin `2/3`. With `min_cases=3` and
`margin_min=0.5`, decoy passes. A scorer matching every ground to every paper
gives true and decoy recall `1`, margin `0`, and fails that bar. These scores
still go through the core's positive-quote verification and other-vendor minima.

### Ranked probability score and the map

For three levels, cumulative forecast `0.2, 0.7` and realised level `2`, RPS is
`0.2^2 + (0.7-1)^2 = 0.13`. Base cumulative probabilities `0.4, 0.8` score
`0.4^2 + (0.8-1)^2 = 0.20`; skill is `0.07`.

Training levels `1,2,3` give smoothed cumulative base rates `1.5/4=0.375`
and `2.5/4=0.625`. Training indices `1,0.5,0` give mean index `0.5`.
At `b=0`, forecasts equal those base rates for every index. If the fitted
slope is `2`, a new index `1` gives cumulative probabilities about
`0.6200, 0.8192` by adding `1` to each base logit. The module determines the
slope with exactly 200 ternary iterations, using the frozen penalty; equal objective values keep the left interval and the final slope is the midpoint.

### Leave-one-out diagnostic and frozen test

For each of the three training cases above, leave it out and fit on the other
two. The fold holding out level `1` has cumulative base rates `0.5/3` and
`1.5/3` and mean index `0.25`; changing the held-out grade cannot change that
fold's map. The record retains each fold's slope, scores and full map, their
mean scores and skill, plus the all-case map. All of this is diagnostic.

For a separate frozen binary map with cumulative base `0.5`, mean index `0`
and slope `2`, new cases with indices `1,-1` and levels `1,2` each score about
`0.0142`; the base score is `0.25` and mean skill about `0.2358`. With
`min_cases=2` and `skill_min=0.1` this passes. Reversing the slope fails;
a zero slope has zero skill and fails even with `skill_min=0`. Any source case
shared with the test protocol refuses before the test is computed.

### Descriptive tables

If vendor A prepared a key and vendor B's counted seats achieve decisive recall
`0.5`, that case enters the `(A,B)` row. A second case at `1` makes its mean
`0.75`, with count `2` and both case ids retained. This is descriptive, not a
cross-vendor causal comparison. At an assumed `2025-01-01` cutoff, publication
dates `2024-01-01`, `2025-01-01` and unknown enter `before`, `on_or_after` and
`unknown`, respectively, each with its case list, count and recall means; each mean also records its non-null recall count.

## What these figures can and cannot show

Every figure here is an exact function of journaled evidence under definitions
frozen in the protocol; that rules out choosing a statistic after seeing results
through this tool. It does not give a small sample power: the record states the
number of cases and of informative pairs beside every verdict, and a pass on
twenty cases is a coarse result. The decoy control measures the rate of generic
or lenient matches; it does not show that matches on the true key are correct.
The severity index is one pre-registered summary of a report; a failed
discrimination test says that this summary does not track the grade, not that no
summary would. Leave-one-out figures are computed on the cases they describe and
are never called a forecast test.

The corpus journal is a local evidence chain, not an external notary. An owner
can rewrite private files outside this tool. No fixture test establishes real
panel discrimination or forecasting skill. The assumed training cutoff is a
descriptive assumption, not knowledge of a provider's actual training data.

## Definition-to-test map

All names below are in `tests/test_m7b_analysis.py`; tests use core-built mock
panels and fixture scorers without network or live models.

| Definition | Tests |
|---|---|
| cases | `test_latest_score_must_cover_every_judgment`, `test_cases_exclude_development_and_unscorable_and_singleton_decoy`, `test_decision_protocol_and_no_decision_sensitivity`, `test_no_decoy_controls_empty_and_insufficient_cases` |
| severity_weights | `test_indices_all_categories_severities_vendor_pooling_and_missing_seat` |
| evidence_severity | `test_indices_all_categories_severities_vendor_pooling_and_missing_seat` |
| contribution_severity | `test_indices_all_categories_severities_vendor_pooling_and_missing_seat` |
| top_three_severity | `test_indices_all_categories_severities_vendor_pooling_and_missing_seat` |
| rejection_probability | `test_known_decision_outcomes_all_modes_and_binary_ranks`, `test_decision_protocol_and_no_decision_sensitivity` |
| criterion | `test_concordance_ties_undefined_and_direction`, `test_known_decision_outcomes_all_modes_and_binary_ranks`, `test_decision_protocol_and_no_decision_sensitivity` |
| concordance | `test_concordance_ties_undefined_and_direction` |
| permutation | `test_permutation_hash_orders_replay_and_attainable_minimum` |
| discrimination | `test_discrimination_bars_and_each_reason` |
| decoy | `test_decoy_assignment_hash_rotation_no_self`, `test_decoy_incomplete_completed_not_rerun_and_true_only_passes`, `test_everything_scorer_zero_margin_fail_cannot_be_cured`, `test_provider_for_decoy_documents_checked_for_all_pairs_before_calls`, `test_failed_pair_retries_once_then_closes_and_fails_control`, `test_panel_backend_decoy_uses_core_blind_mechanics_and_replays` |
| ranked_probability_score | `test_ranked_probability_score_and_zero_slope` |
| base_rate_shift | `test_fitted_map_against_independent_grid_search`, `test_ranked_probability_score_and_zero_slope` |
| leave_one_out | `test_leave_one_out_map_excludes_held_out_level`, `test_tables_loo_modes_counts_and_no_raw_text_byte_stability` |
| frozen_map | `test_frozen_map_constructed_pass_fail_and_strict_positive_skill`, `test_frozen_map_shared_source_case_refused_without_writes`, `test_frozen_map_disjoint_source_integration`, `test_frozen_map_disjoint_source_negative_skill_fails` |

Binding and privacy are additionally covered by
`test_definitions_one_character_mismatch_refuses_each_command`,
`test_analysis_before_later_score_not_accepted_by_core_authority`,
`test_changed_scorer_registry_refused_before_analysis`,
`test_missing_required_control_is_explicit_failure_in_every_event`,
`test_decoy_output_tampering_refused`,
`test_private_paths_and_cli_error_redaction` and
`test_tables_loo_modes_counts_and_no_raw_text_byte_stability`.
`test_documentation_definitions_and_schema_reject_extra_raw_fields` checks the
literal definition copy and that the schema rejects raw report fields.

`tests/fixtures/m7b_analysis/analysis.json` is one numeric-only analysis produced
through the core-built synthetic corpus, with three cases across all research
modes and a passing true-only decoy control. Its hashes identify that temporary
fixture run; this static example does not convey authority or real calibration.
