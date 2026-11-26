---
schema_version: research_swarm.prereg_lock.v1
phase: 2b
status: draft
locked_at_utc: null
locked_sha256: null
locked_by: null
lock_version: 0
---

# Analysis-plan preregistration

Draft hypotheses use one line per hypothesis in the form `- H1: Statement`.
This starter is unlocked; `scripts/swarm.py lock-prereg --phase 2b --locked-by
<name>` activates it.

## Statistical reporting plan

Review these choices before locking. The series and regime parameters must match
the active pack; this starter uses its reference defaults. Lock validation and
the reporting gate use the same validator.

```json
{
  "statistical_reporting": {
    "vce": "newey_west",
    "lags": 0,
    "regime_breaks": {
      "method": "bai_perron_dynamic_programming_piecewise_constant",
      "series": "str",
      "max_breaks": 3,
      "min_segment": 90,
      "imposed_date": "2024-03-13"
    },
    "specification_curve": {
      "construction_variants": {
        "keying": ["rollup_day", "date_aggregate"],
        "missingness": ["drop", "zero_fill"]
      },
      "analysis_variants": [
        {"id": "base", "estimator": "regime_difference", "regime_date": "2024-03-13"}
      ],
      "survival_threshold": 1
    }
  }
}
```

