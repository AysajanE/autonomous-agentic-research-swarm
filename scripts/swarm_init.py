#!/usr/bin/env python3
"""Create a project-pack scaffold for the repo-native research kernel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil


KERNEL_ROOT = Path(__file__).resolve().parents[1]
MODES = ("empirical", "modeling", "hybrid")


def _write_text(root: Path, relpath: str, content: str) -> None:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _write_json(root: Path, relpath: str, payload: object) -> None:
    _write_text(root, relpath, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _copy_kernel_contract(root: Path, relpath: str) -> None:
    source = KERNEL_ROOT / relpath
    target = root / relpath
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _scaffold_pack(mode: str) -> dict[str, object]:
    base = json.loads((KERNEL_ROOT / "contracts" / "pack.json").read_text(encoding="utf-8"))
    major = json.loads((KERNEL_ROOT / "contracts/kernel_interface.json").read_text())["kernel_version"].split(".")[0]
    base["kernel_requires"] = f">={major}.0.0,<{int(major) + 1}.0.0"
    # Public legacy records belong to the source project, never a new pack.
    base.get("integrity", {}).pop("run_record_host_path_legacy_sha256", None)
    base["scaffold"] = True
    base["project"] = {
        "package_name": f"new-{mode}-research-pack",
        "mode": mode,
        "primary_metric_label": "Primary model result" if mode == "modeling" else "Primary research metric",
    }
    base["workflow"] = {
        "network_workstreams": ["data", "literature"],
        "local_etl_workstreams": [] if mode == "modeling" else ["data"],
        "operator_workstream": "operations",
        "literature_workstream": "literature",
        "integration_ready_eligible_workstreams": ["contracts", "integration", "operations"],
    }
    empirical_paths = {
        "registry": "registry/entities.csv",
        "panel_schema_index": "contracts/schemas/panel_schema.yaml",
        "primary_panel_schema": "contracts/schemas/primary_panel_v1.json",
        "decomposition_panel_schema": "contracts/schemas/decomposition_panel_v1.json",
        "rent_components_schema": "contracts/schemas/components_v1.json",
        "primary_panel": "data/processed/primary_panel.csv",
        "primary_panel_sample": "data/samples/primary_panel_sample.csv",
        "primary_panel_manifest_glob": "data/processed_manifest/primary_panel_*.json",
        "primary_panel_manifest_pattern": "data/processed_manifest/primary_panel_{date}.json",
        "vendor_panel": "data/processed/comparison_panel.csv",
        "vendor_panel_sample": "data/samples/comparison_panel_sample.csv",
        "vendor_panel_manifest_pattern": "data/processed_manifest/comparison_panel_{date}.json",
        "rent_components": "data/processed/components.csv",
        "rent_components_sample": "data/samples/components_sample.csv",
        "rent_components_manifest_pattern": "data/processed_manifest/components_{date}.json",
        "decomposition": "data/processed/decomposition.csv",
        "decomposition_sample": "data/samples/decomposition_sample.csv",
        "decomposition_manifest_pattern": "data/processed_manifest/decomposition_{date}.json",
    }
    modeling_paths = {
        "model_spec": "contracts/model_spec.md",
        "instances_dir": "contracts/instances",
        "experiments_dir": "contracts/experiments",
    }
    if mode == "empirical":
        base["paths"] = empirical_paths
    elif mode == "modeling":
        base["paths"] = modeling_paths
    else:
        base["paths"] = {**empirical_paths, **modeling_paths}
    base["protocol"] = {"required_headings": ["## Inclusion criteria"]}
    base["paper"] = {
        "entrypoint": "reports/paper/index.qmd",
        "build_dir": "reports/paper/build/",
        "artifact_basename": "working_paper",
        "render_manifest": "render_manifest.json",
        "verified_include_targets": [],
    }
    base["presentation"] = {
        "workflow_poster": {
            "research_question": f"What is the primary {mode} research question?",
            "metric_definition": base["project"]["primary_metric_label"],
            "vertical_slice": [
                {"task_id": "T010", "accent": "teal", "title": "Contracts", "description": "Define the project-owned scientific contracts."},
                {"task_id": "T020", "accent": "rust", "title": "Implementation", "description": "Author the pack-owned science body."},
                {"task_id": "T030", "accent": "slate", "title": "Validation", "description": "Validate declared artifacts and assumptions."},
                {"task_id": "T040", "accent": "green", "title": "Report", "description": "Build the reviewable research output."},
            ],
        }
    }
    empirical_analysis = {
        "validation_bundle": [],
        "panel_columns": {
            "date": "observation_date",
            "entity": "entity_id",
            "denominator": "denominator_value",
            "numerator": "numerator_value",
            "metric": "primary_metric",
        },
        "regime_series": ["primary_metric", "numerator_value", "denominator_value"],
        "regime_defaults": {
            "series": "primary_metric",
            "max_breaks": 1,
            "min_segment": 2,
            "imposed_date": "2000-01-01",
        },
        "outputs": {
            "ecosystem_figure": "reports/figures/primary.svg",
            "ecosystem_figure_data": "reports/figures/primary.data.json",
            "regime_figure": "reports/figures/secondary.svg",
            "regime_figure_data": "reports/figures/secondary.data.json",
            "regime_table_csv": "reports/tables/summary.csv",
            "regime_table_markdown": "reports/tables/summary.md",
            "paper_values": "reports/paper/paper_values.json",
            "exhibits_manifest": "reports/exhibits/manifest.json",
        },
        "exhibits": {
            "ecosystem_timeseries": "primary_figure",
            "post_regime_figure": "secondary_figure",
            "regime_summary": "summary_table",
        },
    }
    modeling_analysis = {
        "validation_bundle": [],
        "outputs": {
            "model_summary": "reports/models/summary.json",
            "paper_values": "reports/paper/paper_values.json",
            "exhibits_manifest": "reports/exhibits/manifest.json",
        },
        "exhibits": {"model_result": "primary_model_result"},
    }
    if mode == "empirical":
        base["analysis"] = empirical_analysis
    elif mode == "modeling":
        base["analysis"] = modeling_analysis
    else:
        base["analysis"] = {
            **empirical_analysis,
            "outputs": {
                **empirical_analysis["outputs"],
                "model_summary": "reports/models/summary.json",
            },
            "exhibits": {
                **empirical_analysis["exhibits"],
                "model_result": "primary_model_result",
            },
        }
    base["historical_manifest_replacements"] = {}
    return base


def create_scaffold(output: Path, mode: str) -> Path:
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output_not_empty:{output}")
    output.mkdir(parents=True, exist_ok=True)

    for relpath in (
        "contracts/framework.json",
        "contracts/kernel_interface.json",
        "contracts/schemas/kernel_interface_v1.json",
        "contracts/schemas/pack_config_v1.json",
        "contracts/schemas/swarm_run_manifest_v2.json",
        "contracts/schemas/judge_review_log_v2.json",
        "contracts/schemas/judge_review_log_v3.json",
        "contracts/schemas/referee_report_v1.json",
        "contracts/schemas/referee_report_v2.json",
        "contracts/prompts/worker.md",
        "contracts/prompts/operator.md",
        "contracts/prompts/planner.md",
        "contracts/prompts/judge.md",
        "contracts/prompts/referee.md",
        "contracts/prompts/integrity_auditor.md",
        "contracts/prompts/manifest.json",
        "docs/prompts/planner.md",
        "docs/prompts/worker.md",
        "docs/prompts/judge.md",
        "docs/prompts/operator.md",
    ):
        _copy_kernel_contract(output, relpath)
    shutil.copytree(KERNEL_ROOT / "contracts/rubrics", output / "contracts/rubrics")
    _write_json(output, "contracts/pack.json", _scaffold_pack(mode))
    _write_text(
        output,
        "contracts/project.yaml",
        f"project_id: new-{mode}-project\nproject_name: new-{mode}-project\nmode: {mode}\nstatus: scaffold\n",
    )
    _write_json(output, "contracts/claims.yaml", {"schema_version": "research_swarm.claims.v1", "description": "Empty scaffold claim ledger.", "claims": []})
    _write_text(output, "contracts/model_spec.md", "# Model Spec Lock\n\nStatus: scaffold; no scientific assumptions are locked.\n")
    _copy_kernel_contract(output, f"contracts/program_templates/{mode}.yaml")
    _write_text(output, "contracts/program_template.yaml", f"reference: contracts/program_templates/{mode}.yaml\nreference_only: true\n")
    _write_json(output, "contracts/venue.yaml", {"schema_version": "research_swarm.venue.v1", "status": "reference_only", "reference_scope": "Replace before submission.", "target_venue": None})
    _write_json(output, "contracts/authorship.yaml", {"schema_version": "research_swarm.authorship.v1", "status": "reference_only", "authors": []})
    _write_json(output, "contracts/manuscript_sections.yaml", {"schema_version": "research_swarm.manuscript_sections.v1", "status": "scaffold", "canonical_section_ids": [], "section_headings": {}})
    for name, phase in (("data_construction.lock.md", "2a"), ("analysis_plan.lock.md", "2b")):
        _write_text(output, f"docs/prereg/{name}", f"# Preregistration lock {phase}\n\nStatus: scaffold-inactive\n")

    _write_text(output, ".orchestrator/README.md", "# Orchestrator\n\nNo tasks are instantiated yet.\n")
    _write_text(output, ".orchestrator/workstreams.md", "# Workstreams\n\nScaffold: define pack-specific workstreams before execution.\n")
    for folder in ("backlog", "active", "integration_ready", "ready_for_review", "blocked", "done", "handoff", "mock_transcripts"):
        _write_text(output, f".orchestrator/{folder}/README.md", f"# {folder}\n")
    for folder in ("status", "figures", "tables", "paper", "validation", "models", "replication", "exhibits"):
        _write_text(output, f"reports/{folder}/README.md", f"# {folder}\n\nScaffold; no built artifacts.\n")
    _write_text(
        output,
        "src/analysis/project_analysis.py",
        '"""Pack-owned science placeholder. Replace with this project\'s analysis implementation."""\n\n'
        "def main() -> int:\n"
        "    raise SystemExit(\"project science body is not implemented\")\n\n"
        "if __name__ == \"__main__\":\n"
        "    raise SystemExit(main())\n",
    )

    kernel = KERNEL_ROOT.as_posix()
    _write_text(
        output,
        "Makefile",
        ".PHONY: gate test scaffold-task-gate\n"
        f"KERNEL_ROOT ?= {kernel}\n"
        "PYTHON ?= python3.11\n\n"
        "gate:\n\t$(PYTHON) $(KERNEL_ROOT)/scripts/quality_gates.py --repo $(CURDIR)\n\n"
        "test: gate\n\n"
        "scaffold-task-gate:\n\t@test -f contracts/pack.json\n",
    )
    _write_text(
        output,
        "README.md",
        f"# New {mode} research pack\n\n"
        "This is an inactive project-pack scaffold. Replace `contracts/pack.json`, "
        "`contracts/project.yaml`, the referenced program template, venue/authorship references, "
        "and preregistration locks before creating tasks. Kernel code remains under `KERNEL_ROOT/scripts`; "
        "a new pack must also replace the placeholder under `src/analysis/` with its own science code. "
        "The scaffold validates contracts and orchestration, but does not provide a runnable science pipeline.\n\n"
        "Run `make gate` to verify pack compatibility and scaffold shape.\n",
    )
    return output


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="swarm_init.py")
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output = args.output or Path(f"swarm-pack-{args.mode}")
    try:
        created = create_scaffold(output, args.mode)
    except ValueError as exc:
        print(str(exc))
        return 2
    print(created)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
