"""Offline rejection witnesses shared with the golden tier."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import tempfile
from unittest import mock

from runtime_test_utils import REPO_ROOT, chdir, load_swarm_module, scaffold_runtime_repo
swarm = load_swarm_module()
import quality_gates


class RoutingRejectionCases:
    def test_gate_rejects_pins_undeclared_aliases_and_efforts(self):
        framework = json.loads((REPO_ROOT / "contracts/framework.json").read_text())
        # This test's declarations are independent of the shipped values.
        framework["model_families"] = {"claude": ["fable", "opus", "sonnet"]}
        framework["effort_levels"] = ["xhigh"]
        framework["operator_owned_shared_surfaces"].append("reports/status/binding/")
        for key in ("planner", "integrity_audit"):
            framework["executors"][key].update(model="fable", effort="xhigh")
        framework["executors"]["referee_panel"][0].update(model="fable", effort="xhigh")
        for role in ("planner", "integrity_audit", "referee_panel"):
            for field, invalid in (("model", "example-pin-123"), ("model", "opus.latest"),
                                   ("model", "undeclared"), ("effort", "undeclared")):
                with self.subTest(role=role, field=field, invalid=invalid), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    scaffold_runtime_repo(root)
                    candidate = copy.deepcopy(framework)
                    member = candidate["executors"][role]
                    if isinstance(member, list):
                        member = member[0]
                    member[field] = invalid
                    (root / "contracts/framework.json").write_text(json.dumps(candidate))
                    with chdir(root):
                        result = quality_gates.gate_framework_contract()
                        panel = quality_gates.gate_referee_rubrics()
                    self.assertFalse(result.ok, result.details)
                    expected = "model_not_declared_alias" if field == "model" else "effort_not_declared"
                    self.assertIn(expected, str(result.details))
                    if role == "referee_panel":
                        self.assertFalse(panel.ok, panel.details)
                        self.assertIn(expected, str(panel.details))

    def test_live_mock_science_refused_before_side_effects(self):
        for name in ("supervise", "loop", "tmux-start", "tick"):
            with self.subTest(command=name):
                args = swarm.build_parser().parse_args([name])
                args.executor_backend = "codex"
                with (
                    mock.patch.object(swarm, "_repo_root", return_value=REPO_ROOT),
                    mock.patch.object(swarm, "_require_containment") as containment,
                    mock.patch.object(swarm, "_preflight_strict_sync_requirements", side_effect=AssertionError("started_without_mock_science_guard")) as preflight,
                    mock.patch.object(swarm, "_tmux_ensure_session") as tmux,
                    mock.patch.object(swarm, "_supervise_cycle") as cycle,
                    self.assertRaisesRegex(SystemExit, "mock_science_refused"),
                ):
                    args.func(args)
                containment.assert_not_called()
                preflight.assert_not_called()
                tmux.assert_not_called()
                cycle.assert_not_called()
