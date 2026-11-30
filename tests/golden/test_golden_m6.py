from __future__ import annotations

from pathlib import Path
import sys
import unittest

TESTS = Path(__file__).resolve().parents[1]
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from m6_live_path_cases import LivePromptCases, PlannerPassCases  # noqa: E402


class GoldenM6Tests(unittest.TestCase):
    _assert_real_task_prompt = LivePromptCases._assert_real_task_prompt
    test_G11_worker_receives_assignment_and_charter = LivePromptCases.test_real_worker_receives_assignment_and_charter
    test_G12_operator_receives_assignment_and_charter = LivePromptCases.test_real_operator_receives_assignment_and_charter
    test_G13_incomplete_prompt_blocks_every_executor = LivePromptCases.test_placeholder_free_template_blocks_before_every_executor
    _assert_live_planner_pass = PlannerPassCases._assert_live_planner_pass
    test_G14_live_triage_renders_project_mode_and_pass_kind = PlannerPassCases.test_live_triage_renders_project_mode_and_pass_kind
    test_G15_live_replan_uses_supported_actions = PlannerPassCases.test_live_replan_renders_project_mode_and_pass_kind
