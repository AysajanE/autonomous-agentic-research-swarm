from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/m7b_venue_profiles"
EXISTING_FIXTURES = ROOT / "tests/fixtures/m7_venue_panel"
NEW_PROFILES = ("elife", "iclr")
spec = importlib.util.spec_from_file_location("m7b_venue_panel", ROOT / "scripts/venue_panel.py")
panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel)


class VenueProfilesTest(unittest.TestCase):
    def test_new_profiles_fill_both_instruction_versions(self):
        schema = panel.read_json(panel.SCHEMAS / "venue_panel_plan_v1.json")
        roles = schema["$defs"]["seat"]["properties"]["role"]["enum"]
        for venue in NEW_PROFILES:
            expected = (panel.VENUES / "profiles" / f"{venue}.md").read_text(encoding="utf-8")
            for version in panel.INSTRUCTION_FILES:
                instructions, profile, _ = panel.checked_texts(venue, version)
                self.assertEqual(profile, expected)
                for role in roles:
                    if version == "v1" and role == "referee_modeling":
                        continue
                    with self.subTest(venue=venue, version=version, role=role):
                        prompt = panel.build_prompt(instructions, profile, role, "Synthetic document.")
                        self.assertIn(expected, prompt)
                        self.assertNotIn("{ROLE}", prompt)
                        self.assertNotIn("{VENUE_PROFILE}", prompt)

    def test_new_profiles_have_no_slots_or_prohibited_outcome_identifiers(self):
        for venue in NEW_PROFILES:
            text = (panel.VENUES / "profiles" / f"{venue}.md").read_text(encoding="utf-8")
            for token in ("{ROLE}", "{VENUE_PROFILE}", "desk_reject", "reject_after_review",
                          "major_revision", "minor_revision"):
                with self.subTest(venue=venue, token=token):
                    self.assertNotIn(token, text)

    def test_all_venue_profiles_keep_the_existing_shape(self):
        profiles = sorted(path for path in (panel.VENUES / "profiles").glob("*.md")
                          if path.name != "SOURCES.md")
        reference = (panel.VENUES / "profiles/management_science.md").read_text(encoding="utf-8")
        pattern = r"(?:\A|\n\n)\*\*([^*\n]+)\*\*"
        expected = re.findall(pattern, reference)
        self.assertEqual(len(expected), 5)
        self.assertEqual(len(profiles), 7 + len(NEW_PROFILES))
        for path in profiles:
            with self.subTest(profile=path.name):
                text = path.read_text(encoding="utf-8")
                self.assertGreaterEqual(len(text.split()), 300)
                self.assertLessEqual(len(text.split()), 600)
                lead_ins = re.findall(pattern, text)
                self.assertEqual(len(lead_ins), 5)
                for index in (0, 1, 3):
                    self.assertEqual(lead_ins[index], expected[index])
                self.assertRegex(lead_ins[2].lower(), r"\bprocess\b")
                self.assertTrue(lead_ins[4].startswith("Public figures"))

    def test_manifest_exactly_pins_all_profiles_models_and_instructions(self):
        paths = sorted((panel.VENUES / "profiles").glob("*.md"))
        pins = panel.read_json(panel.VENUES / "manifest.json")["sha256"]
        expected = {"models.json", *panel.INSTRUCTION_FILES.values(),
                    *(path.relative_to(panel.VENUES).as_posix() for path in paths)}
        self.assertEqual(set(pins), expected)
        for name, digest in pins.items():
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256((panel.VENUES / name).read_bytes()).hexdigest(), digest)
        for path in paths:
            for version in panel.INSTRUCTION_FILES:
                with self.subTest(profile=path.name, version=version):
                    panel.checked_texts(path.stem, version)

    def test_mock_panels_validate_and_summarize_all_three_modes(self):
        reports = [panel.read_json(path) for path in EXISTING_FIXTURES.glob("report*.json")]
        expected_roles = {report["role"] for report in reports}
        for venue in NEW_PROFILES:
            for mode in ("empirical", "modeling", "hybrid"):
                with self.subTest(venue=venue, mode=mode), tempfile.TemporaryDirectory() as temp:
                    plan_path = FIXTURES / f"plan_{venue}_{mode}.json"
                    plan = panel.read_json(plan_path)
                    self.assertEqual(plan["venue"], venue)
                    self.assertEqual(plan["instructions_version"], "v2")
                    roles = [seat["role"] for seat in plan["seats"]]
                    self.assertCountEqual(roles, expected_roles)
                    document = panel.read_json(EXISTING_FIXTURES / f"plan_v2_{mode}.json")["seats"][0]["document"]
                    for seat in plan["seats"]:
                        self.assertEqual(seat["backend"], "mock")
                        self.assertEqual((plan_path.parent / seat["document"]).resolve(),
                                         (EXISTING_FIXTURES / document).resolve())
                        fixture = (plan_path.parent / seat["fixture"]).resolve()
                        self.assertEqual(fixture.parent, EXISTING_FIXTURES.resolve())
                        self.assertEqual(panel.read_json(fixture)["role"], seat["role"])
                    out = Path(temp) / "run"
                    with mock.patch.object(panel.subprocess, "run", side_effect=AssertionError("no live calls")):
                        with contextlib.redirect_stdout(io.StringIO()):
                            self.assertEqual(panel.run_plan(plan_path, out_dir=out), 0)
                        output = io.StringIO()
                        with contextlib.redirect_stdout(output):
                            self.assertEqual(panel.main(["validate", "--run-dir", str(out)]), 0)
                        self.assertTrue(json.loads(output.getvalue())["valid"])
                        summary = panel.summarize(out, strict=True)
                    self.assertEqual(len(summary["seats"]), len(expected_roles))
                    self.assertEqual(summary["instructions_version"], "v2")
                    self.assertTrue(summary["contains_mock"])
                    self.assertFalse(summary["live_run"])
                    self.assertFalse(summary["manifest_drift"])
                    self.assertEqual(summary["excluded_seats"], [])
                    self.assertEqual(panel.read_json(out / "summary.json"), summary)


if __name__ == "__main__":
    unittest.main()
