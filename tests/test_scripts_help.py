from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
# Explicit exemptions: these files intentionally have no argument parser.
HELP_EXEMPTIONS = {
    "calibration_adapter_jats_rest.py": "Import-only JSON listing and JATS adapter library (integrated after this test was written).",
    "noop_gate.py": "Canonical unconditional fixture gate; takes no arguments.",
    "pack_config.py": "Import-only pack configuration library.",
    "process_control.py": "Import-only process-group library (integrated after this test was written).",
    "reproduce_analysis.py": "Fixed reproduction entry point; executes and rewrites outputs rather than parsing arguments.",
    "swarm_claims.py": "Import-only claim library.",
    "swarm_events.py": "Import-only event and binding library.",
    "swarm_taskfile.py": "Import-only task parsing library.",
    "verify_reference_claims.py": "Fixed read-only verifier with no configurable arguments.",
}


class ScriptHelpTests(unittest.TestCase):
    def test_every_script_help_in_a_fresh_subprocess(self):
        # Even a broken --help implementation must not write in the checkout.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            shutil.copytree(ROOT, root, ignore=shutil.ignore_patterns(
                ".git", ".xv", ".local", "__pycache__", "*.pyc"))
            scripts = sorted((root / "scripts").rglob("*.py"))
            self.assertTrue(set(HELP_EXEMPTIONS).issubset({path.relative_to(root / "scripts").as_posix() for path in scripts}))
            for script in scripts:
                relative = script.relative_to(root / "scripts").as_posix()
                if relative in HELP_EXEMPTIONS:
                    continue
                with self.subTest(script=relative):
                    result = subprocess.run([sys.executable, str(script.relative_to(root)), "--help"],
                                            cwd=root, capture_output=True, text=True, timeout=30,
                                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn("usage:", result.stdout.lower())


if __name__ == "__main__":
    unittest.main()
