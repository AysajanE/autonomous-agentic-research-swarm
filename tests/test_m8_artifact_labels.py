"""Offline tests; materialize invented packs and all command output in temp dirs."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/artifact_labels.py"
FIXTURES = ROOT / "tests/fixtures/m8_artifact_labels"
spec = importlib.util.spec_from_file_location("artifact_labels", SCRIPT)
labels = importlib.util.module_from_spec(spec)
spec.loader.exec_module(labels)


class ArtifactLabelsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.serial = 0

    def load(self, mode="empirical"):
        self.serial += 1
        self.work = self.base / str(self.serial)
        self.work.mkdir()
        self.pack = labels.read_json(FIXTURES / f"{mode}.json")
        for name, content in self.pack["files"].items():
            (self.work / name).write_text(content, encoding="utf-8")
        self.graph = self.pack["graph"]
        self.mode = mode
        self.graph_path = self.work / "graph.json"
        self.claims = self.pack["claims"]
        self.sources = self.pack["paper_sources"]
        self.save()
        self.seal()

    def save(self):
        labels.write_json(self.graph_path, self.graph)
        labels.write_json(self.work / "claims.json", self.claims)
        labels.write_json(self.work / "paper_sources.json", self.sources)

    def node(self, name):
        return next(n for n in self.graph["nodes"] if n["path"] == name)

    def command(self, *args, ok=True, contains=None):
        result = subprocess.run(["python3.11", str(SCRIPT), *map(str, args)], cwd=self.work,
                                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0 if ok else 1, result.stdout + result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["ok"], ok)
        if contains:
            self.assertIn(contains, result.stdout)
        return payload

    def check(self, mode=None, **kwargs):
        self.save()
        return self.command("check", "--graph", self.graph_path, "--claims", self.work / "claims.json",
                            "--paper-sources", self.work / "paper_sources.json", "--seal", self.seal_path,
                            "--mode", mode or self.mode, **kwargs)

    def seal(self):
        self.seal_path = self.work / "seal.json"
        if self.seal_path.exists():
            return
        return self.command("seal", "--rule", self.pack["seal_rule"], "--files",
                            *(self.work / p for p in self.pack["sealed_files"]), "--out", self.seal_path)

    def test_each_mode_derives_and_checks(self):
        for mode in ("empirical", "modeling", "hybrid"):
            with self.subTest(mode=mode):
                self.load(mode)
                self.command("derive", "--graph", self.graph_path)
                self.graph = labels.read_json(self.graph_path)
                for node in self.graph["nodes"]:
                    self.assertEqual(node["declared_labels"], node["derived_labels"])
                self.check()
                self.command("verify-confirmatory", "--seal", self.seal_path, "--graph", self.graph_path,
                             "--artifact", self.sources[0]["source_artifacts"][0])

    def test_exploratory_context_design_allows_sealed_confirmation(self):
        self.load()
        self.command("derive", "--graph", self.graph_path)
        derived = labels.read_json(self.graph_path)
        by_name = {n["path"]: n["derived_labels"] for n in derived["nodes"]}
        self.assertEqual(by_name["probe.json"]["evidential_status"], "exploratory")
        self.assertEqual(by_name["estimate.json"]["evidential_status"], "confirmatory")
        self.seal()
        self.command("verify-confirmatory", "--seal", self.seal_path, "--graph", self.graph_path,
                     "--artifact", "estimate.json")
        self.check()

    def test_exploratory_result_relabelled_confirmatory(self):
        self.load()
        self.node("probe.json")["declared_labels"]["evidential_status"] = "confirmatory"
        self.check(ok=False, contains="disagrees with derived exploratory")

    def test_relabelled_exploration_partition_cannot_join_sealed_evidence(self):
        self.load()
        for name in ("exploration_raw.csv", "panel.csv", "probe.json"):
            self.node(name)["declared_labels"]["evidential_status"] = "confirmatory"
        self.graph["edges"].append({"source": "probe.json", "target": "estimate.json", "kind": "evidentiary"})
        result = self.check(ok=False, contains="unsealed_root_declared_confirmatory")
        self.assertTrue(any("artifact=exploration_raw.csv" in f for f in result["failures"]))
        self.command("verify-confirmatory", "--seal", self.seal_path, "--graph", self.graph_path,
                     "--artifact", "estimate.json", ok=False, contains="unsealed_evidentiary_data_root")

    def test_unsealed_confirmatory_root_refused_even_outside_paper_lineage(self):
        self.load()
        self.node("exploration_raw.csv")["declared_labels"]["evidential_status"] = "confirmatory"
        self.check(ok=False, contains="unsealed_root_declared_confirmatory")

    def test_all_hybrid_data_roots_must_be_sealed(self):
        self.load("hybrid")
        payload = labels.read_json(self.seal_path)
        payload["files"] = payload["files"][:1]
        labels.write_json(self.seal_path, payload)
        self.check(ok=False, contains="unsealed_root_declared_confirmatory")
        self.command("verify-confirmatory", "--seal", self.seal_path, "--graph", self.graph_path,
                     "--artifact", "output.json", ok=False, contains="unsealed_evidentiary_data_root")

    def test_relabelled_root_cannot_evade_confirmation_seal_by_origin(self):
        for origin in ("illustrative", "fixture"):
            with self.subTest(origin=origin):
                self.load()
                for name in ("exploration_raw.csv", "panel.csv", "probe.json", "estimate.json"):
                    self.node(name)["declared_labels"].update(
                        data_origin=origin, evidential_status="confirmatory")
                self.graph["edges"].append({"source": "probe.json", "target": "estimate.json", "kind": "evidentiary"})
                self.save()
                result = self.command("verify-confirmatory", "--seal", self.seal_path, "--graph", self.graph_path,
                                      "--artifact", "estimate.json", ok=False,
                                      contains="unsealed_evidentiary_data_root")
                self.assertEqual(len(result["failures"]), 1)
                self.assertIn("artifact=exploration_raw.csv", result["failures"][0])

    def test_illustrative_paper_source(self):
        self.load()
        for name in ("confirmation.csv", "confirmation_panel.csv", "estimate.json"):
            self.node(name)["declared_labels"]["data_origin"] = "illustrative"
        self.check(ok=False, contains="paper evidence refuses illustrative")

    def test_fixture_paper_source(self):
        self.load()
        for name in ("confirmation.csv", "confirmation_panel.csv", "estimate.json"):
            self.node(name)["declared_labels"]["data_origin"] = "fixture"
        self.check(ok=False, contains="paper evidence refuses fixture")

    def test_not_executed_paper_source(self):
        self.load()
        for name in ("confirmation.csv", "confirmation_panel.csv", "estimate.json"):
            self.node(name)["declared_labels"]["execution"] = "not_executed"
            self.node(name)["producing_run_id"] = None
        self.check(ok=False, contains="paper evidence must be executed")

    def test_exploratory_paper_source(self):
        self.load()
        self.sources[0]["source_artifacts"] = ["probe.json"]
        self.check(ok=False, contains="paper evidence must be confirmatory")

    def test_synthetic_described_as_observed(self):
        self.load("modeling")
        self.claims["claims"][0]["type"] = self.sources[0]["claim_type"] = "descriptive"
        result = self.check(ok=False, contains="descriptive requires observed evidence")
        self.assertTrue(any("artifact=instances.json claim=modeling-claim" in s for s in result["failures"]))

    def test_all_empirical_types_refuse_synthetic(self):
        for ctype in ("descriptive", "associational", "causal"):
            with self.subTest(ctype=ctype):
                self.load("modeling")
                self.claims["claims"][0]["type"] = self.sources[0]["claim_type"] = ctype
                self.check(ok=False, contains=f"{ctype} requires observed")

    def test_modeling_claim_types_accept_declared_synthetic(self):
        for ctype in ("theoretical", "computational", "counterfactual"):
            with self.subTest(ctype=ctype):
                self.load("modeling")
                self.claims["claims"][0]["type"] = self.sources[0]["claim_type"] = ctype
                self.check()

    def test_hybrid_counterfactual_cannot_have_only_synthetic_ancestors(self):
        self.load("hybrid")
        self.graph["edges"] = [e for e in self.graph["edges"] if e["source"] != "estimate.json"]
        for name in ("instances.json", "output.json"):
            self.node(name)["declared_labels"]["data_origin"] = "synthetic_by_design"
        self.check(ok=False, contains="hybrid counterfactual requires observed and synthetic")

    def test_hybrid_requires_synthetic_as_well_as_observed(self):
        self.load("hybrid")
        self.graph["edges"] = [e for e in self.graph["edges"] if e["source"] != "draws.json"]
        for name in ("instances.json", "output.json"):
            self.node(name)["declared_labels"]["data_origin"] = "observed"
        self.check(ok=False, contains="hybrid counterfactual requires observed and synthetic")

    def test_hybrid_counterfactual_accepts_observed_estimate_and_bridged_output(self):
        self.load("hybrid")
        self.sources[0]["source_artifacts"] = ["estimate.json", "output.json"]
        _, nodes, parents, _ = labels.inspect_graph(self.graph_path)
        roots = {n for n in labels.ancestors("output.json", parents) if not parents[n]}
        self.assertEqual({nodes[n]["declared_labels"]["data_origin"] for n in roots},
                         {"observed", "synthetic_by_design"})
        self.check()

    def test_hybrid_unrelated_observed_source_cannot_replace_bridge(self):
        self.load("hybrid")
        self.sources[0]["source_artifacts"] = ["estimate.json", "output.json"]
        self.graph["edges"] = [e for e in self.graph["edges"] if e["source"] != "estimate.json"]
        for name in ("instances.json", "output.json"):
            self.node(name)["declared_labels"]["data_origin"] = "synthetic_by_design"
        self.check(ok=False, contains="roots in one cited source lineage")
        self.sources[0]["source_artifacts"] = ["output.json"]
        self.check(ok=False, contains="hybrid counterfactual requires observed and synthetic")

    def test_mode_must_match_trusted_argument(self):
        self.load("hybrid")
        self.graph["mode"] = "modeling"
        self.graph["edges"] = [e for e in self.graph["edges"] if e["source"] != "estimate.json"]
        for name in ("instances.json", "output.json"):
            self.node(name)["declared_labels"]["data_origin"] = "synthetic_by_design"
        self.check(ok=False, contains="graph_mode_mismatch")

    def test_check_cli_requires_mode_and_seal(self):
        self.load()
        base = ["check", "--graph", str(self.graph_path), "--claims", str(self.work / "claims.json"),
                "--paper-sources", str(self.work / "paper_sources.json")]
        for args, missing in ((["--seal", str(self.seal_path)], "--mode"),
                              (["--mode", self.mode], "--seal")):
            with self.subTest(missing=missing), contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as caught:
                    labels.main(base + args)
                self.assertEqual(caught.exception.code, 2)
                self.assertIn(missing, err.getvalue())

    def test_mixed_requires_hybrid_counterfactual(self):
        for mode, ctype in (("modeling", "counterfactual"), ("hybrid", "computational")):
            with self.subTest(mode=mode, ctype=ctype):
                self.load("hybrid")
                self.graph["mode"] = mode
                self.claims["claims"][0]["type"] = self.sources[0]["claim_type"] = ctype
                self.check(mode=mode, ok=False, contains="mixed origin requires a hybrid counterfactual")

    def test_synthetic_root_missing_generator(self):
        self.load("modeling")
        del self.node("instances.json")["generator_command"]
        self.check(ok=False, contains="synthetic root requires generator command and seed")

    def test_synthetic_root_missing_seed(self):
        self.load("modeling")
        del self.node("instances.json")["seed"]
        self.check(ok=False, contains="synthetic root requires generator command and seed")

    def test_seed_zero_is_valid_boolean_is_not(self):
        self.load("modeling")
        self.node("instances.json")["seed"] = 0
        self.check()
        self.node("instances.json")["seed"] = False
        self.check(ok=False, contains="requires generator command and seed")

    def test_executed_without_run(self):
        self.load()
        self.node("estimate.json")["producing_run_id"] = None
        self.check(ok=False, contains="executed requires producing run id")

    def test_missing_root_origin(self):
        self.load()
        del self.node("confirmation.csv")["declared_labels"]["data_origin"]
        self.check(ok=False, contains="missing or invalid declared data_origin")

    def test_changed_file_refuses_derive_and_check_without_mutation(self):
        self.load()
        (self.work / "estimate.json").write_text('{"mean": 999}\n')
        before = self.graph_path.read_bytes()
        self.command("derive", "--graph", self.graph_path, ok=False, contains="file sha256 mismatch")
        self.assertEqual(before, self.graph_path.read_bytes())
        self.check(ok=False, contains="file sha256 mismatch")

    def test_cycles_refuse_derive_and_check(self):
        self.load()
        self.graph["edges"].append({"source": "estimate.json", "target": "confirmation.csv", "kind": "evidentiary"})
        self.save()
        self.command("derive", "--graph", self.graph_path, ok=False, contains="cycle")
        self.check(ok=False, contains="cycle")

    def test_missing_node_and_file(self):
        self.load()
        self.graph["edges"].append({"source": "missing", "target": "estimate.json", "kind": "context"})
        self.check(ok=False, contains="edge references missing node")
        self.load()
        (self.work / "estimate.json").unlink()
        self.check(ok=False, contains="file missing")

    def test_forged_derived_cache_does_not_hide_bad_input(self):
        self.load()
        self.node("confirmation.csv")["declared_labels"]["data_origin"] = "fixture"
        for node in self.graph["nodes"]:
            node["derived_labels"] = {"data_origin": "observed", "execution": "executed", "evidential_status": "confirmatory"}
        self.check(ok=False, contains="paper evidence refuses fixture")

    def test_paper_mapping_cannot_retype_or_omit_claim(self):
        self.load("modeling")
        self.claims["claims"][0]["type"] = "descriptive"
        self.check(ok=False, contains="claim type must match ledger")
        self.sources = []
        self.check(ok=False, contains="claim missing paper-source mapping")

    def test_cannot_declare_mixed_root(self):
        self.load("hybrid")
        self.node("draws.json")["declared_labels"]["data_origin"] = "mixed_observed_synthetic"
        self.check(ok=False, contains="mixed origin requires observed and synthetic evidentiary inputs")

    def test_origin_order_and_join_are_independent_of_input_order(self):
        def value(origin):
            return {"data_origin": origin, "execution": "executed", "evidential_status": "confirmatory"}
        cases = (("observed", "synthetic_by_design", "mixed_observed_synthetic"),
                 ("mixed_observed_synthetic", "illustrative", "illustrative"),
                 ("illustrative", "fixture", "fixture"))
        for a, b, expected in cases:
            self.assertEqual(labels.join_labels([value(a), value(b)])["data_origin"], expected)
            self.assertEqual(labels.join_labels([value(b), value(a)])["data_origin"], expected)

    def test_seal_detects_renamed_copy_and_passes_clean_workspace(self):
        self.load()
        self.seal()
        record = labels.read_json(self.seal_path)
        self.assertTrue(labels.timestamp(record["sealed_at"]))
        self.assertEqual(record["files"][0]["sha256"], self.node("confirmation.csv")["sha256"])
        exploration = self.work / "exploration"
        exploration.mkdir()
        self.command("verify-workspace", "--seal", self.seal_path, "--workspace", exploration)
        shutil.copyfile(self.work / "confirmation.csv", exploration / "innocent_name.txt")
        self.command("verify-workspace", "--seal", self.seal_path, "--workspace", exploration,
                     ok=False, contains="contains sealed content")

    def test_workspace_checks_symlinked_content_and_directories(self):
        self.load()
        self.seal()
        exploration = self.work / "exploration"
        exploration.mkdir()
        (exploration / "linked.csv").symlink_to(self.work / "confirmation.csv")
        self.command("verify-workspace", "--seal", self.seal_path, "--workspace", exploration, ok=False)
        (exploration / "linked.csv").unlink()
        outside = self.work / "outside"
        outside.mkdir()
        shutil.copyfile(self.work / "confirmation.csv", outside / "hidden.csv")
        (exploration / "linked_dir").symlink_to(outside, target_is_directory=True)
        (outside / "loop").symlink_to(exploration, target_is_directory=True)
        self.command("verify-workspace", "--seal", self.seal_path, "--workspace", exploration, ok=False)

    def test_seal_cannot_be_overwritten(self):
        self.load()
        self.seal()
        before = self.seal_path.read_bytes()
        self.command("seal", "--rule", "replacement", "--files", self.work / "probe.json",
                     "--out", self.seal_path, ok=False, contains="append-only")
        self.assertEqual(self.seal_path.read_bytes(), before)

    def test_confirmation_rejects_exploratory_evidentiary_ancestor(self):
        self.load()
        self.seal()
        self.graph["edges"].append({"source": "probe.json", "target": "estimate.json", "kind": "evidentiary"})
        self.node("estimate.json")["declared_labels"]["evidential_status"] = "exploratory"
        self.save()
        self.command("verify-confirmatory", "--seal", self.seal_path, "--graph", self.graph_path,
                     "--artifact", "estimate.json", ok=False, contains="refuses exploratory evidence")

    def test_confirmation_rejects_sealed_context_only(self):
        self.load()
        self.seal()
        next(e for e in self.graph["edges"] if e["source"] == "confirmation.csv")["kind"] = "context"
        self.save()
        self.command("verify-confirmatory", "--seal", self.seal_path, "--graph", self.graph_path,
                     "--artifact", "estimate.json", ok=False, contains="requires sealed evidentiary ancestor")

    def test_modeling_generator_reproduces_reserved_seed(self):
        self.load("modeling")
        result = subprocess.run(["python3.11", "generator.py", "--seed", "17"], cwd=self.work,
                                capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), json.loads((self.work / "instances.json").read_text()))
        self.seal()
        self.command("verify-confirmatory", "--seal", self.seal_path, "--graph", self.graph_path,
                     "--artifact", "output.json")

    def test_hybrid_refuses_separate_synthetic_only_output_even_with_bridge(self):
        self.load("hybrid")
        output = self.work / "synthetic_only.json"
        output.write_text('{"invented": 17}\n')
        self.graph["nodes"].append({
            "path": output.name, "sha256": labels.sha256(output),
            "declared_labels": {"data_origin": "synthetic_by_design", "execution": "executed",
                                "evidential_status": "confirmatory"},
            "producing_run_id": "fixture-synthetic-only-run"})
        self.graph["edges"].append({"source": "draws.json", "target": output.name, "kind": "evidentiary"})
        for paths in ([output.name], ["output.json", output.name], ["estimate.json", "output.json", output.name]):
            with self.subTest(paths=paths):
                self.sources[0]["source_artifacts"] = paths
                self.check(ok=False, contains="hybrid counterfactual refuses synthetic-only cited source")
        self.sources[0]["source_artifacts"] = ["estimate.json", "output.json"]
        self.check()
    def test_module_is_labels_only_and_help_lists_exactly_five_subcommands(self):
        source = SCRIPT.read_text(encoding="utf-8").lower()
        for term in ("trigger", "registr", "manuscript", "sweep"):
            with self.subTest(term=term):
                self.assertNotIn(term, source)
        result = subprocess.run(["python3.11", str(SCRIPT), "--help"], cwd=self.base,
                                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        commands = result.stdout.split("{", 1)[1].split("}", 1)[0].split(",")
        self.assertEqual(commands, ["derive", "check", "seal", "verify-workspace", "verify-confirmatory"])


if __name__ == "__main__":
    unittest.main()
