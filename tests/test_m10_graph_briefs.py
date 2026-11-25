"""Offline contract witnesses for the graph/brief lane. All writes are temporary."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from scripts import program_graph as pg
from scripts import workstream_brief as wb

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path("tests/fixtures/m10_graph_briefs")
MODES = ("empirical", "modeling", "hybrid")


def node(graph, nid):
    return next(n for n in graph["nodes"] if n["node_id"] == nid)


class GraphBriefTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        shutil.copytree(ROOT / FIXTURES, self.repo / FIXTURES)
        shutil.copytree(ROOT / "contracts/execution/routing", self.repo / "contracts/execution/routing")
        self.graph = pg.load_graph(self.repo / FIXTURES / "empirical/program.json")
        self.policy = pg.load_policy(self.repo)

    def codes(self, graph=None, **kw):
        kw.setdefault("template_path", FIXTURES / "empirical/template.yaml")
        return {f["code"] for f in pg.validate_graph(self.graph if graph is None else graph, repo=self.repo, **kw)}

    def cli_program(self):
        """A temporary repository's kernel template, never the shipped floor."""
        template = self.repo / "contracts/program_templates/empirical.yaml"
        template.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.repo / FIXTURES / "empirical/template.yaml", template)
        graph = deepcopy(self.graph)
        graph["template"] = {"path": "contracts/program_templates/empirical.yaml", "sha256": pg._digest(template)}
        program = self.repo / "cli_program.json"
        program.write_text(json.dumps(graph))
        return program

    def run_cli(self, script, *args, expected=1):
        result = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)], cwd=self.repo,
                                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, text=True, capture_output=True)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return json.loads(result.stdout)

    def brief(self, nid="alpha"):
        return (self.repo / node(self.graph, nid)["brief"]).read_text()

    def lint_codes(self, text, nid="alpha", graph=None):
        graph = self.graph if graph is None else graph
        return {f["code"] for f in wb.lint_brief(text, node(graph, nid), graph)}

    def test_fixture_programs_and_added_floor_node(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                graph = pg.load_graph(self.repo / FIXTURES / mode / "program.json")
                self.assertEqual(pg.validate_graph(graph, repo=self.repo, template_path=FIXTURES / mode / "template.yaml"), [])
                self.assertGreaterEqual(sum(n["kind"] == "workstream" for n in graph["nodes"]), 4)
                self.assertTrue(any(sum(node(graph, nid)["kind"] == "workstream" for nid in wave) >= 3
                                    for wave in pg.parallel_plan(graph)["waves"]))
                self.assertIsNone(node(graph, "gamma")["template_node"])
                for n in graph["nodes"]:
                    if "brief" in n:
                        self.assertEqual(wb.lint_brief((self.repo / n["brief"]).read_text(), n, graph), [])

    def test_graph_rejection_table(self):
        def set_node(nid, **values):
            return lambda g: node(g, nid).update(values)

        def duplicate(g):
            node(g, "beta")["outputs"][0]["artifact_id"] = "alpha_result"

        def external(g):
            g["external_inputs"].append({"artifact_id": "alpha_result", "sha256": "a" * 64, "description": "external"})

        def principal(key, value):
            return lambda g: g["binding"]["roles"]["principal"].update({key: value})

        def remove_required(g):
            g["nodes"] = [n for n in g["nodes"] if n["node_id"] != "alpha"]

        def wrong_product(g):
            node(g, "alpha")["outputs"][0]["artifact_id"] = "replacement"

        def reverse_order(g):
            node(g, "delta").update(base="program", inputs=[])
            node(g, "alpha")["depends_on"] = ["delta"]

        def same_backend_other_family(g):
            node(g, "alpha")["family"] = "opus"
            node(g, "verify")["family"] = "fable"

        def breadth_final(g):
            node(g, "synthesis")["inputs"] = [i for i in node(g, "synthesis")["inputs"] if i["artifact_id"] != "breadth_result"]

        def shared_region_escape(g):
            for nid in ("beta", "gamma"):
                node(g, nid)["allowed_paths"][-1] = "work/shared"

        cases = [
            ("dependency_cycle", set_node("alpha", depends_on=["synthesis"])),
            ("duplicate_artifact", duplicate),
            ("input_unresolved", set_node("alpha", inputs=[{"artifact_id": "absent", "edge": "context", "requires_verified": False}])),
            ("external_artifact_produced", external),
            ("unknown_role", set_node("beta", role="absent")),
            ("role_kind_not_permitted", set_node("beta", role="verifier")),
            ("family_not_permitted", set_node("beta", family="grok")),
            ("principal_downgraded", principal("family", "opus")),
            ("principal_downgraded", principal("effort", "other")),
            ("principal_downgraded", set_node("synthesis", effort="other")),
            ("synthesis_role_invalid", set_node("synthesis", role="workstream_owner")),
            ("synthesis_sublanes_forbidden", set_node("synthesis", sublanes=1)),
            ("verifier_not_independent", set_node("verify", family="codex")),
            ("verifier_not_independent", same_backend_other_family),
            ("verification_verdict_invalid", set_node("verify", outputs=[{"artifact_id": "verify_result", "path": "work/verify/result.json"}])),
            ("verification_verdict_invalid", set_node("verify", outputs=[{"artifact_id": "v_one", "path": "work/verify/one", "verdict": True}, {"artifact_id": "v_two", "path": "work/verify/two", "verdict": True}])),
            ("verification_sublanes_forbidden", set_node("verify", sublanes=1)),
            ("breadth_output_final", breadth_final),
            ("codex_effort_forbidden", set_node("alpha", effort="other")),
            ("codex_effort_forbidden", lambda g: g["binding"]["roles"]["workstream_owner"].update(effort="other")),
            ("policy_binding_mismatch", lambda g: g["binding"].update(policy_sha256="0" * 64)),
            ("required_template_node_missing", remove_required),
            ("required_template_node_missing", wrong_product),
            ("template_order_violated", reverse_order),
            ("template_task_kind_mismatch", set_node("alpha", task_kind="writing")),
            ("template_kernel_role_mismatch", set_node("alpha", kernel_role="Judge")),
            ("template_node_unknown", set_node("alpha", template_node={"program_id": "floor", "node_id": "absent"})),
            ("undeclared_scope_overlap", set_node("beta", allowed_paths=["work/alpha/", "work/beta/"])),
            ("undeclared_scope_overlap", shared_region_escape),
            ("invalid_scope", set_node("alpha", allowed_paths=["./"])),
            ("invalid_scope", set_node("alpha", allowed_paths=["/outside/"])),
            ("invalid_scope", set_node("alpha", allowed_paths=["work/../outside/"])),
            ("output_outside_scope", set_node("alpha", outputs=[{"artifact_id": "alpha_result", "path": "outside/result.json"}])),
            ("base_not_integration", set_node("delta", base={"integration": "alpha"})),
            ("base_not_integration", set_node("delta", base={"integration": "absent"})),
            ("dependency_unknown", set_node("beta", depends_on=["absent"])),
            ("verification_target_invalid", set_node("verify", verifies=["absent"])),
            ("verification_target_invalid", set_node("verify", verifies=["seed_input"])),
            ("integration_target_invalid", set_node("integrate_first", integrates=["absent"])),
            ("integration_acceptance_invalid", set_node("integrate_first", acceptance=["python -c 'bad'"])),
            ("role_binding_missing", lambda g: g["binding"]["roles"].pop("breadth")),
            ("duplicate_node_id", lambda g: g["nodes"].append(deepcopy(node(g, "beta")))),
            ("duplicate_external_input", lambda g: g["external_inputs"].append(deepcopy(g["external_inputs"][0]))),
            ("invalid_path", set_node("alpha", brief="../outside.md")),
            ("brief_missing", set_node("alpha", brief="absent.md")),
        ]
        for code, mutate in cases:
            with self.subTest(code=code, mutate=mutate):
                graph = deepcopy(self.graph)
                mutate(graph)
                self.assertIn(code, self.codes(graph, check_briefs=False) if code != "brief_missing" else self.codes(graph))

    def test_policy_manifest_and_template_changes(self):
        path = self.repo / pg.POLICY_PATH
        path.write_text(path.read_text() + "\n")
        with self.assertRaises(pg.PolicyError) as caught:
            pg.load_policy(self.repo)
        self.assertEqual(caught.exception.code, "policy_manifest_mismatch")
        self.assertIn("policy_manifest_mismatch", self.codes())
        shutil.copyfile(ROOT / pg.POLICY_PATH, path)
        template = self.repo / self.graph["template"]["path"]
        template.write_text(template.read_text() + "\n")
        self.assertIn("template_changed", self.codes())

    def test_template_and_policy_read_failures(self):
        template = self.repo / self.graph["template"]["path"]
        template.unlink()
        self.assertIn("template_unreadable", self.codes())
        (self.repo / pg.POLICY_PATH).unlink()
        self.assertIn("policy_unreadable", self.codes())

    def test_template_mode_and_transitive_order(self):
        self.graph["mode"] = "hybrid"
        self.assertIn("template_mode_mismatch", self.codes())
        self.graph["mode"] = "empirical"
        self.assertIn("alpha", pg.dependencies(self.graph)["verify"])
        self.assertIn("integrate_first", pg.dependencies(self.graph)["delta"])
        self.assertIn("delta", pg.dependencies(self.graph)["integrate_second"])
        self.assertEqual(self.codes(), set())  # floor alpha -> delta is transitive

    def test_kernel_template_expectation_and_unchecked_floor(self):
        failures = pg.validate_graph(self.graph, repo=self.repo)
        self.assertTrue(any(f.get("template_floor") == "unchecked" for f in failures))
        program = self.cli_program()
        graph = pg.load_graph(program)
        forged = pg.load_template(self.repo / graph["template"]["path"])
        forged["programs"][0]["nodes"] = [{**forged["programs"][0]["nodes"][0], "required": False}]
        path = self.repo / "self_authored.yaml"
        path.write_text(json.dumps(forged))
        graph["template"] = {"path": path.name, "sha256": pg._digest(path)}
        for n in graph["nodes"]:
            n["template_node"] = None
        self.assertIn("template_not_kernel_template", self.codes(graph, template_path="contracts/program_templates/empirical.yaml"))
        program.write_text(json.dumps(graph))
        for args in ([], ["--template", path]):
            result = self.run_cli("program_graph.py", "validate", "--program", program, *args)
            self.assertIn("template_not_kernel_template", {f["code"] for f in result["failures"]})
        graph = pg.load_graph(self.cli_program())
        graph["template"]["sha256"] = "0" * 64
        program.write_text(json.dumps(graph))
        result = self.run_cli("program_graph.py", "validate", "--program", program)
        self.assertIn("template_not_kernel_template", {f["code"] for f in result["failures"]})

    def test_optional_template_upstream_may_be_omitted(self):
        path = self.repo / self.graph["template"]["path"]
        template = pg.load_template(path)
        specs = template["programs"][0]["nodes"]
        specs.append({**deepcopy(specs[0]), "node_id": "optional", "produces": "optional_result", "required": False})
        specs[1]["depends_on"].append("optional")
        path.write_text(json.dumps(template))
        self.graph["template"]["sha256"] = pg._digest(path)
        self.assertEqual(self.codes(), set())
        node(self.graph, "beta")["outputs"][0]["artifact_id"] = "optional_result"
        node(self.graph, "synthesis")["inputs"] = [i for i in node(self.graph, "synthesis")["inputs"] if i["artifact_id"] != "beta_result"]
        node(self.graph, "integrate_first")["integrates"].remove("beta")
        self.assertIn("template_order_violated", self.codes(check_briefs=False))

    def test_policy_validation_and_owner_editable_effort(self):
        forged = deepcopy(self.policy)
        forged["roles"]["principal"]["families"] = ["opus"]
        self.assertIn("policy_binding_mismatch", self.codes(policy=forged))
        path = self.repo / pg.POLICY_PATH
        policy = deepcopy(self.policy)
        policy["roles"]["principal"]["effort"] = "owner_choice"
        path.write_text(json.dumps(policy))
        manifest = path.parent / "manifest.json"
        manifest.write_text(json.dumps({"path": pg.POLICY_PATH, "sha256": pg._digest(path)}))
        self.graph["binding"]["policy_sha256"] = pg._digest(path)
        self.graph["binding"]["roles"]["principal"]["effort"] = "owner_choice"
        self.assertEqual(self.codes(), set())
        policy["backends"]["grok"].append("fable")
        path.write_text(json.dumps(policy))
        manifest.write_text(json.dumps({"path": pg.POLICY_PATH, "sha256": pg._digest(path)}))
        self.assertIn("policy_invalid", self.codes())

    def test_scope_prefix_table_and_shared_serialization(self):
        for a, b, expected in [
            ("src/a", "src/ab/", True), ("src/a/", "src/ab/", False),
            ("./src/a/", "src/a/child", True), ("././src/a", "src/a", True),
            ("src/a", "other/", False), ("src/", "src/a/", True),
            (["one/", "src/a"], ["src/ab/"], True), ([], ["src/"], False),
        ]:
            with self.subTest(a=a, b=b):
                self.assertEqual(pg.scopes_overlap(a, b), expected)
                self.assertEqual(pg.scopes_overlap(b, a), expected)
        plan = pg.parallel_plan(self.graph)
        self.assertEqual(self.codes(), set())
        self.assertFalse(any("beta" in w and "gamma" in w for w in plan["waves"]))
        self.assertIn({"nodes": ["beta", "gamma"], "prefixes": [["work/shared/", "work/shared/"]], "reason": "scope_overlap"}, plan["serialized"])
        # Only the common (more specific) overlap needs to be shared.
        node(self.graph, "beta")["allowed_paths"] = ["work/"]
        self.graph["shared_surfaces"] = ["work/alpha/", "work/gamma/", "work/shared/", "work/breadth/", "work/verify/", "work/synthesis/"]
        self.assertNotIn("undeclared_scope_overlap", self.codes(check_briefs=False))

    def test_ready_nodes_table(self):
        complete = {n["node_id"]: "complete" for n in self.graph["nodes"]}
        artifacts = {aid: {"available": True, "verified": "agree", "flagged": False}
                     for aid in ["seed_input", *pg._producers(self.graph)]}
        node(self.graph, "alpha")["inputs"][0]["requires_verified"] = True
        for verdict, ready in [(None, False), ("disagree", False), ("cannot_verify", False), ("agree", True)]:
            with self.subTest(verdict=verdict):
                states = {**complete, "alpha": "pending"}
                current = deepcopy(artifacts)
                current["seed_input"]["verified"] = verdict
                self.assertEqual("alpha" in pg.ready_nodes(self.graph, states, current), ready)
        for change in [{"available": False}, {"flagged": True}]:
            with self.subTest(change=change):
                current = deepcopy(artifacts)
                current["seed_input"].update(change)
                self.assertNotIn("alpha", pg.ready_nodes(self.graph, {**complete, "alpha": "pending"}, current))
        for state in ["pending", "running", "collecting", "failed", "blocked", "refused", "stalled"]:
            self.assertNotIn("delta", pg.ready_nodes(self.graph, {**complete, "delta": "pending", "integrate_first": state}, artifacts))
        self.assertIn("delta", pg.ready_nodes(self.graph, {**complete, "delta": "pending"}, artifacts))
        for nid in ("synthesis", "integrate_first"):
            for verdict in (None, "disagree", "cannot_verify", "agree"):
                current = deepcopy(artifacts)
                current["alpha_result"]["verified"] = verdict
                self.assertEqual(nid in pg.ready_nodes(self.graph, {**complete, nid: "pending"}, current), verdict == "agree")
        self.assertEqual(pg.ready_nodes(self.graph, {}, artifacts), [])
        node(self.graph, "alpha")["priority"] = 5
        node(self.graph, "gamma")["priority"] = 2
        self.assertEqual(pg.ready_nodes(self.graph, {n["node_id"]: "pending" for n in self.graph["nodes"]}, artifacts), ["alpha", "gamma", "beta", "breadth"])

    def test_brief_rejection_table(self):
        text = self.brief()
        # Construct the forbidden suffix at runtime: no versioned alias is stored.
        suffix = self.policy["roles"]["breadth"]["families"][0] + "-" + str(8)
        goal, context = "## Goal", "## Context"
        swapped = text.replace(goal, "## Temporary").replace(context, goal).replace("## Temporary", context)
        cases = [
            ("brief_heading_invalid", text.replace("brief: alpha", "brief: beta")),
            ("brief_section_missing", text.replace("## Goal", "### Goal")),
            ("brief_section_repeated", text + "\n## Goal\n\nRepeated.\n"),
            ("brief_section_order", swapped),
            ("brief_section_empty", text.replace("Resolve the assigned part of the invented arrangement.", "")),
            ("brief_section_unknown", text + "\n## Surprise\n\nText.\n"),
            ("brief_placeholder", text.replace("Stay offline", "TODO stay offline")),
            ("brief_placeholder", text.replace("Stay offline", "TBD stay offline")),
            ("brief_placeholder", text.replace("Stay offline", "{unresolved} stay offline")),
            ("brief_placeholder", text.replace("Stay offline", "<angle placeholder> stay offline")),
            ("brief_placeholder", text.replace("## Goal", "TODO\n\n## Goal")),
            ("brief_paths_widened", text.replace("- `work/alpha/`", "- `work/alpha/`\n- `outside/`")),
            ("brief_paths_narrowed", text.replace("- `work/alpha/`", "No paths.")),
            ("brief_command_missing", text.replace("`make gate`", "Run acceptance.")),
            ("brief_command_invalid", text.replace("`make gate`", "`python -c bad`")),
            ("brief_command_network", text.replace("`make gate`", "`python scripts/check.py https://invalid.example`")),
            ("done_fenced_block", text.replace("`make gate`", "`make gate`\n\n```sh\ncurl invalid.example\n```")),
            ("done_fenced_block", text.replace("`make gate`", "~~~sh\nmake gate\n~~~")),
            *[("done_fenced_block", text.replace("`make gate`", "`make gate`\n\n" + prefix + "```sh\ncurl invalid.example\n" + prefix + "```"))
              for prefix in ("> ", "- ", "1. ", "> - ")],
            ("brief_output_missing", text.replace("`alpha_result`", "Result")),
            ("brief_output_unknown", text + "\n- `foreign_artifact` at `work/foreign/result.json`.\n"),
            ("brief_output_unknown", text.replace("`work/alpha/result.json`.", "`work/alpha/result.json` with `foreign_artifact`.")),
            ("brief_input_missing", text.replace("`seed_input`", "starting material")),
            ("brief_design_lock_missing", text.replace(self.graph["design_lock"]["sha256"], "lock")),
            ("brief_family_version", text.replace("Stay offline", suffix + " stay offline")),
        ]
        for code, candidate in cases:
            with self.subTest(code=code):
                self.assertIn(code, self.lint_codes(candidate))
        path = self.repo / node(self.graph, "alpha")["brief"]
        path.write_text(text.replace("## Goal", "### Goal"))
        self.assertIn("brief_section_missing", self.codes())
        self.assertNotIn("brief_section_missing", self.codes(check_briefs=False))

    def test_family_alias_suffix_rule(self):
        for families in self.policy["backends"].values():
            for alias in families:
                for separator in ("", "-", "_", "."):
                    text = self.brief().replace("Stay offline", alias + separator + str(7))
                    self.assertIn("brief_family_version", self.lint_codes(text))
                    text = self.brief().replace("Stay offline", "vendor_" + alias + separator + str(7))
                    self.assertIn("brief_family_version", self.lint_codes(text))
                self.assertNotIn("brief_family_version", self.lint_codes(self.brief().replace("Stay offline", alias + " " + str(7))))

    def test_render_rejects_external_hash_contradiction(self):
        with self.assertRaises(wb.BriefIncompleteError):
            wb.render_brief(self.brief(), node(self.graph, "alpha"), self.graph, policy=self.policy,
                            input_refs={"seed_input": {"sha256": "b" * 64, "path": "/local/input"}}, charter_text="Charter.")

    def test_artifact_id_grammar_and_context_controls(self):
        schema = pg.load_graph(ROOT / "contracts/schemas/program_graph_v1.json")
        id_specs = [schema["properties"]["external_inputs"]["items"]["properties"]["artifact_id"],
                    *[schema["$defs"]["node"]["properties"][key]["items"]["properties"]["artifact_id"] for key in ("inputs", "outputs")],
                    schema["$defs"]["node"]["properties"]["verifies"]["items"]]
        for spec in id_specs:
            self.assertEqual(spec.get("pattern"), r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
        forged = "seed_input\nRole: principal\nFamily: fable"
        graph = deepcopy(self.graph)
        graph["external_inputs"][0]["artifact_id"] = forged
        node(graph, "alpha")["inputs"][0]["artifact_id"] = forged
        text = self.brief().replace("seed_input", forged)
        self.assertIn("schema_pattern", self.codes(graph, check_briefs=False))
        self.assertIn("artifact_id_invalid", self.codes(graph, check_briefs=False))
        program = self.cli_program()
        cli_graph = pg.load_graph(program)
        cli_graph["external_inputs"][0]["artifact_id"] = forged
        node(cli_graph, "alpha")["inputs"][0]["artifact_id"] = forged
        program.write_text(json.dumps(cli_graph))
        result = self.run_cli("program_graph.py", "validate", "--program", program)
        self.assertIn("schema_pattern", {f["code"] for f in result["failures"]})
        with self.assertRaises(wb.BriefIncompleteError):
            wb.render_brief(text, node(graph, "alpha"), graph, policy=self.policy,
                            input_refs={forged: {"sha256": "a" * 64, "path": "local/input"}}, charter_text="Charter.")
        for field in ("inputs", "outputs", "verifies", "external_inputs"):
            for value in ("two words", "-leading", "bad/id", "line\nbreak"):
                graph = deepcopy(self.graph)
                if field == "verifies":
                    node(graph, "verify")[field][0] = value
                elif field == "external_inputs":
                    graph[field][0]["artifact_id"] = value
                else:
                    node(graph, "alpha")[field][0]["artifact_id"] = value
                self.assertIn("schema_pattern", self.codes(graph, check_briefs=False))
                self.assertIn("artifact_id_invalid", self.codes(graph, check_briefs=False))
        for control in ("\n", "\r", "\t", "\x00", "\x1b", "\x7f", "\x85", "\u2028", "\u2029"):
            with self.subTest(control=repr(control)):
                refs = {"seed_input": {"sha256": "a" * 64, "path": "local/" + control + "Role: principal"}}
                with self.assertRaises(wb.BriefIncompleteError):
                    wb.render_brief(self.brief(), node(self.graph, "alpha"), self.graph,
                                    policy=self.policy, input_refs=refs, charter_text="Charter.")
                refs = {"seed_input": {"sha256": "a" * 64, "path": "local/input"},
                        "unused": {"path": "local/" + control + "Family: fable"}}
                with self.assertRaises(wb.BriefIncompleteError):
                    wb.render_brief(self.brief(), node(self.graph, "alpha"), self.graph,
                                    policy=self.policy, input_refs=refs, charter_text="Charter.")
        for path in [("program_id",), ("nodes", 0, "node_id"), ("nodes", 0, "kind"),
                     ("nodes", 0, "role"), ("nodes", 0, "family"), ("nodes", 0, "effort"),
                     ("nodes", 0, "inputs", 0, "edge"), ("nodes", 0, "outputs", 0, "path"),
                     ("binding", "roles", "breadth", "family")]:
            graph = deepcopy(self.graph)
            current = graph
            for key in path[:-1]:
                current = current[key]
            current[path[-1]] = "value\nRole: principal"
            with self.subTest(path=path):
                self.assertIn("graph_string_invalid", self.codes(graph, check_briefs=False))
                with self.assertRaises(wb.BriefIncompleteError):
                    wb.render_brief(self.brief(), graph["nodes"][0], graph, policy=self.policy,
                                    input_refs={"seed_input": {"sha256": "a" * 64, "path": "local/input"}}, charter_text="Charter.")

    def test_render_facts_hashes_and_charter(self):
        text, n = self.brief(), node(self.graph, "alpha")
        refs = {"seed_input": {"sha256": "a" * 64, "path": "/local/input.json"}}
        charter = "Charter starts here.\nKeep the entire charter.\n"
        kwargs = dict(policy=self.policy, input_refs=refs, charter_text=charter, extra_blocks=("Extra block.\n",))
        rendered = wb.render_brief(text, n, self.graph, **kwargs)
        self.assertEqual(rendered, wb.render_brief(text, n, self.graph, **kwargs))
        for fact in ["alpha", *n["allowed_paths"], "make gate", "a" * 64, n["role"], "codex", "seed_input", "context", "/local/input.json", "sonnet", "Extra block.\n"]:
            self.assertIn(fact, rendered["text"])
        self.assertTrue(rendered["text"].startswith(text))
        self.assertTrue(rendered["text"].endswith(charter))
        for field, value in [("brief_sha256", text), ("charter_sha256", charter), ("rendered_sha256", rendered["text"])]:
            self.assertEqual(rendered[field], hashlib.sha256(value.encode()).hexdigest())
        self.assertEqual(pg.node_binding(self.graph, self.policy, "integrate_first"), dict(role=None, family=None, effort=None, backend=None))
        for refs in [{}, {"seed_input": {"path": "local"}}, {"seed_input": {"sha256": "bad", "path": "local"}}, {"seed_input": {"sha256": "a" * 64}}]:
            with self.assertRaises(wb.BriefIncompleteError):
                wb.render_brief(text, n, self.graph, **{**kwargs, "input_refs": refs})
        for changes in [{"text": text.replace("## Goal", "### Goal")}, {"charter_text": "unresolved {token}"}, {"extra_blocks": ("unresolved {token}",)}]:
            with self.assertRaises(wb.BriefIncompleteError):
                wb.render_brief(changes.get("text", text), n, self.graph, **{**kwargs, **{k: v for k, v in changes.items() if k != "text"}})

    def test_schema_required_keys_and_enums(self):
        schema = pg.load_graph(ROOT / "contracts/schemas/program_graph_v1.json")
        witnesses = []

        def walk(value, spec, path=()):
            if "$ref" in spec:
                target = schema
                for key in spec["$ref"][2:].split("/"):
                    target = target[key]
                walk(value, target, path)
                return
            if isinstance(value, dict):
                for required in spec.get("required", []):
                    if required in value:
                        witnesses.append(("required", path + (required,)))
                for key, item in value.items():
                    child = spec.get("properties", {}).get(key, spec.get("additionalProperties", {}))
                    if isinstance(child, dict):
                        walk(item, child, path + (key,))
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    walk(item, spec.get("items", {}), path + (index,))
            if "enum" in spec:
                witnesses.append(("enum", path))
            for child in spec.get("allOf", []):
                walk(value, child, path)
            for child in spec.get("anyOf", []):
                if not pg._schema_errors(value, child, schema):
                    walk(value, child, path)
                    break
            if "if" in spec:
                branch = "else" if pg._schema_errors(value, spec["if"], schema) else "then"
                walk(value, spec.get(branch, {}), path)

        walk(self.graph, schema)
        self.assertGreater(len(witnesses), 150)
        self.assertTrue(any(path[-1] == "role" for kind, path in witnesses if kind == "required"))
        for kind, path in witnesses:
            with self.subTest(kind=kind, path=path):
                candidate = deepcopy(self.graph)
                current = candidate
                for key in path[:-1]:
                    current = current[key]
                if kind == "required":
                    del current[path[-1]]
                else:
                    current[path[-1]] = "outside_enum"
                self.assertIn("schema_" + kind, self.codes(candidate, check_briefs=False))

    def test_structure_types_ids_and_unknown_properties(self):
        for code, path, value in [("schema_pattern", ('program_id',), 'T001'), ("schema_pattern", ('program_id',), 'bad/name'),
                                 ("schema_minimum", ('limits', 'max_attempts'), 0), ("schema_type", ('limits', 'max_parallel'), True),
                                 ("schema_type", ('envelope', 'max_tokens'), 'not_a_number'), ("schema_minimum", ('nodes', 0, 'sublanes'), -1),
                                 ("schema_additional_property", ('nodes', 0, 'extra'), True), ("schema_pattern", ('nodes', 0, 'node_id'), 'bad-name'),
                                 ("schema_pattern", ('nodes', 0, 'node_id'), 'alpha\n')]:
            graph = deepcopy(self.graph)
            current = graph
            for key in path[:-1]:
                current = current[key]
            current[path[-1]] = value
            self.assertIn(code, self.codes(graph))
        node(self.graph, "integrate_first")["role"] = "principal"
        self.assertIn("schema_forbidden", self.codes())

    def test_additional_schema_diagnostics(self):
        cases = [
            ("schema_const", lambda g: g.update(schema_version="different")),
            ("schema_min_length", lambda g: node(g, "alpha")["outputs"][0].update(artifact_id="")),
            ("schema_min_properties", lambda g: g["binding"].update(roles={})),
            ("schema_min_items", lambda g: g.update(nodes=[])),
            ("schema_unique_items", lambda g: node(g, "alpha").update(depends_on=["beta", "beta"])),
            ("schema_any_of", lambda g: node(g, "alpha").update(base="other")),
        ]
        for code, mutate in cases:
            with self.subTest(code=code):
                graph = deepcopy(self.graph)
                mutate(graph)
                self.assertIn(code, self.codes(graph))

    def test_shipped_template_loader(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                template = pg.load_template(ROOT / "contracts/program_templates" / (mode + ".yaml"))
                required = pg.required_template_nodes(template)
                self.assertEqual(template["mode"], mode)
                self.assertTrue(required)
                self.assertTrue(all(n["required"] for n in required))
                self.assertEqual(len(required), sum(n["required"] for p in template["programs"] for n in p["nodes"]))

    def test_command_line_json_and_exit_status(self):
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        program = self.cli_program()

        def run(script, *args, expected=0):
            result = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)], cwd=self.repo,
                                    env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
            return json.loads(result.stdout)

        for command in ("validate", "plan", "explain"):
            args = [command, "--program", program, "--repo", self.repo]
            if command == "explain":
                args += ["--node", "delta"]
            result = run("program_graph.py", *args)
            self.assertEqual(result["failures"], [])
            if command == "explain":
                self.assertIn("integrate_first", result["upstream"])
                self.assertEqual(result["binding"]["family"], "codex")
        state = self.repo / "state.json"
        state.write_text(json.dumps({"states": {}, "artifacts": {}}))
        self.assertEqual(run("program_graph.py", "ready", "--program", program, "--state", state)["ready"], [])
        self.assertEqual(run("workstream_brief.py", "lint", "--program", program, "--node", "alpha")["failures"], [])
        inputs, charter, extra, out = [self.repo / name for name in ("inputs.json", "charter.md", "extra.md", "rendered.md")]
        inputs.write_text(json.dumps({"seed_input": {"sha256": "a" * 64, "path": "local/input"}}))
        charter.write_text("Final charter.\n")
        extra.write_text("Extra.\n")
        result = run("workstream_brief.py", "render", "--program", program, "--node", "alpha", "--inputs", inputs,
                     "--charter", charter, "--extra", extra, "--out", out)
        self.assertEqual(hashlib.sha256(out.read_bytes()).hexdigest(), result["rendered_sha256"])
        self.assertTrue(out.read_text().endswith(charter.read_text()))
        self.assertTrue(run("program_graph.py", "explain", "--program", program, "--node", "absent", expected=1)["failures"])
        program.write_text("invalid json")
        self.assertTrue(run("program_graph.py", "validate", "--program", program, expected=1)["failures"])

    def test_brief_cli_failure(self):
        program = self.cli_program()
        result = subprocess.run([sys.executable, str(ROOT / "scripts/workstream_brief.py"), "render", "--program",
                                 str(program), "--node", "alpha"], cwd=self.repo,
                                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, text=True, capture_output=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["failures"][0]["code"], "brief_command_error")

    def test_render_cli_validates_before_writing(self):
        program = self.cli_program()
        graph = pg.load_graph(program)
        graph["binding"]["roles"]["principal"]["family"] = "opus"
        graph["binding"]["policy_sha256"] = "0" * 64
        program.write_text(json.dumps(graph))
        inputs, charter, out = [self.repo / name for name in ("inputs.json", "charter.md", "rendered.md")]
        inputs.write_text(json.dumps({"seed_input": {"sha256": "a" * 64, "path": "local/input"}}))
        charter.write_text("Charter.\n")
        validate = self.run_cli("program_graph.py", "validate", "--program", program)
        args = ["render", "--program", program, "--node", "alpha", "--inputs", inputs, "--charter", charter, "--out", out]
        render = self.run_cli("workstream_brief.py", *args)
        self.assertEqual(render["failures"], validate["failures"])
        self.assertIn("principal_downgraded", {f["code"] for f in render["failures"]})
        self.assertIn("policy_binding_mismatch", {f["code"] for f in render["failures"]})
        self.assertFalse(out.exists())
        out.write_bytes(b"Existing output stays intact.\n")
        self.run_cli("workstream_brief.py", *args)
        self.assertEqual(out.read_bytes(), b"Existing output stays intact.\n")

    def test_malformed_policy_manifest_cli(self):
        program = self.cli_program()
        manifest = self.repo / "contracts/execution/routing/manifest.json"
        for value in ([], None, "not an object", 4):
            with self.subTest(value=value):
                manifest.write_text(json.dumps(value))
                result = self.run_cli("program_graph.py", "validate", "--program", program)
                self.assertIn("policy_manifest_invalid", {f["code"] for f in result["failures"]})

    def test_non_utf8_brief_cli(self):
        program = self.cli_program()
        (self.repo / node(self.graph, "alpha")["brief"]).write_bytes(b"\xff\xfe")
        result = self.run_cli("program_graph.py", "validate", "--program", program)
        self.assertIn("brief_not_utf8", {f["code"] for f in result["failures"]})
        for command in ("lint", "render"):
            result = self.run_cli("workstream_brief.py", command, "--program", program, "--node", "alpha")
            self.assertIn("brief_not_utf8", {f["code"] for f in result["failures"]})

    def test_malformed_artifact_record_cli(self):
        program = self.cli_program()
        path = self.repo / "state.json"
        for record in ([], None, "bad", {}, {"available": 1, "flagged": False, "verified": None},
                       {"available": True, "flagged": "false", "verified": None},
                       {"available": True, "flagged": False, "verified": "unknown"}):
            with self.subTest(record=record):
                path.write_text(json.dumps({"states": {"alpha": "pending"}, "artifacts": {"seed_input": record}}))
                result = self.run_cli("program_graph.py", "ready", "--program", program, "--state", path)
                self.assertIn("artifact_record_invalid", {f["code"] for f in result["failures"]})


if __name__ == "__main__":
    unittest.main()
