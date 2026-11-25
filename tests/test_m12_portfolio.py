"""Offline, synthetic acceptance and rejecting controls for the portfolio lane."""
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/fixtures/m12_portfolio'
AS_OF = '2026-01-03T00:00:00Z'


def module(name):
    spec = importlib.util.spec_from_file_location('m12_' + name, ROOT / 'scripts' / (name + '.py'))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


portfolio, compute = module('portfolio'), module('compute_adapter')


def put(root, name, data):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data, sort_keys=True) + '\n')
    return path


def fingerprint(root):
    return {p.relative_to(root).as_posix(): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in root.rglob('*') if p.is_file() and not p.is_symlink()}


def validate(value, schema):
    """Small independent validator for the JSON Schema keywords these schemas use."""
    if 'const' in schema:
        assert value == schema['const'], (value, schema)
    if 'enum' in schema:
        assert value in schema['enum'], (value, schema)
    for keyword, count in (('anyOf', None), ('oneOf', 1)):
        if keyword in schema:
            successes = 0
            for variant in schema[keyword]:
                try:
                    validate(value, variant)
                    successes += 1
                except (AssertionError, TypeError):
                    pass
            assert successes >= 1 if count is None else successes == count, (value, schema)
    if 'not' in schema:
        try:
            validate(value, schema['not'])
        except AssertionError:
            pass
        else:
            raise AssertionError('not matched')
    for constraint in schema.get('allOf', []):
        if 'if' in constraint:
            try:
                validate(value, constraint['if'])
            except AssertionError:
                continue
            validate(value, constraint['then'])
        else:
            validate(value, constraint)
    expected = schema.get('type')
    types = {'object': dict, 'array': list, 'string': str, 'boolean': bool, 'null': type(None), 'integer': int, 'number': (float, int)}
    if expected:
        assert isinstance(value, types[expected]), (value, schema)
        if expected in ('number', 'integer'):
            assert not isinstance(value, bool)
    if isinstance(value, dict):
        assert all(k in value for k in schema.get('required', [])), (value, schema)
        for k, v in value.items():
            if k in schema.get('properties', {}):
                validate(v, schema['properties'][k])
            elif schema.get('additionalProperties') is False:
                raise AssertionError(k)
            elif isinstance(schema.get('additionalProperties'), dict):
                validate(v, schema['additionalProperties'])
    if isinstance(value, list):
        assert len(value) >= schema.get('minItems', 0)
        for item in value:
            validate(item, schema.get('items', {}))
    if isinstance(value, str):
        assert len(value) >= schema.get('minLength', 0)
        if 'pattern' in schema:
            assert re.search(schema['pattern'], value), (value, schema)
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        assert value >= schema.get('minimum', -float('inf'))
        assert value > schema.get('exclusiveMinimum', -float('inf'))


# All lane tests read their code, contracts and fixture packs from a frozen temporary
# checkout. Its complete bytes and mtimes are checked after the module's whole suite.
SUITE_CHECKOUT = None
SUITE_BEFORE = None

def setUpModule():
    global ROOT, FIXTURES, portfolio, compute, SUITE_CHECKOUT, SUITE_BEFORE
    source = ROOT
    SUITE_CHECKOUT = tempfile.TemporaryDirectory()
    ROOT = Path(SUITE_CHECKOUT.name).resolve()
    for relative in ('scripts/portfolio.py', 'scripts/compute_adapter.py'):
        path = ROOT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, path)
    shutil.copytree(source / 'contracts/portfolio', ROOT / 'contracts/portfolio')
    for name in ('portfolio_registry', 'portfolio_facts', 'kernel_scan', 'compute_batch', 'compute_record'):
        relative = 'contracts/schemas/' + name + '_v1.json'
        path = ROOT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, path)
    shutil.copytree(FIXTURES, ROOT / 'tests/fixtures/m12_portfolio')
    FIXTURES = ROOT / 'tests/fixtures/m12_portfolio'
    for args in [('init', '-q'), ('config', 'user.name', 'fixture'), ('config', 'user.email', 'fixture@example.invalid'), ('add', '.'), ('commit', '-qm', 'frozen fixture checkout')]:
        subprocess.check_call(['git', '-C', str(ROOT), *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    portfolio, compute = module('portfolio'), module('compute_adapter')
    SUITE_BEFORE = fingerprint(ROOT)


def tearDownModule():
    try:
        assert fingerprint(ROOT) == SUITE_BEFORE, 'temporary checkout changed during the suite'
    finally:
        SUITE_CHECKOUT.cleanup()


class Base(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.home = self.base / 'private'
        self.home.mkdir(mode=0o700)
        self.workspace = self.base / 'workspace'
        self.workspace.mkdir()
        self.enterContext(mock.patch.dict(os.environ, {'PYTHONDONTWRITEBYTECODE': '1'}))

    def pack(self, mode='empirical', suffix=''):
        path = self.base / (mode + suffix)
        shutil.copytree(FIXTURES / mode, path)
        return path

    def cli(self, *args, ok=True, home=True):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = portfolio.main([*(['--home', str(self.home)] if home else []), '--as-of', AS_OF, *map(str, args)])
        if ok:
            self.assertEqual(code, 0, err.getvalue())
        else:
            self.assertEqual(code, 2, out.getvalue())
        return out.getvalue().strip(), err.getvalue()

    def register(self, path, key='toy', category=None):
        return self.cli('register', '--project-id', key, '--path', path, *(['--category', category] if category else []))

    def observe(self, key='toy'):
        path, _ = self.cli('observe', '--project', key)
        data = json.loads(Path(path).read_text())
        self.schema(data, 'portfolio_facts')
        self.assertEqual(len({f['id'] for f in data['facts']}), len(data['facts']))
        self.assertEqual(len(data['facts']), 13)
        return Path(path), {r['kind']: r for r in data['facts']}

    def schema(self, value, name):
        validate(value, json.loads((ROOT / 'contracts/schemas' / (name + '_v1.json')).read_text()))

    def git(self, directory, *args):
        return subprocess.check_output(['git', '-C', str(directory), *args], stderr=subprocess.DEVNULL).decode().strip()

    def init_git(self, directory):
        self.git(directory, 'init', '-q')
        self.git(directory, 'config', 'user.name', 'fixture')
        self.git(directory, 'config', 'user.email', 'fixture@example.invalid')

    def commit(self, directory):
        self.git(directory, 'add', '.')
        self.git(directory, 'commit', '-qm', 'toy revision')
        return self.git(directory, 'rev-parse', 'HEAD')

    def history(self):
        ref = self.base / 'kernel'
        ref.mkdir()
        self.init_git(ref)
        put(ref, 'contracts/kernel_interface.json', {'kernel_version': '1.2.0'})
        for name in ('swarm', 'stale', 'local', 'steady'):
            put(ref, 'scripts/' + name + '.py', '# ' + name + ' alpha\n')
        c1 = self.commit(ref)
        put(ref, 'scripts/stale.py', '# stale beta\n')
        c2 = self.commit(ref)
        put(ref, 'scripts/stale.py', '# stale gamma\n')
        put(ref, 'scripts/added.py', '# added\n')
        c3 = self.commit(ref)
        return ref, (c1, c2, c3)


class PortfolioTests(Base):
    def test_register_list_modes_and_rejections(self):
        for mode in ('empirical', 'modeling', 'hybrid'):
            path = self.pack(mode)
            self.register(path, mode)
            self.assertIn('duplicate_project_id', self.cli('register', '--project-id', mode, '--path', path, ok=False)[1])
            self.assertIn('duplicate_project_path', self.cli('register', '--project-id', 'other', '--path', path, ok=False)[1])
            self.assertIn('category_with_pack_manifest', self.cli('register', '--project-id', 'other', '--path', path, '--category', mode, ok=False)[1])
        data = json.loads(self.cli('list', '--json')[0])
        self.schema(data, 'portfolio_registry')
        for row in data['projects']:
            self.assertEqual(row['category'], row['project_id'])
            self.assertEqual(row['pack_interface']['kernel_requires'], '>=1.0,<2')
            self.assertEqual(row['category_source'], 'pack_manifest')
            source = row['pack_interface']['source']
            self.assertEqual(source['sha256'], portfolio.sha((Path(row['path']) / source['path']).read_bytes()))
        self.assertIn('project_path_not_directory', self.cli('register', '--project-id', 'missing', '--path', self.base / 'missing', ok=False)[1])
        self.assertIn('project_id_invalid', self.cli('register', '--project-id', 'X', '--path', self.base, ok=False)[1])
        for line in (self.home / 'portfolio/registry.jsonl').read_text().splitlines():
            self.schema(json.loads(line), 'portfolio_registry')

    def test_all_stages_and_evidence_in_each_mode(self):
        for mode in ('empirical', 'modeling', 'hybrid'):
            for stage in ('intake', 'design', 'design_locked', 'execution', 'released'):
                key = mode + '_' + stage
                p = self.pack(mode, '_' + stage)
                shutil.rmtree(p / '.orchestrator')
                shutil.rmtree(p / 'reports/status/swarm_runs')
                if stage in ('design', 'design_locked'):
                    put(p, 'design/idea.md', 'A toy design.\n')
                if stage == 'design_locked':
                    put(p, 'design/lock.json', {'locked': True})
                if stage == 'execution':
                    put(p, '.orchestrator/backlog/T.md', '## Status\n- State: blocked\n')
                if stage == 'released':
                    put(p, 'reports/status/releases/release_toy.json', {})
                self.register(p, key)
                _, facts = self.observe(key)
                value = facts['stage']['value']
                self.assertEqual(value['stage'], stage)
                self.assertEqual(value.get('no_design_lock', False), stage in ('execution', 'released'))
                self.assertTrue(facts['stage']['sources'])
                for source in facts['stage']['sources']:
                    self.assertEqual(source['sha256'], portfolio.sha((p / source['path']).read_bytes()))
        p = self.base / 'not_pack'
        p.mkdir()
        self.register(p, 'empty', 'hybrid')
        _, facts = self.observe('empty')
        self.assertEqual(facts['stage']['reason'], 'not_a_pack')

    def test_facts_spend_states_questions_events_and_deadlines(self):
        p = self.pack()
        self.register(p)
        self.cli('deadline', '--project', 'toy', '--add', 'draft', '--date', '2026-01-08', '--label', 'Toy draft', '--asserted-by', 'owner')
        source = put(self.base, 'deadline.txt', 'Toy due date.\n')
        self.cli('deadline', '--project', 'toy', '--add', 'early', '--date', '2026-01-04', '--label', 'Early', '--source', source)
        first, facts = self.observe()
        second, _ = self.observe()
        self.assertNotEqual(first, second)
        self.assertEqual(json.loads(first.read_text())['as_of'], AS_OF)
        self.assertEqual(facts['spend_to_date']['value'], {'estimated_cost_usd': 1.25, 'records_total': 2, 'records_with_usage': 1})
        self.assertEqual(facts['task_states']['value']['blocked'], 1)
        self.assertEqual(facts['unclassified_human_questions']['value'], ['.orchestrator/blocked/T_blocked.md'])
        self.assertEqual(facts['escalations']['value'], {'by_class': {'blocked_with_human': 1}, 'last_event_time': '2026-01-02T00:00:00Z', 'resolution_not_tracked': True})
        self.assertEqual([d['days_until'] for d in facts['deadlines']['value']], [1, 5])
        self.assertEqual(facts['deadlines']['value'][0]['source']['sha256'], portfolio.sha(source.read_bytes()))
        self.cli('deadline', '--project', 'toy', '--remove', 'early', '--reason', 'withdrawn')
        self.assertEqual(len(self.observe()[1]['deadlines']['value']), 1)
        (p / 'reports/status/swarm_runs/run_a.json').unlink()
        self.assertEqual(self.observe()[1]['spend_to_date']['reason'], 'no_usage_recorded')
        self.cli('retire', '--project', 'toy', '--reason', 'parked', '--by', 'owner')
        self.assertIn('project_retired', self.cli('observe', '--project', 'toy', ok=False)[1])
        self.assertEqual(self.cli('observe', '--all')[0], '')
        self.assertTrue(json.loads(self.cli('list', '--json')[0])['projects'][0]['retired'])
        for path in (self.home / 'portfolio').rglob('*'):
            self.assertEqual(path.stat().st_mode & 0o777, 0o700 if path.is_dir() else 0o600)
        for line in (self.home / 'portfolio/registry.jsonl').read_text().splitlines():
            self.schema(json.loads(line), 'portfolio_registry')

    def test_optional_records_unknown_and_recorded_components(self):
        for mode in ('empirical', 'modeling', 'hybrid'):
            p = self.pack(mode)
            (p / 'reports/adversary/rivals.json').unlink()
            self.register(p, mode)
            facts = self.observe(mode)[1]
            self.assertEqual(facts['gate_status']['reason'], 'no_gate_record')
            self.assertEqual(facts['panel_concerns_outstanding']['reason'], 'no_concern_record')
            self.assertEqual(facts['verification_status']['reason'], 'no_verification_record')
            records = [
                ('reports/proofs/toy/status.json', {'level': 'P2'}, 'proofs'),
                ('reports/adversary/rivals.json', {'rivals': [{'status': 'declared'}]}, 'rivals'),
                ('reports/reconstruction/toy/record.json', {'overall': 'agreed'}, 'reconstruction')]
            for path, record, component in records:
                file = put(p, path, record)
                value = self.observe(mode)[1]['verification_status']
                self.assertEqual(value['status'], 'recorded')
                self.assertIsNotNone(value['value'][component])
                self.assertEqual(len(value['value']['absent']), 2)
                self.assertEqual(value['sources'][0]['sha256'], portfolio.sha(file.read_bytes()))
                file.unlink()
            put(p, 'reports/status/gates/gate_run_old.json', {'generated_at_utc': '2026-01-01T00:00:00Z', 'git_sha': 'old', 'gates': [{'name': 'alpha', 'ok': True}]})
            put(p, 'reports/status/gates/gate_run_new.json', {'generated_at_utc': AS_OF, 'git_sha': 'new', 'gates': [{'name': 'beta', 'ok': False}]})
            put(p, 'reports/status/panel/concerns.json', {'concerns': [{'id': 'a', 'severity': 'fatal', 'status': 'open'}, {'id': 'b', 'severity': 'major', 'status': 'resolved'}]})
            facts = self.observe(mode)[1]
            self.assertEqual(facts['gate_status']['value']['failing_names'], ['beta'])
            self.assertEqual(facts['panel_concerns_outstanding']['value'], {'fatal': 1, 'major': 0, 'minor': 0})
            put(p, 'reports/status/gates/gate_run_new.json', {'broken': True})
            self.assertEqual(self.observe(mode)[1]['gate_status']['status'], 'unknown')

    def test_tasks_unparsed_readme_and_trailing_question(self):
        p = self.pack()
        self.register(p)
        put(p, '.orchestrator/active/README.md', '## Status\n- State: active\n')
        put(p, '.orchestrator/active/unparsed.md', 'State: active\n')
        put(p, '.orchestrator/active/question.md', '## Status\n- State: active\n## Notes / Decisions\n@human current\n\n## Other\nNo question\n')
        facts = self.observe()[1]
        self.assertEqual(facts['task_states']['value']['unparsed'], 1)
        self.assertEqual(facts['task_states']['value']['active'], 2)
        self.assertIn('.orchestrator/active/question.md', facts['unclassified_human_questions']['value'])

    def test_home_manifest_and_private_path_rejections(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIn('portfolio_home_not_configured', self.cli('list', home=False, ok=False)[1])
        self.assertIn('portfolio_home_missing', self.cli('--home', self.base / 'absent', 'list', ok=False)[1])
        self.home.chmod(0o750)
        self.assertIn('portfolio_home_permissions', self.cli('list', ok=False)[1])
        self.home.chmod(0o700)
        (self.base / '.git').write_text('fixture')
        self.assertIn('portfolio_home_in_git_worktree', self.cli('list', ok=False)[1])
        (self.base / '.git').unlink()
        with mock.patch.dict(os.environ, {'SWARM_PORTFOLIO_HOME': str(self.home)}):
            self.cli('list', home=False)
        contracts = self.base / 'contracts'
        shutil.copytree(portfolio.CONTRACTS, contracts)
        for target in ('stages.json', 'fact_probes.json', 'kernel_surface.json'):
            original = (contracts / target).read_bytes()
            (contracts / target).write_bytes(original + b' ')
            with mock.patch.object(portfolio, 'CONTRACTS', contracts):
                for command in ('register', 'list', 'deadline', 'retire', 'observe', 'kernel-scan', 'migration-report'):
                    self.assertIn('manifest_mismatch:' + target, self.cli(command, ok=False)[1])
            (contracts / target).write_bytes(original)
        (self.home / 'portfolio').symlink_to(self.workspace, target_is_directory=True)
        self.assertIn('private_store_symlink', self.cli('list', ok=False)[1])

    def test_kernel_classes_history_fork_readonly_and_report(self):
        ref, (c1, c2, c3) = self.history()
        p = self.pack()
        for name in ('swarm', 'stale', 'local', 'steady'):
            put(p, 'scripts/' + name + '.py', '# ' + name + ' alpha\n')
        put(p, 'scripts/local.py', '# local alpha\n# carried change\n')
        put(p, 'scripts/pack_only.py', '# pack\n')
        (p / 'scripts/escape.py').symlink_to(self.base / 'outside.py')
        put(self.base, 'outside.py', 'SECRET\n')
        self.init_git(p)
        self.commit(p)
        before, ref_before = fingerprint(p), fingerprint(ref)
        self.register(p)
        self.observe()
        original = portfolio.git_read
        directories = []
        def guarded(directory, *args):
            self.assertEqual(Path(directory), ref)
            directories.append((str(directory), args))
            return original(directory, *args)
        with mock.patch.object(portfolio, 'git_read', guarded):
            scan_path, _ = self.cli('kernel-scan', '--project', 'toy', '--kernel-root', ref)
        scan = json.loads(Path(scan_path).read_text())
        self.schema(scan, 'kernel_scan')
        files = {f['path']: f for f in scan['files']}
        self.assertEqual(files['scripts/steady.py']['class'], 'identical_to_current')
        self.assertEqual(files['scripts/stale.py']['class'], 'matches_history')
        self.assertEqual(files['scripts/stale.py']['newest_matching_commit'], c1)
        self.assertEqual(files['scripts/stale.py']['later_commits_changed_path'], 2)
        self.assertEqual(files['scripts/local.py']['class'], 'locally_modified')
        self.assertEqual(files['scripts/local.py']['against_fork_base'], {'added': 1, 'removed': 0})
        self.assertEqual(files['scripts/pack_only.py']['class'], 'project_only')
        self.assertEqual(files['scripts/added.py']['class'], 'absent_in_project')
        self.assertEqual(scan['fork_base']['commit'], c1)
        self.assertEqual(scan['interface_verdict'], 'admitted')
        self.assertIn({'tree': 'project', 'path': 'scripts/escape.py'}, scan['skipped_symlinks'])
        self.assertTrue(directories)
        report = self.base / 'migration.md'
        self.cli('migration-report', '--project', 'toy', '--out', report)
        self.assertIn('scripts/local.py', report.read_text())
        self.assertIn('No file in the project was changed.', report.read_text())
        self.assertIn('private_output_in_git_worktree', self.cli('migration-report', '--project', 'toy', '--out', p / 'migration.md', ok=False)[1])
        self.assertEqual(fingerprint(p), before)
        self.assertEqual(fingerprint(ref), ref_before)
        self.assertEqual(self.git(p, 'status', '--porcelain'), '')
        path, _ = self.cli('kernel-scan', '--project', 'toy', '--kernel-root', ref, '--max-commits', 1)
        self.assertTrue(json.loads(Path(path).read_text())['history_truncated'])

    def test_bindings_no_history_and_interface_verdicts(self):
        ref, _ = self.history()
        shutil.rmtree(ref / '.git')
        p = self.pack()
        put(p, 'Makefile', 'KERNEL_ROOT ?= ' + str(ref) + '\n')
        self.register(p)
        self.assertEqual(self.observe()[1]['kernel_binding']['value']['kind'], 'external_kernel_root')
        with mock.patch.object(portfolio, 'git_read', side_effect=AssertionError('no git')):
            path, _ = self.cli('kernel-scan', '--project', 'toy', '--kernel-root', ref)
        scan = json.loads(Path(path).read_text())
        self.assertEqual(scan['history'], 'unavailable')
        self.assertTrue(scan['binding']['points_at_reference'])
        for requires, version, verdict in [('>=1.0,<2', '1.2.0', 'admitted'), ('>2', '1.2', 'not_admitted'), ('==1.2', '1.2.0', 'admitted'), ('^1.0', '1.2', 'invalid'), ('<=2,>1', '1.2', 'admitted')]:
            self.assertEqual(portfolio.interface_verdict(requires, version), verdict)
        for requires, verdict in [('>2', 'not_admitted'), ('bad', 'invalid')]:
            put(p, 'contracts/pack.json', {'schema_version': 'research_swarm.pack.v1', 'kernel_requires': requires, 'project': {'mode': 'empirical'}})
            path, _ = self.cli('kernel-scan', '--project', 'toy', '--kernel-root', ref)
            self.assertEqual(json.loads(Path(path).read_text())['interface_verdict'], verdict)
        (p / 'Makefile').unlink()
        self.assertEqual(self.observe()[1]['kernel_binding']['value']['kind'], 'none')
        put(p, 'scripts/swarm.py', '# toy\n')
        self.assertEqual(self.observe()[1]['kernel_binding']['value']['kind'], 'embedded_copy')

    def test_nongit_project_is_never_an_output_destination(self):
        p = self.pack()
        self.register(p)
        ref, _ = self.history()
        self.cli('kernel-scan', '--project', 'toy', '--kernel-root', ref)
        self.assertIn('private_output_in_project', self.cli('migration-report', '--project', 'toy', '--out', p / 'report.md', ok=False)[1])
        self.assertIn('portfolio_home_inside_project', self.cli('register', '--project-id', 'ancestor', '--path', self.base, '--category', 'empirical', ok=False)[1])
        self.assertFalse((p / 'report.md').exists())

    def test_observe_does_not_read_escape_links_or_execute(self):
        p = self.pack()
        put(self.base, 'private.json', {'secret': True})
        (p / 'design').mkdir()
        (p / 'design/lock.json').symlink_to(self.base / 'private.json')
        put(p, 'Makefile', 'all:\n\ttouch SHOULD_NOT_EXIST\n')
        self.register(p)
        with mock.patch.object(subprocess, 'run', side_effect=AssertionError('project execution')):
            facts = self.observe()[1]
        self.assertEqual(facts['design_lock']['status'], 'unknown')
        self.assertFalse((p / 'SHOULD_NOT_EXIST').exists())
        self.assertNotIn('secret', json.dumps(facts))


class ComputeTests(Base):
    def batch(self, codes=None, caps=None):
        if codes is None:
            codes = ['from pathlib import Path; Path("out0/result").write_text("alpha")', 'from pathlib import Path; Path("out1/result").write_text("beta")']
        batch = {'schema_version': 'research_swarm.compute_batch.v1', 'batch_id': 'toy', 'adapter': 'local',
                 'caps': {'max_parallel': 2, 'max_wall_seconds_per_job': 3, 'max_output_bytes_per_job': 10000,
                          'max_bytes_scanned_total': 1000, 'max_spend_usd_total': 0},
                 'jobs': [{'job_id': 'job' + str(i), 'argv': [sys.executable, '-c', code], 'cwd': '.', 'outputs_dir': 'out' + str(i), 'inputs': [], 'env': {}} for i, code in enumerate(codes)]}
        batch['caps'].update(caps or {})
        return batch

    def run_batch(self, batch, name='batch', adapter=None):
        path = put(self.base, name + '.json', batch)
        loaded, sha = compute.load_batch(path)
        self.schema(loaded, 'compute_batch')
        adapter = adapter or compute.adapter_for(loaded, self.workspace)
        record = compute.run_batch(loaded, path, sha, self.workspace, adapter, AS_OF)
        self.schema(record, 'compute_record')
        return record

    def test_local_success_check_hashes_and_cli(self):
        batch = self.batch()
        input_path = put(self.workspace, 'input', 'toy bytes')
        batch['jobs'][0]['inputs'] = [{'path': 'input', 'sha256': compute.digest(input_path)}]
        record = self.run_batch(batch)
        self.assertEqual(record['overall'], 'complete')
        self.assertEqual(record['totals']['bytes_scanned'], 9)
        self.assertTrue(compute.check_record(record, self.workspace)['ok'])
        self.assertEqual(record['capabilities']['output_cap_enforcement'], 'polling')
        put(self.workspace, 'out0/result', 'changed')
        self.assertFalse(compute.check_record(record, self.workspace)['ok'])
        corrupted = copy.deepcopy(record)
        corrupted['overall'] = 'complete'
        corrupted['jobs'][0]['state'] = 'failed'
        self.assertIn('overall_mismatch', compute.check_record(corrupted, self.workspace)['errors'])
        cli_batch = self.batch(['print("toy")'])
        cli_batch['jobs'][0]['outputs_dir'] = 'cli_output'
        path = put(self.base, 'cli_batch.json', cli_batch)
        record_path = self.base / 'record.json'
        for args in [('estimate', '--batch', path), ('run', '--batch', path, '--record', record_path), ('check', '--record', record_path)]:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(compute.main([*map(str, args), '--workspace', str(self.workspace), '--as-of', AS_OF]), 0)

    def test_cap_input_workspace_adapter_and_environment(self):
        for cap in compute.CAPS:
            batch = self.batch()
            del batch['caps'][cap]
            path = put(self.base, 'missing.json', batch)
            with self.assertRaisesRegex(compute.Refusal, 'cap_missing:' + cap):
                compute.load_batch(path)
        batch = self.batch(['import os,sys; assert sys.stdin.read()==""; assert "PLANTED_SECRET" not in os.environ; assert os.environ["TOY"]=="yes"'])
        batch['jobs'][0]['env'] = {'TOY': 'yes'}
        with mock.patch.dict(os.environ, {'PLANTED_SECRET': 'not inherited'}):
            self.assertEqual(self.run_batch(batch)['overall'], 'complete')
        input_path = put(self.workspace, 'input', 'toy')
        batch = self.batch(['raise AssertionError("must not run")'])
        batch['jobs'][0]['inputs'] = [{'path': 'input', 'sha256': '0' * 64}]
        self.assertEqual(self.run_batch(batch)['jobs'][0]['state'], 'refused:input_hash_mismatch')
        batch['jobs'][0]['cwd'] = '..'
        self.assertEqual(self.run_batch(batch)['jobs'][0]['state'], 'refused:path_outside_workspace')
        for directory in ('/', str(Path.home())):
            with self.assertRaisesRegex(compute.Refusal, 'workspace_unsafe'):
                compute.workspace_path(directory)
        batch['adapter'] = 'unshipped'
        with self.assertRaisesRegex(compute.Refusal, 'adapter_not_available:unshipped'):
            compute.adapter_for(batch, self.workspace)

    def test_wall_and_output_kills_process_group(self):
        # The child heartbeat stops too; it cannot survive the leader's cap kill.
        code = 'import subprocess,sys,time,os; from pathlib import Path; p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"]); Path("out0/pids").write_text(str(os.getpid())+" "+str(p.pid)); time.sleep(60)'
        record = self.run_batch(self.batch([code], {'max_wall_seconds_per_job': 0.2}))
        self.assertEqual(record['jobs'][0]['state'], 'killed:wall_cap')
        self.assertNotEqual(record['jobs'][0]['exit_status'], 0)
        pids = (self.workspace / 'out0/pids').read_text().split()
        for pid in pids:
            deadline = time.monotonic() + 2
            while True:
                try:
                    os.kill(int(pid), 0)
                except ProcessLookupError:
                    break
                self.assertLess(time.monotonic(), deadline, 'process survived cap kill: ' + pid)
                time.sleep(0.01)
        shutil.rmtree(self.workspace / 'out0')
        code = 'from pathlib import Path; import time; Path("out0/large").write_bytes(b"x"*20000); time.sleep(60)'
        record = self.run_batch(self.batch([code], {'max_output_bytes_per_job': 100}))
        self.assertEqual(record['jobs'][0]['state'], 'killed:output_cap')
        shutil.rmtree(self.workspace / 'out0')
        record = self.run_batch(self.batch(['import sys,time; sys.stdout.write("x"*20000); sys.stdout.flush(); time.sleep(60)'], {'max_output_bytes_per_job': 100}))
        self.assertEqual(record['jobs'][0]['state'], 'killed:output_cap')
        self.assertGreater(record['jobs'][0]['streams']['stdout']['size_bytes'], 100)

    def test_parallelism_with_barrier_and_exact_active_count(self):
        # File locking measures simultaneous live jobs; a barrier proves two overlap.
        put(self.workspace, 'counter', {'active': 0, 'peak': 0})
        code = '''import fcntl,json,os
from pathlib import Path
from time import monotonic
f=open('counter','r+')
fcntl.flock(f,fcntl.LOCK_EX)
v=json.load(f); v['active']+=1; v['peak']=max(v['peak'],v['active'])
f.seek(0); json.dump(v,f); f.truncate(); f.flush()
Path('arrived_'+os.environ['JOB']).touch()
fcntl.flock(f,fcntl.LOCK_UN)
end=monotonic()+2
while len(list(Path('.').glob('arrived_*')))<2:
    if monotonic()>end: raise RuntimeError('second job never arrived')
fcntl.flock(f,fcntl.LOCK_EX)
f.seek(0); v=json.load(f); v['active']-=1; f.seek(0); json.dump(v,f); f.truncate(); f.flush()
fcntl.flock(f,fcntl.LOCK_UN)
'''
        batch = self.batch([code] * 4)
        for i, job in enumerate(batch['jobs']):
            job['env'] = {'JOB': str(i)}
        record = self.run_batch(batch)
        self.assertEqual(record['overall'], 'complete')
        value = json.loads((self.workspace / 'counter').read_text())
        self.assertEqual(value['peak'], 2)
        self.assertEqual(value['active'], 0)

    def test_driver_charging_estimates_and_actual_cap_reached(self):
        class Charging:
            started = []
            estimate_value = {'bytes_scanned': 0, 'spend_usd': 0, 'basis': 'toy'}
            actual_spend = 1
            actual_bytes = 0
            def __init__(self, workspace, caps):
                pass
            def capabilities(self):
                return {'kind': 'charging_fixture', 'charges_money': True, 'can_estimate': True, 'can_cancel': True}
            def estimate(self, job):
                return self.estimate_value
            def submit(self, job):
                self.started.append(job['job_id'])
                return job
            def poll(self, handle):
                return {'done': True}
            def cancel(self, handle):
                raise AssertionError('unexpected cancel')
            def collect(self, handle):
                return {'state': 'succeeded', 'exit_status': 0, 'outputs': [], 'usage': {'wall_seconds': 0, 'bytes_scanned': self.actual_bytes, 'bytes_written': 0, 'spend_usd': self.actual_spend}}
        compute.register_adapter('charging_fixture', Charging)
        self.addCleanup(compute.ADAPTERS.pop, 'charging_fixture')
        batch = self.batch(['pass'] * 3, {'max_parallel': 1, 'max_spend_usd_total': 1})
        batch['adapter'] = 'charging_fixture'
        Charging.estimate_value = {'bytes_scanned': 0, 'spend_usd': 2, 'basis': 'toy'}
        record = self.run_batch(batch)
        self.assertEqual(Charging.started, [])
        self.assertEqual(record['jobs'][0]['state'], 'refused:estimate_exceeds:max_spend_usd_total')
        Charging.estimate_value = None
        record = self.run_batch(batch)
        self.assertEqual(Charging.started, [])
        self.assertEqual(record['jobs'][0]['state'], 'refused:estimate_unavailable')
        Charging.estimate_value = {'bytes_scanned': 0, 'spend_usd': 0, 'basis': 'toy'}
        record = self.run_batch(batch)
        self.assertEqual(Charging.started, ['job0'])
        self.assertEqual([j['state'] for j in record['jobs']], ['succeeded', 'not_started:cap_reached', 'not_started:cap_reached'])
        self.assertTrue(compute.check_record(record, self.workspace)['ok'])
        Charging.started = []
        Charging.actual_spend, Charging.actual_bytes = 0, 3
        Charging.estimate_value = {'bytes_scanned': 1, 'spend_usd': 0, 'basis': 'toy'}
        batch['caps']['max_bytes_scanned_total'] = 3
        record = self.run_batch(batch)
        self.assertEqual(Charging.started, ['job0'])
        self.assertEqual(record['jobs'][1]['state'], 'not_started:cap_reached')
        record['totals']['bytes_scanned'] = 4
        self.assertIn('totals_mismatch', compute.check_record(record, self.workspace)['errors'])
        record['jobs'][0]['usage']['bytes_scanned'] = 4
        self.assertIn('total_cap_exceeded:max_bytes_scanned_total', compute.check_record(record, self.workspace)['errors'])

    def test_driver_enforces_per_job_caps_for_another_adapter(self):
        class Pending:
            def __init__(self, workspace, caps):
                self.cancelled = 0
                self.written = 100
            def capabilities(self):
                return {'kind': 'pending_fixture', 'charges_money': False, 'can_estimate': True, 'can_cancel': True}
            def estimate(self, job):
                return {'bytes_scanned': 0, 'spend_usd': 0, 'basis': 'toy'}
            def submit(self, job):
                return job
            def poll(self, handle):
                return {'done': False, 'usage': {'bytes_written': self.written}}
            def cancel(self, handle):
                self.cancelled += 1
            def collect(self, handle):
                return {'state': 'failed', 'exit_status': None, 'outputs': [], 'usage': {'wall_seconds': 0, 'bytes_scanned': 0, 'bytes_written': self.written, 'spend_usd': 0}}
        batch = self.batch(['pass'], {'max_output_bytes_per_job': 10})
        adapter = Pending(self.workspace, batch['caps'])
        record = self.run_batch(batch, adapter=adapter)
        self.assertEqual(record['jobs'][0]['state'], 'killed:output_cap')
        self.assertEqual(adapter.cancelled, 1)
        adapter.written = 0
        batch['caps']['max_wall_seconds_per_job'] = 0.001
        record = self.run_batch(batch, adapter=adapter)
        self.assertEqual(record['jobs'][0]['state'], 'killed:wall_cap')
        self.assertEqual(adapter.cancelled, 2)

    def test_temporary_checkout_unchanged(self):
        checkout = self.base / 'checkout'
        checkout.mkdir()
        self.init_git(checkout)
        put(checkout, 'tracked', 'unchanged\n')
        self.commit(checkout)
        before = fingerprint(checkout)
        self.run_batch(self.batch())
        self.assertEqual(fingerprint(checkout), before)
        self.assertEqual(self.git(checkout, 'status', '--porcelain'), '')


class PortfolioRegressionTests(Base):
    def test_02_incomplete_pack_interface_and_unique_facts(self):
        p = self.pack()
        self.register(p)
        for missing in ('schema_version', 'kernel_requires'):
            pack = {'schema_version': 'toy.v1', 'kernel_requires': '>=1', 'project': {'mode': 'empirical'}}
            del pack[missing]
            put(p, 'contracts/pack.json', pack)
            facts = self.observe()[1]
            self.assertEqual(facts['pack_interface']['reason'], 'pack_interface_missing')
            self.assertEqual(facts['category']['value'], 'empirical')
            other = self.pack('modeling', missing)
            put(other, 'contracts/pack.json', pack)
            self.register(other, 'toy_' + missing)
        rows = json.loads(self.cli('list', '--json')[0])
        self.schema(rows, 'portfolio_registry')
        for row in rows['projects'][1:]:
            self.assertIsNone(row['pack_interface'])
            self.assertEqual(row['pack_interface_reason'], 'pack_interface_missing')
        snapshot = json.loads(self.observe()[0].read_text())
        snapshot['facts'].append(snapshot['facts'][0])
        before = fingerprint(self.home)
        with mock.patch.object(portfolio, 'facts_for', return_value=snapshot):
            self.assertIn('duplicate_fact_id', self.cli('observe', '--project', 'toy', ok=False)[1])
        self.assertEqual(fingerprint(self.home), before)

    def test_03_deleted_reference_paths_are_never_missing_or_replaceable(self):
        ref, _ = self.history()
        for name in ('stale', 'steady'):
            (ref / ('scripts/' + name + '.py')).unlink()
        self.commit(ref)
        p = self.pack()
        put(p, 'scripts/stale.py', '# stale alpha\n')
        self.register(p)
        path, _ = self.cli('kernel-scan', '--project', 'toy', '--kernel-root', ref)
        scan = json.loads(Path(path).read_text())
        self.schema(scan, 'kernel_scan')
        rows = {r['path']: r for r in scan['files']}
        self.assertEqual(rows['scripts/stale.py']['class'], 'removed_in_reference')
        self.assertNotIn('scripts/steady.py', rows)
        self.assertEqual(scan['historical_paths_absent_in_project'], 1)
        report = portfolio.migration_text(scan)
        removed = report.split('## Paths removed in the reference')[1].split('## ')[0]
        self.assertIn('scripts/stale.py', removed)
        self.assertNotIn('scripts/steady.py', removed)
        stale = report.split('## Stale files')[1].split('## ')[0]
        self.assertNotIn('scripts/stale.py', stale)

    def test_04_missing_root_preserves_observation(self):
        p = self.pack()
        self.register(p)
        self.cli('observe', '--project', 'toy')
        before = fingerprint(self.home)
        shutil.rmtree(p)
        for replacement in (False, True):
            if replacement:
                p.write_text('not a directory')
            self.assertIn('project_path_missing', self.cli('observe', '--project', 'toy', ok=False)[1])
            self.assertEqual(fingerprint(self.home), before)
            row = json.loads(self.cli('list', '--json')[0])['projects'][0]
            self.assertEqual(row['stage']['stage'], 'execution')
            self.assertEqual(row['stage_observed_at'], AS_OF)

    def test_04_unreadable_tasks_do_not_infer_a_lower_stage(self):
        p = self.pack()
        self.register(p)
        shutil.rmtree(p / 'reports/status/swarm_runs')
        original = portfolio.Project.read
        def unreadable(project, name):
            if str(name).endswith('T_blocked.md'):
                raise PermissionError('synthetic task read')
            return original(project, name)
        with mock.patch.object(portfolio.Project, 'read', unreadable):
            facts = self.observe()[1]
            self.assertEqual(facts['task_states']['status'], 'unknown')
            self.assertEqual(facts['stage']['status'], 'unknown')
            put(p, 'reports/status/swarm_runs/one.json', {})
            self.assertEqual(self.observe()[1]['stage']['value']['stage'], 'execution')

    def test_04_walk_errors_and_task_directory_links_are_unknown(self):
        p = self.pack()
        self.register(p)
        original = portfolio.os.walk
        def broken(root, *args, **kwargs):
            if Path(root) == p / '.orchestrator/active':
                if kwargs.get('onerror'):
                    kwargs['onerror'](PermissionError('synthetic walk'))
                return iter(())
            return original(root, *args, **kwargs)
        with mock.patch.object(portfolio.os, 'walk', broken):
            facts = self.observe()[1]
            self.assertEqual(facts['task_states']['status'], 'unknown')
            self.assertEqual(facts['stage']['value']['stage'], 'execution')
        shutil.rmtree(p / '.orchestrator/active')
        (p / '.orchestrator/active').symlink_to(p / '.orchestrator/backlog', target_is_directory=True)
        fact = self.observe()[1]['task_states']
        self.assertEqual(fact['status'], 'unknown')
        self.assertIn('task_directory_symlink', fact['reason'])

    def test_09_no_matching_files_means_no_fork_base(self):
        ref, _ = self.history()
        p = self.pack()
        put(p, 'scripts/local.py', '# wholly new\n')
        self.register(p)
        path, _ = self.cli('kernel-scan', '--project', 'toy', '--kernel-root', ref)
        scan = json.loads(Path(path).read_text())
        self.assertIsNone(scan['fork_base']['commit'])
        self.assertEqual(scan['fork_base']['match_count'], 0)

    def test_09_later_change_count_uses_revision_path_count(self):
        ref, (c1, _, _) = self.history()
        p = self.pack()
        put(p, 'scripts/stale.py', '# stale alpha\n')
        self.register(p)
        original = portfolio.git_read
        def counted(root, *args):
            if args == ('rev-list', '--count', c1 + '..HEAD', '--', 'scripts/stale.py'):
                return b'7\n'
            return original(root, *args)
        with mock.patch.object(portfolio, 'git_read', side_effect=counted) as read:
            path, _ = self.cli('kernel-scan', '--project', 'toy', '--kernel-root', ref)
        row = next(r for r in json.loads(Path(path).read_text())['files'] if r['path'] == 'scripts/stale.py')
        self.assertEqual(row['later_commits_changed_path'], 7)
        self.assertTrue(any(c.args[1:] == ('rev-list', '--count', c1 + '..HEAD', '--', 'scripts/stale.py') for c in read.call_args_list))

    def test_10_symlink_loops_escapes_and_all_failure_reporting(self):
        p = self.pack()
        self.register(p)
        (p / 'design').mkdir()
        (p / 'design/lock.json').symlink_to('lock.json')
        self.assertEqual(self.observe()[1]['design_lock']['status'], 'unknown')
        ref, _ = self.history()
        (p / 'scripts').mkdir()
        (p / 'scripts/swarm.py').symlink_to(self.base / 'outside')
        path, _ = self.cli('kernel-scan', '--project', 'toy', '--kernel-root', ref)
        self.assertIn({'tree': 'project', 'path': 'scripts/swarm.py'}, json.loads(Path(path).read_text())['skipped_symlinks'])
        for key in ('bad_one', 'good_one', 'bad_two'):
            self.register(self.pack('modeling', key), key)
        for command in ('observe', 'kernel-scan'):
            target = 'facts_for' if command == 'observe' else 'kernel_scan'
            original = getattr(portfolio, target)
            def failing(entry, *args):
                if entry['project_id'].startswith('bad_'):
                    raise portfolio.Refusal('synthetic_failure')
                return original(entry, *args)
            extra = ['--kernel-root', ref] if command == 'kernel-scan' else []
            with mock.patch.object(portfolio, target, failing):
                out, err = self.cli(command, '--all', *extra, ok=False)
            self.assertIn('bad_one: synthetic_failure', err)
            self.assertIn('bad_two: synthetic_failure', err)
            self.assertTrue(any('good_one' in line for line in out.splitlines()))

    def test_11_git_environment_cannot_redirect_reference(self):
        ref, _ = self.history()
        other = self.base / 'other'
        other.mkdir()
        self.init_git(other)
        put(other, 'alien', 'unrelated')
        alien = self.commit(other)
        expected = self.git(ref, 'rev-parse', 'HEAD')
        with mock.patch.dict(os.environ, {'GIT_DIR': str(other / '.git'), 'GIT_WORK_TREE': str(other), 'GIT_INDEX_FILE': str(other / 'index'), 'GIT_TRACE': '1'}):
            self.assertEqual(portfolio.git_read(ref, 'rev-list', '--max-count=1', 'HEAD').decode().strip(), expected)
            with mock.patch.object(portfolio.subprocess, 'run', return_value=mock.Mock(stdout=b'')) as run:
                portfolio.git_read(ref, 'rev-list', 'HEAD')
                self.assertFalse(any(k.startswith('GIT_') for k in run.call_args.kwargs['env']))
        self.assertNotEqual(expected, alien)

    def test_12_store_rechecks_git_entries_before_every_write(self):
        p = self.pack()
        self.register(p)
        self.observe()
        for relative in ('', 'facts', 'facts/toy'):
            location = self.home / 'portfolio' / relative / '.git'
            location.write_text('synthetic git entry')
            before = fingerprint(self.home)
            self.assertIn('portfolio_home_in_git_worktree', self.cli('observe', '--project', 'toy', ok=False)[1])
            self.assertEqual(fingerprint(self.home), before)
            location.unlink()

    def test_13_empty_gate_record_is_unknown(self):
        p = self.pack()
        self.register(p)
        put(p, 'reports/status/gates/gate_run_empty.json', {'generated_at_utc': AS_OF, 'git_sha': 'toy', 'gates': []})
        fact = self.observe()[1]['gate_status']
        self.assertEqual(fact['status'], 'unknown')
        self.assertEqual(fact['reason'], 'no_gates_listed')
        self.assertEqual(len(fact['sources']), 1)


class ComputeRegressionTests(Base):
    batch = ComputeTests.batch
    run_batch = ComputeTests.run_batch

    def cli_run(self, batch, adapter=None):
        path = put(self.base, 'regression_batch.json', batch)
        record = self.base / 'regression_record.json'
        with mock.patch.object(compute, 'adapter_for', return_value=adapter) if adapter else mock.patch.dict(compute.ADAPTERS, {}):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = compute.main(['run', '--batch', str(path), '--workspace', str(self.workspace), '--record', str(record), '--as-of', AS_OF])
        self.assertIn(code, (0, 2))
        data = json.loads(record.read_text())
        self.schema(data, 'compute_record')
        return data

    def test_01_immediate_exit_over_output_cap_writes_valid_record(self):
        batch = self.batch(['from pathlib import Path; Path("out0/large").write_bytes(b"x"*20000)'], {'max_output_bytes_per_job': 10})
        original = compute.LocalAdapter.submit
        def exited(adapter, job):
            handle = original(adapter, job)
            if hasattr(os, 'waitid'):
                os.waitid(os.P_PID, handle['process'].pid, os.WEXITED | os.WNOWAIT)
            else:
                handle['process'].wait()
            return handle
        with mock.patch.object(compute.LocalAdapter, 'submit', exited), mock.patch.object(compute.os, 'killpg', side_effect=PermissionError('synthetic exited group')):
            record = self.cli_run(batch)
        self.assertEqual(record['jobs'][0]['state'], 'killed:output_cap')
        self.assertEqual(record['jobs'][0]['exit_status'], 0)
        self.assertTrue(compute.check_record(record, self.workspace)['ok'])

    def test_01_exit_just_after_wall_cap_is_reaped_and_recorded(self):
        batch = self.batch(['pass'], {'max_wall_seconds_per_job': 0.001})
        original = compute.LocalAdapter.submit
        def exited(adapter, job):
            handle = original(adapter, job)
            if hasattr(os, 'waitid'):
                os.waitid(os.P_PID, handle['process'].pid, os.WEXITED | os.WNOWAIT)
            else:
                handle['process'].wait()
            return handle
        with mock.patch.object(compute.LocalAdapter, 'submit', exited), mock.patch.object(compute.os, 'killpg', side_effect=PermissionError('synthetic exited group')):
            record = self.cli_run(batch)
        self.assertEqual(record['jobs'][0]['state'], 'succeeded')
        self.assertTrue(compute.check_record(record, self.workspace)['ok'])

    def test_01_cleanup_cancels_every_handle_and_records_every_job(self):
        class Broken(compute.LocalAdapter):
            cancelled = []
            handles = []
            def submit(self, job):
                handle = super().submit(job)
                self.handles.append(handle)
                return handle
            def poll(self, handle):
                raise RuntimeError('synthetic polling fault')
            def cancel(self, handle):
                self.cancelled.append(handle['job']['job_id'])
                super().cancel(handle)
                if len(self.cancelled) == 1:
                    raise OSError('synthetic cancel fault')
        batch = self.batch(['import time; time.sleep(60)'] * 3)
        adapter = Broken(self.workspace, batch['caps'])
        try:
            record = self.cli_run(batch, adapter)
        finally:
            for handle in adapter.handles:
                adapter.kill_group(handle)
                for name in ('stdout', 'stderr'):
                    handle[name].close()
        self.assertEqual(adapter.cancelled, ['job0', 'job1'])
        self.assertEqual(len(record['jobs']), 3)
        self.assertEqual(record['jobs'][2]['state'], 'not_started:adapter_error')
        self.assertTrue(compute.check_record(record, self.workspace)['ok'])

    def test_01_record_is_only_published_atomically_after_run(self):
        batch = self.batch(['pass'])
        original = compute.run_batch
        destination = self.base / 'regression_record.json'
        completed = []
        def finished(*args):
            self.assertFalse(destination.exists())
            prepared = list(self.base.glob('tmp*'))
            self.assertEqual(len(prepared), 1)
            self.assertEqual(prepared[0].parent, destination.parent)
            record = original(*args)
            completed.append(record)
            return record
        with mock.patch.object(compute, 'run_batch', finished):
            record = self.cli_run(batch)
        self.assertTrue(destination.is_file())
        self.assertEqual(record, completed[0])
        self.assertEqual(record['overall'], 'complete')
        self.assertEqual(list(self.base.glob('tmp*')), [])
        published = destination.read_bytes()
        err = io.StringIO()
        with mock.patch.object(compute, 'run_batch', side_effect=AssertionError('must not run')):
            with redirect_stderr(err):
                self.assertEqual(compute.main(['run', '--batch', str(self.base / 'regression_batch.json'), '--workspace', str(self.workspace), '--record', str(destination), '--as-of', AS_OF]), 2)
        self.assertIn('record_already_exists', err.getvalue())
        self.assertEqual(destination.read_bytes(), published)
        self.assertEqual(list(self.base.glob('tmp*')), [])
        destination.unlink()
        with mock.patch.object(compute, 'run_batch', side_effect=ValueError('synthetic failure')):
            with redirect_stderr(io.StringIO()):
                self.assertEqual(compute.main(['run', '--batch', str(self.base / 'regression_batch.json'), '--workspace', str(self.workspace), '--record', str(destination), '--as-of', AS_OF]), 2)
        self.assertFalse(destination.exists())

    def test_05_existing_and_overlapping_outputs_are_refused(self):
        put(self.workspace, 'out0/preexisting', 'not produced by job')
        record = self.run_batch(self.batch(['raise AssertionError("must not start")']))
        self.assertEqual(record['jobs'][0]['state'], 'refused:outputs_dir_not_empty')
        self.assertEqual(record['jobs'][0]['outputs'], [])
        for path in ('out0', 'out0/nested'):
            batch = self.batch(['pass', 'pass'])
            batch['jobs'][1]['outputs_dir'] = path
            with mock.patch.object(compute.LocalAdapter, 'submit', side_effect=AssertionError('must not submit')):
                record = self.run_batch(batch)
            self.assertTrue(all(r['state'] == 'refused:outputs_dir_overlap' for r in record['jobs']))

    def test_06_vanishing_output_is_skipped_and_listing_fault_is_failed(self):
        batch = self.batch(['import time; time.sleep(60)'])
        adapter = compute.LocalAdapter(self.workspace, batch['caps'])
        handle = adapter.submit(batch['jobs'][0])
        try:
            gone = self.workspace / 'out0/gone'
            with mock.patch.object(adapter, 'output_paths', return_value=[gone]):
                self.assertFalse(adapter.poll(handle)['done'])
            with mock.patch.object(compute.os, 'walk', side_effect=PermissionError('synthetic listing fault')):
                self.assertTrue(adapter.poll(handle)['done'])
                result = adapter.collect(handle)
            self.assertEqual(result['state'], 'failed:output_listing')
            self.assertIsNotNone(result['exit_status'])
        finally:
            adapter.kill_group(handle)
            for key in ('stdout', 'stderr'):
                handle[key].close()
        shutil.rmtree(self.workspace / 'out0')
        with mock.patch.object(compute.LocalAdapter, 'output_paths', side_effect=PermissionError('synthetic listing fault')):
            record = self.run_batch(batch)
        self.assertEqual(record['jobs'][0]['state'], 'failed:output_listing')
        self.assertIsNotNone(record['jobs'][0]['started_at_utc'])
        self.assertTrue(compute.check_record(record, self.workspace)['ok'])

    def test_07_estimated_bytes_equal_cap_and_zero_inputs_complete(self):
        for cap in (0, 6):
            batch = self.batch(['pass'] * 3, {'max_parallel': 1, 'max_bytes_scanned_total': cap})
            if cap:
                path = put(self.workspace, 'input', 'abc')
                for job in batch['jobs'][:2]:
                    job['inputs'] = [{'path': 'input', 'sha256': compute.digest(path)}]
            self.assertEqual(self.run_batch(batch)['overall'], 'complete')

    def test_08_exit_detection_precedes_hashing_and_wall_check(self):
        batch = self.batch(['pass'])
        adapter = compute.LocalAdapter(self.workspace, batch['caps'])
        handle = adapter.submit(batch['jobs'][0])
        handle['process'].wait()
        clock = [handle['started'] + 0.5]
        try:
            with mock.patch.object(compute.time, 'monotonic', side_effect=lambda: clock[0]):
                self.assertTrue(adapter.poll(handle)['done'])
                clock[0] += 20  # Collection latency is not execution time.
                row = adapter.collect(handle)
            self.assertEqual(row['state'], 'succeeded')
            self.assertEqual(row['usage']['wall_seconds'], 0.5)
        finally:
            for key in ('stdout', 'stderr'):
                handle[key].close()
        shutil.rmtree(self.workspace / 'out0')
        original = compute.LocalAdapter.collect
        def slow_collection(adapter, handle):
            with mock.patch.object(compute.time, 'monotonic', return_value=handle['started'] + 100):
                return original(adapter, handle)
        with mock.patch.object(compute.LocalAdapter, 'collect', slow_collection):
            record = self.cli_run(self.batch(['pass']))
        self.assertEqual(record['jobs'][0]['finished_at_utc'], AS_OF)
        self.assertTrue(compute.check_record(record, self.workspace)['ok'])
        # Exit can race the final wall check, even after an earlier poll saw it live.
        shutil.rmtree(self.workspace / 'out0')
        handle = adapter.submit(batch['jobs'][0])
        handle['process'].wait()
        try:
            with mock.patch.object(handle['process'], 'poll', side_effect=[None, None, 0]), mock.patch.object(compute.os, 'killpg', side_effect=ProcessLookupError), mock.patch.object(compute.time, 'monotonic', return_value=handle['started'] + 10):
                self.assertTrue(adapter.poll(handle)['done'])
            self.assertEqual(adapter.collect(handle)['state'], 'succeeded')
        finally:
            for key in ('stdout', 'stderr'):
                handle[key].close()

        class ExitDuringCancel:
            def capabilities(self):
                return {'kind': 'fixture', 'charges_money': False, 'can_estimate': True, 'can_cancel': True}
            def estimate(self, job):
                return {'bytes_scanned': 0, 'spend_usd': 0, 'basis': 'fixture'}
            def submit(self, job):
                return job
            def poll(self, handle):
                return {'done': False, 'usage': {'bytes_written': 0}}
            def cancel(self, handle):
                pass  # The job completed naturally just before cancellation.
            def collect(self, handle):
                return {'state': 'succeeded', 'exit_status': 0, 'outputs': [], 'usage': {'wall_seconds': 0.001, 'bytes_scanned': 0, 'bytes_written': 0, 'spend_usd': 0}}
        record = self.run_batch(self.batch(['pass'], {'max_wall_seconds_per_job': 0.001}), adapter=ExitDuringCancel())
        self.assertEqual(record['jobs'][0]['state'], 'succeeded')
        self.assertTrue(compute.check_record(record, self.workspace)['ok'])

    def test_14_adapter_metadata_is_flat_string_or_number_mapping(self):
        record = self.run_batch(self.batch(['pass']))
        record['jobs'][0]['adapter_metadata'] = {'job_id': 'toy-1', 'price_source': 'fixture', 'unit_price': 0.25}
        self.schema(record, 'compute_record')
        for invalid in ({'nested': {}}, {'flag': True}, {'missing': None}, {'array': []}):
            record['jobs'][0]['adapter_metadata'] = invalid
            with self.assertRaises(AssertionError):
                self.schema(record, 'compute_record')


class RoundTwoPortfolioTests(Base):
    def removed_scan(self):
        ref, commits = self.history()
        for name in ('stale', 'local', 'steady'):
            (ref / ('scripts/' + name + '.py')).unlink()
        self.commit(ref)
        p = self.pack()
        put(p, 'scripts/swarm.py', '# swarm alpha\n')
        put(p, 'scripts/stale.py', '# stale alpha\n')
        put(p, 'scripts/local.py', '# local alpha\n# project edit\n')
        self.register(p)
        path, _ = self.cli('kernel-scan', '--project', 'toy', '--kernel-root', ref)
        scan = json.loads(Path(path).read_text())
        self.schema(scan, 'kernel_scan')
        return scan, commits

    def test_round_two_03_modified_removed_path_keeps_local_deltas(self):
        scan, _ = self.removed_scan()
        row = next(r for r in scan['files'] if r['path'] == 'scripts/local.py')
        self.assertEqual(row['class'], 'locally_modified')
        self.assertIs(row['gone_from_reference'], True)
        self.assertEqual(row['against_fork_base'], {'added': 1, 'removed': 0})
        self.assertEqual(row['against_current'], {'added': 2, 'removed': 0})
        local = portfolio.migration_text(scan).split('## Local changes')[1].split('## ')[0]
        self.assertIn('scripts/local.py', local)
        self.assertIn('kernel no longer has', local)
        invalid = copy.deepcopy(scan)
        next(r for r in invalid['files'] if r['path'] == row['path'])['gone_from_reference'] = 'true'
        with self.assertRaises(AssertionError):
            self.schema(invalid, 'kernel_scan')

    def test_round_two_03_historical_removed_copy_names_matching_commit(self):
        scan, commits = self.removed_scan()
        row = next(r for r in scan['files'] if r['path'] == 'scripts/stale.py')
        self.assertEqual(row['class'], 'removed_in_reference')
        self.assertEqual(row['newest_matching_commit'], commits[0])
        invalid = copy.deepcopy(scan)
        del next(r for r in invalid['files'] if r['path'] == row['path'])['newest_matching_commit']
        with self.assertRaises(AssertionError):
            self.schema(invalid, 'kernel_scan')

    def test_round_two_03_historical_path_never_in_project_has_only_count(self):
        scan, _ = self.removed_scan()
        self.assertNotIn('scripts/steady.py', {r['path'] for r in scan['files']})
        self.assertEqual(scan['historical_paths_absent_in_project'], 1)
        self.assertNotIn('scripts/steady.py', portfolio.migration_text(scan))

    def test_round_two_06_walk_errors_only_block_surface_directories(self):
        ref, _ = self.history()
        p = self.pack()
        self.register(p)
        original = portfolio.os.scandir
        for tree in (p, ref):
            unrelated = tree / 'unrelated'
            unrelated.mkdir()
            unrelated_nested = tree / 'scripts/unrelated'
            unrelated_nested.mkdir(parents=True)
            relevant = tree / 'contracts/schemas'
            relevant.mkdir(parents=True, exist_ok=True)
            relevant_nested = relevant / 'nested'
            relevant_nested.mkdir()
            for directory, blocks in ((unrelated, False), (unrelated_nested, False), (tree, True),
                                      (tree / 'contracts', True), (relevant, True), (relevant_nested, True)):
                with self.subTest(tree=tree.name, directory=directory.name):
                    def inaccessible(path):
                        if not isinstance(path, int) and Path(path) == directory:
                            raise PermissionError(13, 'synthetic directory access denial', str(path))
                        return original(path)
                    with mock.patch.object(portfolio.os, 'scandir', inaccessible):
                        _, err = self.cli('kernel-scan', '--project', 'toy', '--kernel-root', ref, ok=not blocks)
                    if blocks:
                        self.assertIn('project_walk_error', err)

    def test_round_two_07_linked_manifest_prefix_makes_facts_unknown(self):
        for kind in ('run', 'release'):
            with self.subTest(kind=kind):
                p = self.pack(suffix=kind)
                shutil.rmtree(p / 'reports')
                records = p / 'linked_records'
                records.mkdir()
                relative = 'status/swarm_runs/run.json' if kind == 'run' else 'status/releases/release_one.json'
                put(records, relative, {'usage': {'estimated_cost_usd': 4}})
                (p / 'reports').symlink_to(records, target_is_directory=True)
                self.register(p, kind)
                facts = self.observe(kind)[1]
                for fact in ('stage', 'spend_to_date', 'gate_status', 'verification_status'):
                    self.assertEqual(facts[fact]['status'], 'unknown')
                    self.assertIn('project_directory_symlink:reports', facts[fact]['reason'])
                ref, _ = self.history() if kind == 'run' else (self.base / 'kernel', None)
                # A linked kernel prefix is still skipped and listed by kernel-scan.
                (p / 'scripts').symlink_to(records, target_is_directory=True)
                path, _ = self.cli('kernel-scan', '--project', kind, '--kernel-root', ref)
                scan = json.loads(Path(path).read_text())
                self.assertIn({'tree': 'project', 'path': 'scripts'}, scan['skipped_symlinks'])


class RoundTwoComputeTests(Base):
    batch = ComputeTests.batch
    run_batch = ComputeTests.run_batch

    def test_round_two_01_disappearing_output_subdirectory_is_skipped(self):
        batch = self.batch(['pass'])
        adapter = compute.LocalAdapter(self.workspace, batch['caps'])
        handle = adapter.submit(batch['jobs'][0])
        self.addCleanup(adapter.kill_group, handle)
        for stream in ('stdout', 'stderr'):
            self.addCleanup(handle[stream].close)
        handle['process'].wait()
        gone = handle['outputs_dir'] / 'gone'
        gone.mkdir()
        original = compute.os.scandir
        def vanish(path):
            if not isinstance(path, int) and Path(path) == gone:
                gone.rmdir()
            return original(path)
        with mock.patch.object(compute.os, 'scandir', vanish):
            self.assertTrue(adapter.poll(handle)['done'])
        row = adapter.collect(handle)
        self.assertEqual(row['state'], 'succeeded')
        self.assertEqual(row['outputs'], [])

    def test_round_two_02_second_submit_exception_never_drops_a_job(self):
        for count in (2, 3):
            for error in (RuntimeError, LookupError):
                with self.subTest(count=count, error=error.__name__):
                    class BrokenSubmit(compute.LocalAdapter):
                        def submit(self, job):
                            if job['job_id'] == 'job1':
                                raise error('synthetic submit fault')
                            return job
                        def poll(self, handle):
                            return {'done': True}
                        def collect(self, handle):
                            return {'state': 'succeeded', 'exit_status': 0,
                                    'usage': {'wall_seconds': 0, 'bytes_scanned': 0, 'bytes_written': 0, 'spend_usd': 0}}
                    batch = self.batch(['pass'] * count, {'max_parallel': 1})
                    record = self.run_batch(batch, adapter=BrokenSubmit(self.workspace, batch['caps']))
                    self.assertEqual([r['job_id'] for r in record['jobs']], [j['job_id'] for j in batch['jobs']])
                    self.assertEqual(record['jobs'][1]['state'], 'refused:adapter_submit_error')
                    self.assertEqual(record['overall'], 'incomplete')
                    self.assertTrue(compute.check_record(record, self.workspace)['ok'])

    def test_round_two_02_rejected_usage_is_never_recorded_or_collected_twice(self):
        for value in (-1, float('nan'), 'rejected'):
            with self.subTest(value=value):
                class InvalidUsage(compute.LocalAdapter):
                    collected = []
                    def submit(self, job):
                        return job
                    def poll(self, handle):
                        return {'done': True}
                    def collect(self, handle):
                        self.collected.append(handle['job_id'])
                        return {'state': 'succeeded', 'exit_status': 0, 'usage': {
                            'wall_seconds': 0, 'bytes_scanned': 0, 'bytes_written': 0, 'spend_usd': value}}
                batch = self.batch(['pass'] * 2, {'max_parallel': 1})
                adapter = InvalidUsage(self.workspace, batch['caps'])
                record = self.run_batch(batch, adapter=adapter)
                self.assertEqual(adapter.collected, ['job0'])
                self.assertEqual([r['job_id'] for r in record['jobs']], ['job0', 'job1'])
                self.assertEqual(record['jobs'][0]['state'], 'refused:actual_usage_invalid')
                self.assertEqual(record['jobs'][1]['state'], 'not_started:adapter_error')
                self.assertEqual(record['overall'], 'incomplete')
                self.assertEqual(record['totals']['spend_usd'], 0)
                self.assertTrue(all(compute.numeric(v) for row in record['jobs'] for v in row['usage'].values()))
                json.dumps(record, allow_nan=False)
                self.assertTrue(compute.check_record(record, self.workspace)['ok'])

    def test_round_two_04_bad_record_directory_starts_no_jobs(self):
        batch = self.batch(['from pathlib import Path; Path("ran").touch()'])
        path = put(self.base, 'batch.json', batch)
        unwritable = self.base / 'unwritable'
        unwritable.mkdir(mode=0o500)
        original = compute.tempfile.NamedTemporaryFile
        def create(*args, **kwargs):
            if Path(kwargs['dir']) == unwritable:
                raise PermissionError('synthetic unwritable record directory')
            return original(*args, **kwargs)
        for directory in (self.base / 'missing', unwritable):
            with self.subTest(directory=directory.name), mock.patch.object(compute.tempfile, 'NamedTemporaryFile', create):
                err = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(err):
                    code = compute.main(['run', '--batch', str(path), '--workspace', str(self.workspace), '--record', str(directory / 'record.json'), '--as-of', AS_OF])
                self.assertEqual(code, 2)
                self.assertIn('record_prepare_failed', err.getvalue())
                self.assertFalse((self.workspace / 'ran').exists())
                self.assertFalse((self.workspace / 'out0').exists())

    def test_round_two_04_publish_race_keeps_destination_and_complete_temporary(self):
        batch = self.batch(['pass'])
        path = put(self.base, 'batch.json', batch)
        destination = self.base / 'record.json'
        original_run, original_link = compute.run_batch, os.link
        def finished(*args):
            record = original_run(*args)
            # Also cover a destination appearing during the batch.
            destination.write_text('other process record')
            return record
        for during_publish in (False, True):
            with self.subTest(during_publish=during_publish):
                destination.unlink(missing_ok=True)
                def competing_link(source, target):
                    destination.write_text('other process record')
                    return original_link(source, target)
                err = io.StringIO()
                with mock.patch.object(compute, 'run_batch', original_run if during_publish else finished), mock.patch.object(compute.os, 'link', competing_link if during_publish else original_link):
                    with redirect_stdout(io.StringIO()), redirect_stderr(err):
                        code = compute.main(['run', '--batch', str(path), '--workspace', str(self.workspace), '--record', str(destination), '--as-of', AS_OF])
                self.assertEqual(code, 2)
                self.assertEqual(destination.read_text(), 'other process record')
                self.assertIn('record_publish_failed', err.getvalue())
                saved = [p for p in self.base.iterdir() if p.name.startswith('tmp')]
                self.assertEqual(len(saved), 1)
                self.assertIn(str(saved[0]), err.getvalue())
                record = json.loads(saved[0].read_text())
                self.assertEqual(record['overall'], 'complete')
                self.assertTrue(compute.check_record(record, self.workspace)['ok'])
                saved[0].unlink()
                shutil.rmtree(self.workspace / 'out0')

    def test_round_two_05_zero_estimate_spend_stops_at_positive_cap(self):
        class Charging(compute.LocalAdapter):
            started = []
            def capabilities(self):
                return {'kind': 'charging_fixture', 'charges_money': True, 'can_estimate': True, 'can_cancel': True}
            def estimate(self, job):
                return {'bytes_scanned': 0, 'spend_usd': 0, 'basis': 'toy'}
            def submit(self, job):
                self.started.append(job['job_id'])
                return job
            def poll(self, handle):
                return {'done': True}
            def collect(self, handle):
                return {'state': 'succeeded', 'exit_status': 0, 'usage': {
                    'wall_seconds': 0, 'bytes_scanned': 0, 'bytes_written': 0, 'spend_usd': 1}}
        batch = self.batch(['pass'] * 3, {'max_parallel': 1, 'max_spend_usd_total': 1})
        adapter = Charging(self.workspace, batch['caps'])
        record = self.run_batch(batch, adapter=adapter)
        self.assertEqual(adapter.started, ['job0'])
        self.assertEqual(record['totals']['spend_usd'], 1)
        self.assertEqual([r['state'] for r in record['jobs']], ['succeeded', 'not_started:cap_reached', 'not_started:cap_reached'])
        self.assertTrue(compute.check_record(record, self.workspace)['ok'])

    def test_round_two_05_spend_estimates_equal_cap_and_free_jobs_complete(self):
        for cap in (0, 3):
            with self.subTest(cap=cap):
                class Exact(compute.LocalAdapter):
                    def estimate(self, job):
                        return {'bytes_scanned': 0, 'spend_usd': cap / 3, 'basis': 'toy'}
                    def submit(self, job):
                        return job
                    def poll(self, handle):
                        return {'done': True}
                    def collect(self, handle):
                        return {'state': 'succeeded', 'exit_status': 0, 'usage': {
                            'wall_seconds': 0, 'bytes_scanned': 0, 'bytes_written': 0, 'spend_usd': cap / 3}}
                batch = self.batch(['pass'] * 3, {'max_parallel': 1, 'max_spend_usd_total': cap})
                record = self.run_batch(batch, adapter=Exact(self.workspace, batch['caps']))
                self.assertEqual(record['overall'], 'complete')
                self.assertEqual(record['totals']['spend_usd'], cap)
                self.assertTrue(compute.check_record(record, self.workspace)['ok'])

    def test_round_two_08_wall_race_preserves_collected_output_failures(self):
        for state in ('killed:output_cap', 'failed:output_listing'):
            with self.subTest(state=state):
                class ExitAfterPoll(compute.LocalAdapter):
                    def submit(self, job):
                        return job
                    def poll(self, handle):
                        return {'done': False, 'usage': {'bytes_written': 0}}
                    def cancel(self, handle):
                        pass
                    def collect(self, handle):
                        return {'state': state, 'exit_status': 0, 'usage': {
                            'wall_seconds': 2, 'bytes_scanned': 0, 'bytes_written': 0, 'spend_usd': 0}}
                batch = self.batch(['pass'], {'max_wall_seconds_per_job': 1})
                with mock.patch.object(compute.time, 'monotonic', side_effect=range(20)):
                    record = self.run_batch(batch, adapter=ExitAfterPoll(self.workspace, batch['caps']))
                self.assertEqual(record['jobs'][0]['state'], state)
                self.assertEqual(record['overall'], 'incomplete')
                self.assertTrue(compute.check_record(record, self.workspace)['ok'])


if __name__ == '__main__':
    unittest.main()
