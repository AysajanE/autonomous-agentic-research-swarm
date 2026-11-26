"""Synthetic, offline owner-interface acceptance and rejecting controls."""
import ast
import copy
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SOURCE = Path(__file__).resolve().parents[1]
ROOT = SOURCE
FIXTURES = SOURCE / 'tests/fixtures/m12_owner'
AS_OF = '2026-01-21T00:00:00Z'
HOME_TEMP = None
owner = None
BEFORE = None


def fingerprint(root):
    return {p.relative_to(root).as_posix(): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in root.rglob('*') if p.is_file()}


def setUpModule():
    global ROOT, FIXTURES, HOME_TEMP, BEFORE, owner
    HOME_TEMP = tempfile.TemporaryDirectory()
    ROOT = Path(HOME_TEMP.name) / 'checkout'
    ROOT.mkdir()
    for rel in ('scripts/owner_interface.py', 'contracts/owner', 'contracts/schemas/owner_ledger_v1.json',
                'contracts/schemas/triage_review_v1.json', 'tests/fixtures/m12_owner'):
        src, dst = SOURCE / rel, ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    subprocess.run(['git', 'init', '-q', str(ROOT)], check=True)
    FIXTURES = ROOT / 'tests/fixtures/m12_owner'
    spec = importlib.util.spec_from_file_location('owner_under_test', ROOT / 'scripts/owner_interface.py')
    owner = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(owner)
    finally:
        sys.dont_write_bytecode = old
    BEFORE = fingerprint(ROOT)


def tearDownModule():
    try:
        assert fingerprint(ROOT) == BEFORE, 'temporary git checkout changed during the suite'
    finally:
        HOME_TEMP.cleanup()


class Base(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.home = self.base / 'private'
        self.home.mkdir(mode=0o700)
        self.source = self.base / 'source.txt'
        self.source.write_bytes((FIXTURES / 'source.txt').read_bytes())
        self.statement = self.base / 'statement.txt'
        self.statement.write_bytes((FIXTURES / 'statement.txt').read_bytes())
        self.enterContext(mock.patch.dict(os.environ))
        os.environ.pop('SWARM_PORTFOLIO_HOME', None)
        os.environ.pop('SWARM_ACTOR_SESSION', None)
        self.enterContext(mock.patch.object(owner, 'is_terminal', return_value=False))
        for path in sorted((FIXTURES / 'facts').glob('*/*.json')):
            data = self.fixture(path.relative_to(FIXTURES))
            self.put(self.home / 'fixture' / path.relative_to(FIXTURES), data)

    def fixture(self, relative):
        return json.loads((FIXTURES / relative).read_text().replace('@source@', str(self.source)))

    def put(self, path, data, mode=0o600):
        path = Path(path)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data, sort_keys=True) + '\n')
        path.chmod(mode)
        return path

    def cli(self, *args, code=0, as_of=AS_OF, home=True):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            result = owner.main([*(['--home', str(self.home)] if home else []), '--as-of', as_of, *map(str, args)])
        self.assertEqual(result, code, (args, out.getvalue(), err.getvalue()))
        return out.getvalue().strip(), err.getvalue().strip()

    def rows(self):
        path = self.home / 'owner/ledger.jsonl'
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def question(self, cls='payment'):
        return self.fixture('questions/' + cls + '.json')

    def ask(self, q=None, **kwargs):
        path = self.put(self.base / 'question.json', q or self.question())
        return self.cli('ask', '--question', path, **kwargs)

    def config(self, data):
        self.put(self.home / 'owner/config.json', data)

    def decide(self, qid, option='approve', **kwargs):
        return self.cli('decide', '--question', qid, '--option', option, '--owner', 'Fixture Owner', '--transcribed-from', self.statement, **kwargs)

    def disposition(self, project='toy-emp'):
        out, _ = self.cli('status', '--json', '--project', project)
        return json.loads(out)['projects'][0]

    def commit_project(self, project='toy-emp'):
        self.cli('decide', '--unprompted', '--project', project, '--disposition', 'committed', '--owner', 'Fixture Owner', '--transcribed-from', self.statement)

    def triage(self):
        text, _ = self.cli('triage-input')
        path = Path(text)
        review = self.fixture('reviews/valid.json')
        review.update(review_id=path.parent.name, input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        return path, review

    def record(self, review, **kwargs):
        path = self.put(self.base / 'review.json', review)
        return self.cli('triage-record', '--review-id', review['review_id'], '--review', path, **kwargs)

    def principal(self):
        return self.fixture('principal_decision.json')


class Questions(Base):
    def test_six_classes_have_exact_memo_shape(self):
        headings = ['# Decision needed', '## Class', '## Options', '## Recommendation', '## Evidence', '## Default', '## How to answer']
        for cls in owner.verify_contracts()[1]:
            with self.subTest(cls=cls):
                qid, _ = self.ask(self.question(cls))
                row = next(r for r in self.rows() if r['id'] == qid)
                memo = Path(row['memo']['path']).read_text()
                self.assertEqual([l for l in memo.splitlines() if l.startswith('#')], headings)
                self.assertLessEqual(len(memo.splitlines()), 60)
                self.assertLessEqual(len(memo), 5000)
                self.assertEqual(Path(row['memo']['path']).stat().st_mode & 0o777, 0o600)
        self.cli('check')

    def rejected(self, mutate, reason, cls='payment'):
        q = self.question(cls)
        mutate(q)
        _, error = self.ask(q, code=3)
        self.assertEqual(error, reason)
        row = self.rows()[-1]
        self.assertEqual((row['entry_type'], row['route'], row['reason']), ('question_refused', 'principal', reason))
        self.assertEqual(row['submitted'], q)

    def test_class_missing(self):
        self.rejected(lambda q: q.pop('class'), 'class_missing')

    def test_class_not_permitted_goes_back_to_principal(self):
        self.rejected(lambda q: q.update({'class': 'estimator_choice'}), 'class_not_permitted')

    def test_decision_rule_on_record(self):
        self.rejected(lambda q: q['class_fields'].update(decision_rule='Apply the recorded rule'), 'decision_rule_on_record', 'direction_choice')

    def test_design_lock_not_searched(self):
        self.rejected(lambda q: q['class_fields'].update(rule_search=[]), 'design_lock_not_searched', 'direction_choice')

    def test_too_few_options(self):
        self.rejected(lambda q: q.update(options=q['options'][:1]), 'too_few_options')

    def test_recommendation_unknown_option(self):
        self.rejected(lambda q: q['recommendation'].update(option_id='absent'), 'recommendation_unknown_option')

    def test_recommender_role_not_principal(self):
        self.rejected(lambda q: q['recommendation']['by'].update(role='planner'), 'recommender_not_principal')

    def test_recommender_family_not_principal(self):
        self.rejected(lambda q: q['recommendation']['by'].update(family='breadth'), 'recommender_not_principal')

    def test_default_missing(self):
        self.rejected(lambda q: q.pop('default'), 'default_missing')

    def test_default_date_missing(self):
        self.rejected(lambda q: q['default'].pop('applies_on'), 'default_date_missing')

    def test_default_requires_owner(self):
        self.rejected(lambda q: q['options'][0].update(owner_action_required=True), 'default_requires_owner')

    def test_default_effect_forbidden_even_without_action(self):
        self.rejected(lambda q: q['options'][0].update(effect={'disposition': 'parked'}), 'default_requires_owner')

    def test_evidence_missing(self):
        self.rejected(lambda q: q.update(evidence=[]), 'evidence_missing')

    def test_evidence_hash_mismatch(self):
        self.rejected(lambda q: q['evidence'][0].update(sha256='0' * 64), 'evidence_hash_mismatch')

    def test_evidence_unknown_fact(self):
        self.rejected(lambda q: q.update(evidence=[{'statement': 'Unrecorded observation', 'fact_ref': 'toy-emp/fixture:absent'}]), 'evidence_unknown_fact')

    def test_memo_too_many_characters(self):
        self.rejected(lambda q: q['recommendation'].update(reason='x' * 5001), 'memo_too_long')

    def test_memo_too_many_lines(self):
        self.rejected(lambda q: q['options'][0].update(consequence='x\n' * 61), 'memo_too_long')

    def test_duplicate_open_question(self):
        self.ask()
        self.rejected(lambda q: None, 'duplicate_open_question')

    def test_fact_reference_accepted(self):
        q = self.question()
        q['evidence'] = [{'statement': 'The stage is recorded', 'fact_ref': 'toy-emp/fixture:stage'}]
        self.ask(q)

    def test_only_latest_producer_snapshot_at_or_before_time(self):
        policy, _ = owner.verify_contracts()
        facts, _ = owner.facts_at(self.home, '2026-01-10T00:00:00Z', policy)
        self.assertEqual(next(f for f in facts['toy-emp'] if f['kind'] == 'stage')['value'], 'design')
        facts, _ = owner.facts_at(self.home, AS_OF, policy)
        self.assertEqual(next(f for f in facts['toy-emp'] if f['kind'] == 'stage')['value'], 'execution')


def missing_field_test(cls, field):
    def test(self):
        self.rejected(lambda q: q['class_fields'].pop(field), 'class_fields_missing:' + field, cls)
    return test


# Each required class field is its own rejecting control.
for cls, fields in {
    'payment': ['amount', 'currency', 'payee', 'purpose'], 'external_send': ['recipient', 'channel', 'content'],
    'sign_in': ['service', 'access_needed', 'why'], 'locked_design_change': ['lock', 'change', 'consequence_for_results'],
    'direction_choice': ['rule_search', 'decision_rule'], 'release_attestation': ['release', 'owner_checks']}.items():
    for field in fields:
        setattr(Questions, 'test_missing_' + cls + '_' + field, missing_field_test(cls, field))


class PrincipalDecisions(Base):
    def submit(self, decision=None, **kwargs):
        path = self.put(self.base / 'principal.json', decision or self.principal())
        return self.cli('principal-decide', '--decision', path, **kwargs)

    def test_reasoned_decision_recorded(self):
        self.submit()
        self.assertEqual(self.rows()[-1]['entry_type'], 'principal_decision')
        self.assertNotIn('decided_by', self.rows()[-1])
        self.cli('check')

    def test_empty_reason_refused(self):
        d = self.principal(); d['reason'] = ' '
        self.assertIn('principal_reason_missing', self.submit(d, code=2)[1])

    def test_wrong_role_refused(self):
        d = self.principal(); d['by']['role'] = 'worker'
        self.assertIn('principal_family_mismatch', self.submit(d, code=2)[1])

    def test_wrong_family_refused(self):
        d = self.principal(); d['by']['family'] = 'breadth'
        self.assertIn('principal_family_mismatch', self.submit(d, code=2)[1])

    def test_effect_refused(self):
        d = self.principal(); d['effect'] = {'disposition': 'stopped'}
        self.assertIn('principal_effect_not_permitted', self.submit(d, code=2)[1])

    def test_each_owner_only_class_refused(self):
        for cls in owner.verify_contracts()[1]:
            d = self.principal(); d['involves'] = [cls]
            self.assertIn('owner_only:' + cls, self.submit(d, code=2)[1])


class OwnerDecisions(Base):
    def test_interactive_capture(self):
        qid, _ = self.ask()
        with mock.patch.object(owner, 'is_terminal', return_value=True):
            self.cli('decide', '--question', qid, '--option', 'approve', '--owner', 'Fixture Owner')
        row = self.rows()[-1]
        self.assertEqual(row['capture'], {'mode': 'interactive_terminal'})
        self.assertEqual(row['decided_by'], 'owner')

    def test_nonterminal_requires_transcription(self):
        qid, _ = self.ask()
        _, err = self.cli('decide', '--question', qid, '--option', 'approve', '--owner', 'Fixture Owner', code=2)
        self.assertEqual(err, 'owner_decision_capture_missing')

    def test_actor_session_requires_transcription_even_in_terminal(self):
        qid, _ = self.ask()
        with mock.patch.object(owner, 'is_terminal', return_value=True), mock.patch.dict(os.environ, {'SWARM_ACTOR_SESSION': ''}):
            _, err = self.cli('decide', '--question', qid, '--option', 'approve', '--owner', 'Fixture Owner', code=2)
        self.assertEqual(err, 'owner_decision_capture_missing')

    def test_transcription_copied_with_hash(self):
        qid, _ = self.ask()
        self.decide(qid)
        capture = self.rows()[-1]['capture']
        self.assertEqual(capture['mode'], 'transcribed')
        self.assertEqual(Path(capture['statement']['path']).read_bytes(), self.statement.read_bytes())
        self.assertTrue(Path(capture['statement']['path']).is_relative_to(self.home / 'owner/statements'))
        self.assertEqual(capture['statement']['sha256'], hashlib.sha256(self.statement.read_bytes()).hexdigest())
        self.cli('check')

    def test_unknown_question(self):
        self.assertEqual(self.decide('question-absent', code=2)[1], 'question_unknown')

    def test_unknown_option(self):
        qid, _ = self.ask()
        self.assertEqual(self.decide(qid, 'absent', code=2)[1], 'option_unknown')

    def test_owner_name_mismatch(self):
        qid, _ = self.ask()
        self.config({'owner_name': 'Named Owner'})
        self.assertEqual(self.decide(qid, code=2)[1], 'owner_name_mismatch')

    def test_unprompted_disposition(self):
        self.commit_project()
        self.assertEqual(self.disposition()['disposition'], 'committed')
        self.assertTrue(self.rows()[-1]['unprompted'])
        self.cli('check')


class Triage(Base):
    def test_input_complete_across_modes_and_stale(self):
        path, _ = self.triage()
        data = json.loads(path.read_text())
        kinds = owner.verify_contracts()[0]['triage_required_kinds']
        self.assertEqual(len(data['projects']), 3)
        categories = set()
        for project in data['projects']:
            facts = project['facts']
            self.assertTrue(set(kinds) <= {f['kind'] for f in facts})
            categories.add(next(f['value'] for f in facts if f['kind'] == 'category'))
        self.assertEqual(categories, {'empirical', 'modeling', 'hybrid'})
        mix = next(p for p in data['projects'] if p['project_id'] == 'toy-mix')
        self.assertTrue(all(f['stale'] for f in mix['facts']))
        mod = next(p for p in data['projects'] if p['project_id'] == 'toy-mod')
        self.assertEqual(next(f for f in mod['facts'] if f['kind'] == 'collisions')['reason'], 'no_fact_recorded')
        self.assertIn((owner.CONTRACTS / 'TRIAGE_INSTRUCTIONS.md').read_text(), path.with_name('prompt.md').read_text())

    def test_recommendation_is_not_a_decision_and_sweep_never_acts(self):
        self.commit_project()
        _, review = self.triage()
        self.record(review)
        self.assertEqual(self.disposition()['disposition'], 'committed')
        waiting = self.disposition()['open_owner_questions']
        self.assertEqual(len(waiting), 1)
        qid = waiting[0]
        row = next(r for r in self.rows() if r['id'] == qid)
        self.assertEqual(row['question']['default']['applies_on'], '2026-02-04')
        self.cli('sweep', as_of='2026-02-03T23:59:59Z')
        self.assertFalse(any(r['entry_type'] == 'default_applied' for r in self.rows()))
        self.cli('sweep', as_of='2026-02-04T00:00:00Z')
        count = len(self.rows())
        self.cli('sweep', as_of='2026-02-04T00:00:00Z')
        self.assertEqual(len(self.rows()), count)
        later, _ = self.cli('status', '--json', as_of='2026-02-04T00:00:00Z')
        self.assertEqual(next(p for p in json.loads(later)['projects'] if p['project_id'] == 'toy-emp')['disposition'], 'committed')
        self.decide(qid, 'adopt', as_of='2026-02-05T00:00:00Z')
        self.assertTrue(self.rows()[-1]['default_was_applied'])
        status, _ = self.cli('status', '--json', as_of='2026-02-05T00:00:00Z')
        self.assertEqual(next(p for p in json.loads(status)['projects'] if p['project_id'] == 'toy-emp')['disposition'], 'parked')
        self.cli('check')

    def reject_review(self, mutation, reason):
        _, review = self.triage()
        mutation(review)
        self.assertIn(reason, self.record(review, code=2)[1])
        self.assertFalse(any(r['entry_type'] == 'triage_review' for r in self.rows()))

    def test_wrong_input_hash(self):
        self.reject_review(lambda r: r.update(input_sha256='0' * 64), 'input_sha256_mismatch')

    def test_wrong_reviewer_role(self):
        self.reject_review(lambda r: r['reviewer'].update(role='planner'), 'reviewer_not_principal')

    def test_wrong_reviewer_family(self):
        self.reject_review(lambda r: r['reviewer'].update(family='breadth'), 'reviewer_not_principal')

    def test_missing_project(self):
        self.reject_review(lambda r: r['projects'].pop(), 'project_set_mismatch')

    def test_duplicate_project(self):
        self.reject_review(lambda r: r['projects'].append(copy.deepcopy(r['projects'][0])), 'duplicate_project')

    def test_bad_ranks(self):
        self.reject_review(lambda r: r['projects'][1].update(rank=1), 'ranks_invalid')

    def test_unknown_fact_in_reason(self):
        self.reject_review(lambda r: r['projects'][0]['reasons'][0].update(evidence=['toy-emp/fixture:absent']), 'review_unknown_fact')

    def test_unknown_fact_in_expected_value(self):
        self.reject_review(lambda r: r['projects'][0]['expected_value'].update(basis=['toy-emp/fixture:absent']), 'review_unknown_fact')

    def test_reason_without_evidence(self):
        self.reject_review(lambda r: r['projects'][0]['reasons'][0].update(evidence=[]), 'reason_evidence_missing')

    def test_park_with_only_stale_evidence(self):
        self.reject_review(lambda r: r['projects'][2].update(recommendation='park'), 'park_stop_without_current_recorded_fact')

    def test_stop_with_only_unknown_evidence(self):
        def mutate(r):
            r['projects'][1].update(recommendation='stop', reasons=[{'text': 'Missing verification', 'evidence': ['toy-mod/fixture:verification_status']}])
        self.reject_review(mutate, 'park_stop_without_current_recorded_fact')

    def test_unrecorded_considerations(self):
        self.reject_review(lambda r: r.update(unrecorded_considerations=self.fixture('reviews/unrecorded.json')['unrecorded_considerations']), 'unrecorded_considerations_not_empty')

    def test_program_rule_routes_without_question(self):
        _, valid = self.triage()
        review = self.fixture('reviews/program_rule.json')
        review.update(review_id=valid['review_id'], input_sha256=valid['input_sha256'])
        self.record(review)
        row = next(r for r in self.rows() if r['entry_type'] == 'triage_review')
        self.assertEqual(row['review_origin'], 'supplied_file')
        self.assertEqual(row['routed_to_program_rule'][0]['project_id'], 'toy-emp')
        self.assertFalse(self.disposition()['open_owner_questions'])
        self.assertNotIn('decision', row)
        self.assertNotIn('decided_by', row)
        self.cli('check')

    def test_invocation_record_is_copied_and_labelled(self):
        _, review = self.triage()
        invocation = self.put(self.base / 'invocation.json', {'role': 'principal', 'family': 'fable'})
        path = self.put(self.base / 'review.json', review)
        self.cli('triage-record', '--review-id', review['review_id'], '--review', path, '--invocation-record', invocation)
        row = next(r for r in self.rows() if r['entry_type'] == 'triage_review')
        self.assertEqual(row['review_origin'], 'journaled_invocation')
        self.assertEqual(Path(row['invocation_record']['path']).read_bytes(), invocation.read_bytes())
        self.cli('check')

    def test_invalid_snapshots_are_visible(self):
        path = self.put(self.home / 'other/facts/toy-emp/20260121T000000Z.json', {'wrong': 'shape'})
        out, _ = self.cli('status', '--json')
        self.assertEqual(json.loads(out)['invalid_snapshots'][0]['path'], str(path))
        input_path, _ = self.triage()
        self.assertEqual(json.loads(input_path.read_text())['invalid_snapshots'][0]['path'], str(path))
        out, _ = self.cli('brief', '--from', '2026-01-01', '--to', '2026-01-21')
        self.assertIn(str(path), Path(out).read_text())


class BriefAndStatus(Base):
    def test_record_only_brief_repeatable_with_resolvable_sources(self):
        self.commit_project()
        qid, _ = self.ask()
        self.decide(qid)
        decision = self.put(self.base / 'principal.json', self.principal())
        self.cli('principal-decide', '--decision', decision)
        _, review = self.triage()
        self.record(review)
        text, _ = self.cli('brief', '--from', '2026-01-01', '--to', '2026-01-21')
        path = Path(text)
        markdown, raw = path.read_bytes(), path.with_suffix('.json').read_bytes()
        data = json.loads(raw)
        for pid in ('toy-emp', 'toy-mod', 'toy-mix'):
            self.assertIn(pid, markdown.decode())
        for key in ('waiting', 'principal_decisions', 'owner_decisions', 'latest_triage'):
            self.assertTrue(data[key], key)
        self.assertIn('changed:', markdown.decode())
        self.assertIn('not recorded', markdown.decode())
        self.assertIn('recommendation park', markdown.decode())
        self.assertIn('supplied_file', markdown.decode())
        self.assertTrue(any(p['changed'] for p in data['projects']))
        by_hash = {r['sha256']: r for r in self.rows()}
        count = 0
        def resolve(source):
            nonlocal count
            count += 1
            if 'ledger_sha256' in source:
                self.assertIn(source['ledger_sha256'], by_hash)
            else:
                target = Path(source['path'])
                self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), source['sha256'])
                if source.get('fact_id'):
                    self.assertIn(source['fact_id'], {f['id'] for f in json.loads(target.read_text())['facts']})
        def walk(value):
            if isinstance(value, dict):
                if 'source' in value:
                    resolve(value['source'])
                for k, v in value.items():
                    if k.endswith('_source') and v:
                        resolve(v)
                    elif isinstance(v, (dict, list)):
                        walk(v)
            elif isinstance(value, list):
                for child in value:
                    walk(child)
        walk(data)
        self.assertGreater(count, 20)
        for group in ('waiting', 'principal_decisions', 'owner_decisions', 'latest_triage', 'projects'):
            self.assertTrue(all('source' in item for item in data[group]))
        again, _ = self.cli('brief', '--from', '2026-01-01', '--to', '2026-01-21')
        self.assertEqual(again, str(path))
        self.assertEqual(markdown, path.read_bytes())
        self.assertEqual(raw, path.with_suffix('.json').read_bytes())
        self.cli('check')

    def test_status_one_row_each_unknown_not_zero_or_passing(self):
        text, _ = self.cli('status', '--json')
        data = json.loads(text)
        self.assertEqual(len(data['projects']), 3)
        row = next(p for p in data['projects'] if p['project_id'] == 'toy-mod')
        self.assertEqual(row['verification'], ['not recorded'])
        self.assertEqual(row['collisions'], 'not recorded')
        text, _ = self.cli('status', '--project', 'toy-mod')
        self.assertIn('not recorded', text)
        self.assertEqual(len(text.splitlines()), 2)

    def test_period_filters_entries(self):
        self.commit_project()
        path, _ = self.cli('brief', '--from', '2026-01-01', '--to', '2026-01-10')
        data = json.loads(Path(path).with_suffix('.json').read_text())
        self.assertFalse(data['owner_decisions'])
        self.assertEqual(data['projects'][0]['disposition'], 'unrecorded')


class Sinks(Base):
    def test_default_outbox_and_pointer_has_no_free_text(self):
        qid, _ = self.ask()
        outbox = [json.loads(l) for l in (self.home / 'owner/outbox.jsonl').read_text().splitlines()]
        self.assertEqual(len(outbox), 1)
        self.assertEqual(set(outbox[0]), {'notification_id', 'about_kind', 'about_id', 'class', 'project_id', 'default_date', 'local_path'})
        self.assertNotIn('Approve', json.dumps(outbox[0]))
        self.assertEqual(self.rows()[-1]['result'], 'written:file')
        self.cli('notify', '--about', 'question:' + qid)
        self.assertEqual(len((self.home / 'owner/outbox.jsonl').read_text().splitlines()), 2)
        self.cli('check')

    def test_command_receives_json_standard_input_without_shell(self):
        destination = self.base / 'received.json'
        script = self.put(self.base / 'sink.py', 'import pathlib,sys\npathlib.Path(sys.argv[1]).write_text(sys.stdin.read())\n')
        self.config({'sink': {'type': 'command', 'argv': [sys.executable, str(script), str(destination)]}, 'payload': 'full'})
        qid, _ = self.ask()
        data = json.loads(destination.read_text())
        self.assertEqual(data['about_id'], qid)
        self.assertEqual(data['decision_needed'], self.question()['decision_needed'])
        self.assertEqual(self.rows()[-1]['result'], 'command_exit_0')
        self.cli('check')

    def test_failure_is_recorded_and_ask_succeeds(self):
        self.config({'sink': {'type': 'command', 'argv': [sys.executable, '-c', 'raise SystemExit(7)']}})
        self.ask()
        self.assertEqual(self.rows()[-1]['result'], 'failed:command_exit_7')
        # Keep the brief's own notification successful for byte-repeatability.
        self.config({'sink': {'type': 'file'}})
        path, _ = self.cli('brief', '--from', '2026-01-01', '--to', '2026-01-21')
        self.assertIn('failed:command_exit_7', Path(path).read_text())

    def test_timeout_is_failure(self):
        self.config({'sink': {'type': 'command', 'argv': [sys.executable]}})
        with mock.patch.object(owner.subprocess, 'run', side_effect=subprocess.TimeoutExpired('command', 10)):
            self.ask()
        self.assertEqual(self.rows()[-1]['result'], 'failed:timeout')

    def test_missing_command_is_failure(self):
        self.config({'sink': {'type': 'command', 'argv': ['/missing-synthetic-command']}})
        qid, _ = self.ask()
        self.assertEqual(self.rows()[0]['id'], qid)
        self.assertEqual(self.rows()[-1]['result'], 'failed:FileNotFoundError')
        self.decide(qid)
        self.cli('sweep')
        self.cli('status')
        self.cli('check')

    def test_webhook_refused(self):
        self.config({'sink': {'type': 'webhook'}})
        self.assertEqual(self.ask(code=2)[1], 'sink_type_not_permitted')
        self.assertFalse(self.rows())

    def test_module_has_no_network_import(self):
        tree = ast.parse((ROOT / 'scripts/owner_interface.py').read_text())
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(n.name.split('.')[0] for n in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add(node.module.split('.')[0])
        self.assertFalse(imports & {'socket', 'ssl', 'http', 'urllib', 'requests', 'smtplib', 'ftplib', 'asyncio', 'httpx'})
        self.assertTrue(imports <= {'__future__', 'argparse', 'contextlib', 'datetime', 'fcntl', 'hashlib', 'json', 'os', 'pathlib', 're', 'subprocess', 'sys', 'unicodedata'})


class Integrity(Base):
    def test_check_detects_memo_change_by_entry(self):
        qid, _ = self.ask()
        self.cli('check')
        memo = next(r['memo']['path'] for r in self.rows() if r['id'] == qid)
        Path(memo).write_text('altered\n')
        error = self.cli('check', code=2)[1]
        self.assertIn(qid, error)
        self.assertIn('memo_hash_mismatch', error)

    def test_check_detects_ledger_change_by_entry(self):
        qid, _ = self.ask()
        path = self.home / 'owner/ledger.jsonl'
        rows = self.rows()
        rows[0]['question']['decision_needed'] = 'Altered decision?'
        path.write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows))
        error = self.cli('check', code=2)[1]
        self.assertIn(qid, error)
        self.assertIn('entry_hash_mismatch', error)

    def test_check_detects_handwritten_owner_without_capture(self):
        qid, _ = self.ask()
        rows = self.rows()
        row = dict(schema_version='research_swarm.owner_ledger.v1', entry_type='owner_decision',
                   id='handwritten-owner', as_of=AS_OF, previous_sha256=rows[-1]['sha256'],
                   question_id=qid, option_id='approve', owner='Fixture Owner', project_id='toy-emp',
                   decided_by='owner', default_was_applied=False)
        row['sha256'] = owner.entry_hash(row)
        with (self.home / 'owner/ledger.jsonl').open('a') as stream:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
        error = self.cli('check', code=2)[1]
        self.assertIn('handwritten-owner', error)
        self.assertIn('owner_decision_capture_missing', error)

    def test_unique_ledger_ids(self):
        self.ask()
        self.commit_project()
        self.cli('check')
        rows = self.rows()
        self.assertEqual(len({r['id'] for r in rows}), len(rows))

    def test_schema_structurally_separates_decision_and_recommendation(self):
        _, review = self.triage()
        self.record(review)
        self.commit_project()
        schema = json.loads((ROOT / 'contracts/schemas/owner_ledger_v1.json').read_text())
        for row in self.rows():
            owner.schema_validate(row, schema)
            if row['entry_type'] != 'owner_decision':
                changed = dict(row, decided_by='owner')
                with self.assertRaises(owner.Refusal):
                    owner.schema_validate(changed, schema)
            if row['entry_type'] == 'triage_review':
                with self.assertRaises(owner.Refusal):
                    owner.schema_validate(dict(row, decision='park'), schema)

    def test_all_store_modes_and_writes_stay_under_owner(self):
        self.ask()
        self.commit_project()
        _, review = self.triage()
        self.record(review)
        self.cli('brief', '--from', '2026-01-01', '--to', '2026-01-21')
        for path in (self.home / 'owner').rglob('*'):
            self.assertEqual(path.stat().st_mode & 0o777, 0o700 if path.is_dir() else 0o600)
        self.assertEqual({p.name for p in self.home.iterdir()}, {'fixture', 'owner'})
        self.cli('check')

    def test_store_symlink_refused_without_modifying_target(self):
        target = self.base / 'outside'
        target.mkdir(mode=0o700)
        (self.home / 'owner').symlink_to(target, target_is_directory=True)
        self.assertEqual(self.ask(code=2)[1], 'private_store_symlink')
        self.assertEqual(list(target.iterdir()), [])


class HomeAndManifest(Base):
    def test_home_unset(self):
        self.assertEqual(self.cli('status', home=False, code=2)[1], 'portfolio_home_not_configured')

    def test_home_environment(self):
        os.environ['SWARM_PORTFOLIO_HOME'] = str(self.home)
        self.cli('status', home=False)

    def test_home_missing_not_created(self):
        missing = self.base / 'does-not-exist'
        self.assertEqual(self.cli('--home', missing, 'status', home=False, code=2)[1], 'portfolio_home_missing')
        self.assertFalse(missing.exists())

    def test_git_parent_and_git_file_and_symlink_resolved(self):
        checkout = self.base / 'synthetic-checkout'
        checkout.mkdir(mode=0o700)
        self.put(checkout / '.git', 'gitdir: synthetic\n')
        private = checkout / 'nested'
        private.mkdir(mode=0o700)
        link = self.base / 'alias'
        link.symlink_to(private, target_is_directory=True)
        for path in (checkout, private, link):
            self.assertEqual(self.cli('--home', path, 'status', home=False, code=2)[1], 'portfolio_home_in_git_worktree')

    def test_home_group_or_other_permissions(self):
        for mode in (0o750, 0o701, 0o777):
            self.home.chmod(mode)
            self.assertEqual(self.cli('status', code=2)[1], 'portfolio_home_permissions')
        self.home.chmod(0o700)

    def test_manifest_change_refuses_every_command(self):
        copied = self.base / 'contracts'
        shutil.copytree(ROOT / 'contracts/owner', copied)
        commands = ('ask', 'principal-decide', 'decide', 'sweep', 'triage-input', 'triage-record', 'brief', 'status', 'notify', 'check')
        for name in ('question_classes.json', 'policy.json', 'MEMO_TEMPLATE.md', 'TRIAGE_INSTRUCTIONS.md'):
            path = copied / name
            original = path.read_bytes()
            path.write_bytes(original + b'\n')
            with mock.patch.object(owner, 'CONTRACTS', copied):
                for command in commands:
                    with self.subTest(file=name, command=command):
                        self.assertEqual(self.cli(command, code=2)[1], 'manifest_mismatch:' + name)
            path.write_bytes(original)


class AdditionalControls(Base):
    def test_backdated_sweep_cannot_repeat_a_recorded_default(self):
        self.ask()
        self.cli('sweep', as_of='2026-02-06T00:00:00Z')
        self.cli('sweep', as_of='2026-02-04T00:00:00Z')
        self.assertEqual(len([r for r in self.rows() if r['entry_type'] == 'default_applied']), 1)

    def test_malformed_ledger_json_and_nonobject_report_line(self):
        self.ask()
        path = self.home / 'owner/ledger.jsonl'
        with path.open('a') as stream:
            stream.write('not json\n[]\n')
        error = self.cli('check', code=2)[1]
        self.assertIn('line:3', error)
        self.assertIn('line:4:ledger_entry_not_object', error)

    def test_principal_can_record_no_alternatives_or_evidence(self):
        decision = self.principal()
        decision.update(alternatives=[], evidence=[])
        path = self.put(self.base / 'principal.json', decision)
        self.cli('principal-decide', '--decision', path)
        self.cli('check')

    def test_unknown_class_fields_are_not_accepted(self):
        q = self.question('sign_in')
        q['class_fields']['extra'] = 'unrecognized field'
        self.assertEqual(self.ask(q, code=3)[1], 'class_fields_invalid:unexpected_field')

    def test_one_producer_does_not_replace_another(self):
        data = self.fixture('facts/toy-emp/20260120T000000Z.json')
        data['producer'] = 'second'
        data['facts'] = [{'id': 'second:stage', 'kind': 'stage', 'status': 'recorded', 'value': 'design', 'sources': []}]
        self.put(self.home / 'second/facts/toy-emp/20260120T000000Z.json', data)
        text, _ = self.cli('status', '--json', '--project', 'toy-emp')
        self.assertEqual(json.loads(text)['projects'][0]['stage'], ['execution', 'design'])


class ReviewRegressions(Base):
    def rewrite_ledger(self, rows):
        previous = None
        for row in rows:
            row['previous_sha256'] = previous
            row['sha256'] = owner.entry_hash(row)
            previous = row['sha256']
        self.put(self.home / 'owner/ledger.jsonl', ''.join(json.dumps(r) + '\n' for r in rows))

    def test_01_payment_cannot_carry_disposition_effect(self):
        q = self.question()
        q['options'][1]['effect'] = {'disposition': 'stopped'}
        self.assertEqual(self.ask(q, code=3)[1], 'effect_not_permitted')

    def test_01_portfolio_direction_cannot_carry_disposition_effect(self):
        q = self.question('direction_choice')
        q['project_id'] = None
        q['options'][1]['effect'] = {'disposition': 'stopped'}
        self.assertEqual(self.ask(q, code=3)[1], 'effect_not_permitted')

    def test_01_options_visible_in_memo_full_notification_and_waiting_list(self):
        self.config({'payload': 'full'})
        q = self.question('direction_choice')
        q['options'][1]['effect'] = {'disposition': 'stopped'}
        qid, _ = self.ask(q)
        row = next(r for r in self.rows() if r['id'] == qid)
        path, _ = self.cli('brief', '--from', '2026-01-01', '--to', '2026-01-21')
        payload = json.loads((self.home / 'owner/outbox.jsonl').read_text().splitlines()[0])
        for text in (Path(row['memo']['path']).read_text(), Path(path).read_text(), '\n'.join(payload['options'])):
            for expected in ("Effect on the project: stopped", "No effect on the project's disposition",
                             'Owner action required: yes', 'Owner action required: no', q['options'][1]['consequence']):
                self.assertIn(expected, text)
        self.cli('decide', '--question', qid, '--option', 'approve', '--owner', 'Fixture Owner',
                 '--transcribed-from', self.statement, '--note', 'Choose the effect shown in the memo')
        decision = self.rows()[-1]
        memo = Path(row['memo']['path']).read_text()
        self.assertEqual(decision['memo_sha256'], row['memo']['sha256'])
        # Every recorded field is disclosed in the memo, including provenance;
        # all question-derived decision values must also be literally visible.
        for field in decision:
            self.assertIn(field, memo, field)
        for value in (decision['question_id'], decision['project_id'], decision['option_id'], decision['effect']['disposition']):
            self.assertIn(value, memo)
        self.cli('check')

    def test_01_rehashed_changed_options_cannot_be_decided(self):
        qid, _ = self.ask(self.question('direction_choice'))
        rows = self.rows()
        rows[0]['question']['options'][1]['effect'] = {'disposition': 'stopped'}
        self.rewrite_ledger(rows)
        self.assertEqual(self.decide(qid, code=2)[1], 'memo_changed_since_asked')
        self.assertEqual(len(self.rows()), len(rows))
        self.assertFalse((self.home / 'owner/statements').exists())

    def portfolio_lock(self):
        root = self.base / 'registered-project'
        lock = self.put(root / 'design/lock.json', {'approved': True})
        registration = {'schema_version': 'research_swarm.portfolio_registry.v1', 'event': 'registered',
                        'as_of': AS_OF, 'project_id': 'toy-emp', 'path': str(root), 'category': 'empirical',
                        'category_source': 'asserted', 'pack_interface': None, 'registered_by': None}
        self.put(self.home / 'portfolio/registry.jsonl', json.dumps(registration) + '\n')
        # Exact producer/source shape written by portfolio.py, including relative path.
        facts = {'schema_version': 'research_swarm.portfolio_facts.v1', 'project_id': 'toy-emp',
                 'producer': 'portfolio', 'as_of': AS_OF, 'facts': [
                     {'id': 'portfolio:design_lock', 'kind': 'design_lock', 'status': 'recorded',
                      'value': {'present': True}, 'sources': [{'path': 'design/lock.json',
                      'sha256': hashlib.sha256(lock.read_bytes()).hexdigest()}]}]}
        self.put(self.home / 'portfolio/facts/toy-emp/20260121T000000Z.json', facts)
        return root, lock

    def test_02_portfolio_relative_lock_verifies_outside_project(self):
        root, lock = self.portfolio_lock()
        # Replace the original fixture lock too, so all locks share the real source shape.
        for path in (self.home / 'fixture/facts/toy-emp').glob('*.json'):
            data = json.loads(path.read_text())
            data['facts'] = [f for f in data['facts'] if f['kind'] != 'design_lock']
            self.put(path, data)
        _, review = self.triage()
        elsewhere = self.base / 'elsewhere'
        elsewhere.mkdir()
        previous = Path.cwd()
        try:
            os.chdir(elsewhere)
            self.record(review)
        finally:
            os.chdir(previous)
        q = next(r for r in self.rows() if r['entry_type'] == 'question' and r['question']['project_id'] == 'toy-emp')
        source = next(s for s in q['question']['class_fields']['rule_search'] if s['sha256'] == hashlib.sha256(lock.read_bytes()).hexdigest())
        self.assertEqual(Path(source['path']), root / 'design/lock.json')
        self.assertFalse(any(r['entry_type'] == 'question_refused' for r in self.rows()))
        self.cli('check')

    def test_01b_consequence_too_long_for_its_question_refused_before_recording(self):
        _, review = self.triage()
        review['projects'][0]['what_would_change_it'] = 'x' * 241
        before = self.rows()
        _, err = self.record(review, code=2)
        self.assertIn('review_invalid:what_would_change_it_too_long', err)
        self.assertEqual(self.rows(), before)
        review['projects'][0]['what_would_change_it'] = 'x' * 240
        self.record(review)
        self.assertFalse(any(r['entry_type'] == 'question_refused' for r in self.rows()))

    def test_02_generated_refusal_reported_recorded_and_briefed(self):
        _, review = self.triage()
        review['projects'][0]['expected_value']['summary'] = 'x' * 5001
        out, err = self.record(review, code=3)
        refused = next(r for r in self.rows() if r['entry_type'] == 'question_refused')
        self.assertIn(refused['id'], err)
        self.assertIn('toy-emp', err)
        self.assertIn('memo_too_long', err)
        self.assertIn('triage-review-', out)
        # Other projects are still processed after a generated refusal.
        self.assertTrue(any(r['entry_type'] == 'question' for r in self.rows()))
        path, _ = self.cli('brief', '--from', '2026-01-01', '--to', '2026-01-21')
        text = Path(path).read_text()
        self.assertIn('## Refused questions', text)
        self.assertIn(refused['id'], text)
        self.assertIn('memo_too_long', text)
        twin = json.loads(Path(path).with_suffix('.json').read_text())
        self.assertEqual(twin['refused_questions'][0]['source']['ledger_sha256'], refused['sha256'])

    def test_02_changed_registered_lock_cannot_use_matching_cwd_copy(self):
        _, lock = self.portfolio_lock()
        original = lock.read_bytes()
        _, review = self.triage()
        lock.write_text('{"changed": true}\n')
        elsewhere = self.base / 'elsewhere'
        self.put(elsewhere / 'design/lock.json', original.decode())
        previous = Path.cwd()
        try:
            os.chdir(elsewhere)
            _, err = self.record(review, code=3)
        finally:
            os.chdir(previous)
        self.assertIn('toy-emp | evidence_hash_mismatch', err)
        self.assertTrue(any(r['entry_type'] == 'question_refused' and r['reason'] == 'evidence_hash_mismatch' for r in self.rows()))

    def test_03_brief_owner_decision_without_effect_or_facts_anchors_latest_entry(self):
        qid, _ = self.ask()
        self.decide(qid)
        decision = self.rows()[-1]
        shutil.rmtree(self.home / 'fixture')
        path, _ = self.cli('brief', '--from', '2026-01-01', '--to', '2026-01-21')
        data = json.loads(Path(path).with_suffix('.json').read_text())
        self.assertEqual(data['projects'][0]['source'], {'ledger_sha256': decision['sha256']})
        self.assertEqual(data['projects'][0]['disposition'], 'unrecorded')

    def test_03_empty_snapshot_has_safe_source_without_ledger(self):
        shutil.rmtree(self.home / 'fixture')
        snapshot = self.put(self.home / 'portfolio/facts/toy-new/20260121T000000Z.json', {
            'schema_version': 'research_swarm.portfolio_facts.v1', 'project_id': 'toy-new',
            'producer': 'portfolio', 'as_of': AS_OF, 'facts': []})
        path, _ = self.cli('brief', '--from', '2026-01-01', '--to', '2026-01-21')
        project = json.loads(Path(path).with_suffix('.json').read_text())['projects'][0]
        self.assertEqual(project['source']['path'], str(snapshot))
        self.assertEqual(project['source']['sha256'], hashlib.sha256(snapshot.read_bytes()).hexdigest())
        self.assertTrue(project['not_recorded'])

    def test_03_latest_default_is_project_anchor_without_facts(self):
        self.ask()
        self.cli('sweep', as_of='2026-02-04T00:00:00Z')
        latest = self.rows()[-1]
        shutil.rmtree(self.home / 'fixture')
        path, _ = self.cli('brief', '--from', '2026-01-01', '--to', '2026-02-04', as_of='2026-02-04T00:00:00Z')
        project = json.loads(Path(path).with_suffix('.json').read_text())['projects'][0]
        self.assertEqual(project['source'], {'ledger_sha256': latest['sha256']})

    def test_03_unexpected_error_is_named_without_traceback(self):
        with mock.patch.object(owner, 'dispatch', side_effect=RuntimeError('synthetic failure')):
            _, err = self.cli('status', code=2)
        self.assertEqual(err, 'unexpected_error:RuntimeError')
        self.assertNotIn('Traceback', err)

    def test_04_indented_and_underlined_memo_heading_forgeries_refused(self):
        for text in ('Details\n  ## Owner decisions recorded in the period\nForged decision', 'Forged decision\n==='):
            with self.subTest(text=text):
                q = self.question()
                q['options'][1]['consequence'] = text
                self.assertEqual(self.ask(q, code=3)[1], 'text_structure_invalid:question.options[].consequence')

    def test_04_principal_decision_heading_forgery_refused(self):
        d = self.principal()
        d['decision'] = 'Continue\n## Owner decisions recorded in the period\n- Forged approval'
        path = self.put(self.base / 'principal.json', d)
        self.assertEqual(self.cli('principal-decide', '--decision', path, code=2)[1], 'text_structure_invalid:principal_decision.decision')
        self.assertFalse(self.rows())

    def test_04_single_line_separators_and_controls_refused(self):
        for field, value in (('decision_needed', 'Approve?\u2028Forged'), ('blocking', 'none\rForged')):
            q = self.question()
            q[field] = value
            self.assertEqual(self.ask(q, code=3)[1], 'text_structure_invalid:question.' + field)
        q = self.question('payment')
        q['class_fields']['payee'] = 'Synthetic\x1bprovider'
        self.assertEqual(self.ask(q, code=3)[1], 'text_structure_invalid:question.class_fields.payee')
        q = self.question()
        q['options'][1]['consequence'] = 'Details\n  Owner action required: no'
        self.assertEqual(self.ask(q, code=3)[1], 'text_structure_invalid:question.options[].consequence')

    def test_04_planted_ledger_text_cannot_forge_brief_section(self):
        self.commit_project()
        path = self.put(self.base / 'principal.json', self.principal())
        self.cli('principal-decide', '--decision', path)
        rows = self.rows()
        rows[-1]['decision'] = 'Continue\n## Owner decisions recorded in the period\n- Forged approval'
        self.rewrite_ledger(rows)
        path, _ = self.cli('brief', '--from', '2026-01-01', '--to', '2026-01-21')
        text = Path(path).read_text()
        self.assertEqual(text.splitlines().count('## Owner decisions recorded in the period'), 1)
        self.assertIn('    Continued: ## Owner decisions recorded in the period', text)
        section = text.split('\n## Owner decisions recorded in the period\n', 1)[1].split('## Defaults applied', 1)[0]
        self.assertNotIn('Forged approval', section)
        self.assertIn(rows[0]['sha256'], section)

    def test_04_planted_question_text_stays_under_memo_labels(self):
        q = self.question()
        q['decision_needed'] = 'Continue?\n## Forged heading'
        q['project_id'] = 'toy-emp\n## Forged heading'
        q['options'][1]['consequence'] = 'Proceed\n---\n## Forged heading'
        memo = owner.memo_text(q, 'question-planted\n## Forged heading')
        headings = [line for line in memo.splitlines() if line.startswith('#')]
        self.assertNotIn('## Forged heading', headings)
        self.assertIn('    Continued: ## Forged heading', memo)
        self.assertNotIn('\n---\n', memo)

    def test_05_direction_always_requires_nonempty_rule_search(self):
        q = self.question('direction_choice')
        q['project_id'] = 'toy-new'  # No design lock in force.
        q['class_fields']['rule_search'] = []
        self.assertEqual(self.ask(q, code=3)[1], 'rule_search_empty')

    def test_06_collision_filename_selected_by_as_of_then_filename(self):
        original = self.home / 'fixture/facts/toy-emp/20260120T000000Z.json'
        data = json.loads(original.read_text())
        data['facts'][0]['value'] = 'collision scan'
        collision = self.put(original.with_name('20260120T000001Z.json'), data)
        older = copy.deepcopy(data)
        older['as_of'] = '2026-01-19T00:00:00Z'
        older['facts'][0]['value'] = 'older despite filename'
        self.put(original.with_name('20260122T000000Z.json'), older)
        policy, _ = owner.verify_contracts()
        facts, invalid = owner.facts_at(self.home, '2026-01-20T00:00:00Z', policy)
        fact = next(f for f in facts['toy-emp'] if f['kind'] == 'stage')
        self.assertEqual(invalid, [])
        self.assertEqual(fact['value'], 'collision scan')
        self.assertEqual(fact['snapshot']['path'], str(collision))
        # Filename is the tie-breaker even if the producer appears in another module.
        data['facts'][0]['value'] = 'later filename'
        latest = self.put(self.home / 'aaa/facts/toy-emp/20260120T000002Z.json', data)
        facts, invalid = owner.facts_at(self.home, '2026-01-20T00:00:00Z', policy)
        fact = next(f for f in facts['toy-emp'] if f['kind'] == 'stage')
        self.assertEqual(fact['snapshot']['path'], str(latest))
        self.assertEqual(fact['value'], 'later filename')
        self.assertEqual(invalid, [])
        self.put(original.with_name('not-a-timestamp.json'), data)
        self.assertTrue(owner.facts_at(self.home, AS_OF, policy)[1])

    def test_07_sink_executable_must_be_absolute(self):
        for argv0 in ('python3.11', 'relative/program'):
            with self.subTest(argv0=argv0), mock.patch.object(owner.subprocess, 'run') as run:
                self.config({'sink': {'type': 'command', 'argv': [argv0]}})
                self.assertEqual(self.ask(code=2)[1], 'sink_argv_invalid')
                run.assert_not_called()
        self.assertFalse(self.rows())

    def test_08_other_projects_current_fact_cannot_support_park_or_stop(self):
        for recommendation in ('park', 'stop'):
            _, review = self.triage()
            project = next(p for p in review['projects'] if p['project_id'] == 'toy-mix')
            project['recommendation'] = recommendation
            project['reasons'] = [{'text': 'Another project is current', 'evidence': ['toy-emp/fixture:stage']}]
            self.assertEqual(self.record(review, code=2)[1], 'park_stop_without_current_recorded_fact')

    def test_09_malformed_question_lists_failure_and_preserves_prior_errors(self):
        qid, _ = self.ask()
        rows = self.rows()
        rows[0]['question'] = 'hand-altered question'
        # Preserve the bad hash as a separate, already-collected failure.
        self.put(self.home / 'owner/ledger.jsonl', ''.join(json.dumps(r) + '\n' for r in rows))
        _, err = self.cli('check', code=2)
        self.assertIn(qid, err)
        self.assertIn('question_not_object', err)
        self.assertIn('oneOf', err)
        self.assertNotIn('Traceback', err)


class DeltaRegressions(Base):
    portfolio_lock = ReviewRegressions.portfolio_lock
    rewrite_ledger = ReviewRegressions.rewrite_ledger

    def test_effect_forgeries_and_padding_refused_at_intake(self):
        phrase = "No effect on the project's disposition"
        for field, text in (
                ('consequence', 'Proceed. ' + phrase + '\nFurther detail.'),
                ('consequence', 'Proceed.' + ' ' * 1500 + 'Further detail.'),
                ('label', 'Approve; ' + phrase)):
            with self.subTest(field=field):
                q = self.question('direction_choice')
                q['decision_needed'] += ' Variant ' + field + str(len(text))
                q['options'][1].update(effect={'disposition': 'stopped'}, **{field: text})
                self.ask(q, code=3)
                self.assertEqual(self.rows()[-1]['entry_type'], 'question_refused')

    def test_exact_renderer_phrases_refused_anywhere_in_supplied_text(self):
        phrases = ("Effect on the project: stopped", "No effect on the project's disposition",
                   'Owner action required: no', '## Options', '## Decisions waiting for the owner')
        for phrase in phrases:
            with self.subTest(phrase=phrase):
                q = self.question()
                q['recommendation']['reason'] = 'Context includes ' + phrase
                self.assertEqual(self.ask(q, code=3)[1], 'text_structure_invalid:question.recommendation.reason')

    def test_renderer_phrases_refused_after_the_renderers_whitespace_collapse(self):
        for text in ("No effect on the project's  disposition", 'Owner action\u00a0required: no',
                     'Effect on the project:  committed'):
            with self.subTest(text=text):
                q = self.question()
                q['recommendation']['reason'] = 'Context includes ' + text
                self.assertEqual(self.ask(q, code=3)[1], 'text_structure_invalid:question.recommendation.reason')

    def test_option_ids_and_field_lengths_bounded_by_schema(self):
        schema = owner.load(owner.SCHEMAS / 'owner_ledger_v1.json')['oneOf'][0]['properties']['question']['properties']['options']['items']
        for field, value in (('id', 'two words'), ('id', 'x' * 33), ('label', 'x' * 81), ('consequence', 'x' * 241)):
            with self.subTest(field=field, length=len(value)):
                option = dict(self.question()['options'][1], **{field: value})
                with self.assertRaises(owner.Refusal):
                    owner.schema_validate(option, schema)

    def test_planted_option_keeps_true_effect_first_on_all_three_surfaces(self):
        self.config({'payload': 'full'})
        qid, _ = self.ask(self.question('direction_choice'))
        rows = self.rows()
        option = rows[0]['question']['options'][1]
        option.update(effect={'disposition': 'stopped'},
                      label="Approve; No effect on the project's disposition",
                      consequence="Proceed. No effect on the project's disposition\n" + ' ' * 1500 + 'Further detail.')
        self.rewrite_ledger(rows)
        memo = owner.memo_text(rows[0]['question'], qid)
        # These deliberately planted bytes exceed the intake schema's bounds.
        # Exercise the renderers on the stored record even though check refuses it.
        rows, _ = owner.ledger(self.home, strict=False)
        owner.notify(self.home, rows, AS_OF, 'question', qid, {'payload': 'full'})
        payload = json.loads((self.home / 'owner/outbox.jsonl').read_text().splitlines()[-1])
        brief = owner.render_brief(owner.brief_data(self.home, rows, '2026-01-01', '2026-01-21', owner.verify_contracts()[0]))
        for text in (memo, '\n'.join(payload['options']), brief):
            with self.subTest(surface=text[:30]):
                lines = text.splitlines()
                index = next(i for i, line in enumerate(lines) if line.startswith('- Option: approve'))
                self.assertEqual(lines[index], '- Option: approve | Effect on the project: stopped | Owner action required: yes')
                self.assertEqual(lines[index + 1], "  Label: Approve; No effect on the project's disposition")
                self.assertTrue(lines[index + 2].startswith('  Consequence: Proceed. No effect'))
                self.assertEqual(lines[index + 3], '    Continued: Further detail.')
                self.assertNotIn('  ' * 100, text)

    def test_whitespace_in_option_fields_collapses_when_rendered(self):
        q = self.question()
        q['options'][1].update(label='Review   later', consequence='Consider     again')
        qid, _ = self.ask(q)
        memo = Path(self.rows()[0]['memo']['path']).read_text()
        self.assertIn('  Label: Review later\n  Consequence: Consider again', memo)

    def test_ordinary_review_decision_accepted(self):
        q = self.question()
        q['decision_needed'] = 'Review and approve the request?'
        self.ask(q)

    def test_ordinary_review_reason_accepted(self):
        decision = self.principal()
        decision['reason'] = 'Review of the evidence supports this decision'
        self.cli('principal-decide', '--decision', self.put(self.base / 'principal.json', decision))

    def test_ordinary_review_option_accepted(self):
        q = self.question()
        q['options'][0]['label'] = 'Review later'
        self.ask(q)

    def test_ordinary_owner_record_note_accepted(self):
        qid, _ = self.ask()
        self.cli('decide', '--question', qid, '--option', 'approve', '--owner', 'Fixture Owner',
                 '--transcribed-from', self.statement, '--note', 'Record my approval of this request')

    def test_ordinary_triage_review_line_accepted(self):
        _, review = self.triage()
        review['projects'][0]['reasons'][0]['text'] = 'Review of the recorded stage supports this recommendation'
        self.record(review)

    def test_relative_decision_rule_resolves_against_registered_root(self):
        _, lock = self.portfolio_lock()
        _, review = self.triage()
        project = next(p for p in review['projects'] if p['project_id'] == 'toy-emp')
        project['decision_rule'] = dict(path='design/lock.json', sha256=owner.digest(lock.read_bytes()), statement='A recorded rule')
        elsewhere = self.base / 'elsewhere'
        elsewhere.mkdir()
        previous = Path.cwd()
        try:
            os.chdir(elsewhere)
            self.record(review)
        finally:
            os.chdir(previous)
        row = next(r for r in self.rows() if r['entry_type'] == 'triage_review')
        self.assertEqual(row['routed_to_program_rule'][0]['project_id'], 'toy-emp')
        self.assertFalse(any(r['entry_type'] == 'question' and r['question']['project_id'] == 'toy-emp' for r in self.rows()))

    def test_stale_cwd_decision_rule_cannot_verify_changed_registered_file(self):
        _, lock = self.portfolio_lock()
        original = lock.read_bytes()
        _, review = self.triage()
        project = next(p for p in review['projects'] if p['project_id'] == 'toy-emp')
        project['decision_rule'] = dict(path='design/lock.json', sha256=owner.digest(original), statement='A recorded rule')
        lock.write_text('{"changed": true}\n')
        elsewhere = self.base / 'elsewhere'
        self.put(elsewhere / 'design/lock.json', original.decode())
        previous = Path.cwd()
        try:
            os.chdir(elsewhere)
            self.assertEqual(self.record(review, code=2)[1], 'decision_rule_hash_mismatch')
        finally:
            os.chdir(previous)

    def test_template_change_preserves_stored_memo_and_new_questions_use_it(self):
        qid, _ = self.ask()
        original = self.rows()[0]
        memo = Path(original['memo']['path']).read_bytes()
        template = (owner.CONTRACTS / 'MEMO_TEMPLATE.md').read_bytes()
        self.assertEqual(original['template_sha256'], owner.digest(template))
        self.assertEqual(original['memo']['sha256'], owner.digest(memo))
        shown, _ = self.decide(qid)
        self.assertIn(memo.decode().strip(), shown)
        copied = self.base / 'updated-contracts'
        shutil.copytree(owner.CONTRACTS, copied)
        new_template = template + b'Updated answer guidance.\n'
        (copied / 'MEMO_TEMPLATE.md').write_bytes(new_template)
        manifest = owner.load(copied / 'manifest.json')
        manifest['sha256']['MEMO_TEMPLATE.md'] = owner.digest(new_template)
        self.put(copied / 'manifest.json', manifest)
        with mock.patch.object(owner, 'CONTRACTS', copied), mock.patch.object(owner, 'memo_text', wraps=owner.memo_text) as render:
            self.cli('check')
            render.assert_not_called()
            q = self.question('sign_in')
            next_id, _ = self.ask(q)
            self.cli('check')
        self.assertEqual(Path(original['memo']['path']).read_bytes(), memo)
        latest = next(r for r in self.rows() if r['id'] == next_id)
        self.assertEqual(latest['template_sha256'], owner.digest(new_template))
        self.assertIn('Updated answer guidance.', Path(latest['memo']['path']).read_text())

    def test_open_question_decidable_after_template_and_renderer_change(self):
        qid, _ = self.ask()
        with mock.patch.object(owner, 'memo_text', side_effect=AssertionError('historical memo re-rendered')):
            self.decide(qid)
            self.cli('check')
