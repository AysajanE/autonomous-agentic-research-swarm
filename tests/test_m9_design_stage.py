from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/fixtures/m9_design_stage'
spec = importlib.util.spec_from_file_location('design_stage', ROOT / 'scripts/design_stage.py')
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)


class DesignStageTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.design = self.fixture('empirical')
        # Select an installed profile without baking a particular venue into this kernel test.
        self.venue = sorted((ROOT / 'contracts/venues/profiles').glob('*.md'))[0].stem
        if self.venue == 'SOURCES':
            self.venue = sorted(p.stem for p in (ROOT / 'contracts/venues/profiles').glob('*.md')
                                if p.stem != 'SOURCES')[0]
        self.plan = FIXTURES / 'plan_mock.json'
        self.env = {k: v for k, v in os.environ.items() if k not in {
            'OPENAI_BASE_URL', 'OPENAI_API_BASE', 'ANTHROPIC_BASE_URL', 'CLAUDE_CODE_USE_BEDROCK',
            'CLAUDE_CODE_USE_VERTEX', 'CLAUDE_CODE_USE_FOUNDRY'}}
        self.env['PYTHONDONTWRITEBYTECODE'] = '1'
        self.enterContext(mock.patch.dict(os.environ, self.env, clear=True))

    def fixture(self, mode, suffix=''):
        directory = self.base / (mode + suffix)
        shutil.copytree(FIXTURES / mode, directory)
        return directory

    def cli(self, command, *args, directory=None, ok=True):
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/design_stage.py'), command,
                                 '--design-dir', str(directory or self.design), *map(str, args)],
                                text=True, capture_output=True, env=os.environ.copy())
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout)
        return result

    def change(self, change, directory=None, candidate='alpha'):
        path = (directory or self.design) / 'candidates' / (candidate + '.json')
        value = stage.read_json(path)
        change(value)
        stage.write_json(path, value)

    def reject_change(self, change, phrase, mode='empirical'):
        directory = self.design if mode == 'empirical' else self.fixture(mode)
        self.change(change, directory)
        result = self.cli('validate', directory=directory, ok=False)
        self.assertIn(phrase, result.stderr)

    def install_venue(self, directory):
        path = directory / 'brief.json'
        brief = stage.read_json(path)
        brief['target_venues'] = [self.venue]
        stage.write_json(path, brief)
        for path in (directory / 'candidates').glob('*.json'):
            value = stage.read_json(path)
            value['target_venue'] = self.venue
            stage.write_json(path, value)

    def reviewed(self, directory=None, external=False):
        directory = directory or self.design
        self.install_venue(directory)
        args = ['--plan-template', self.plan]
        if external:
            args += ['--out-dir', self.base / 'panel-output']
        self.cli('review', *args, directory=directory)
        return directory

    def recommend(self, directory=None, candidate='beta'):
        directory = directory or self.design
        stage.write_json(directory / 'recommendation.json', {
            'chosen_candidate': candidate, 'reasons': ['The diagnostic can falsify the strongest objection.'],
            'would_change_choice': ['Failure of the reserved-partition feasibility diagnostic.']})

    def mock_locked(self, directory=None):
        directory = self.reviewed(directory)
        self.cli('rank', '--allow-mock', directory=directory)
        self.recommend(directory)
        self.cli('decide', directory=directory)
        self.cli('lock', '--approved-by', 'Fixture owner', '--allow-mock', directory=directory)
        return directory

    def derived_hybrid_bodies(self):
        directory = self.mock_locked(self.fixture('hybrid'))
        self.cli('derive-prereg', directory=directory)
        bodies = {phase: stage.prereg_body((directory / record['path']).read_text())
                  for phase, record in stage.read_json(directory / 'lock.json')['derived'].items()}
        bodies['lock_a'] = bodies['lock_a'].replace('sha256: pending', 'sha256: ' + 'a' * 64)
        return directory, bodies

    def offline_live_locked(self):
        """Exercise non-mock code paths with a local CLI double, never a real model.

        These temporary records are test evidence only, not a claim of a live review.
        The real panel runner/validator still processes the complete subprocess record.
        """
        self.install_venue(self.design)
        binary = self.base / 'bin/codex'
        binary.parent.mkdir()
        report = stage.read_json(FIXTURES / 'report_revision.json')
        binary.write_text('#!' + sys.executable + '\nimport json,sys\nfrom pathlib import Path\n'
                          'sys.stdin.read()\nreport = ' + repr(report) + '\n'
                          'Path(sys.argv[sys.argv.index("-o")+1]).write_text("```json\\n"+'
                          'json.dumps(report)+"\\n```")\n'
                          'print(json.dumps({"type":"thread.started"}))\n')
        binary.chmod(0o755)
        plan = stage.read_json(self.plan)
        seat = plan['seats'][0]
        seat['backend'] = 'codex'
        seat['document_providers_allowed'] = ['openai']
        del seat['vendor'], seat['fixture']
        plan['seats'] = [seat]
        plan_path = self.base / 'plan-live-double.json'
        stage.write_json(plan_path, plan)
        with mock.patch.dict(os.environ, {'PATH': str(binary.parent) + os.pathsep + os.environ['PATH']}):
            self.cli('review', '--plan-template', plan_path)
        self.cli('rank')
        self.recommend()
        self.cli('decide')
        self.cli('lock', '--approved-by', 'Fixture owner')

    def test_each_mode_validates_and_topic_is_supported(self):
        for mode in ('empirical', 'modeling', 'hybrid'):
            directory = self.design if mode == 'empirical' else self.fixture(mode)
            with self.subTest(mode=mode):
                self.cli('validate', directory=directory)
                brief = stage.read_json(directory / 'brief.json')
                brief['topic'] = brief.pop('question')
                stage.write_json(directory / 'brief.json', brief)
                self.cli('validate', directory=directory)

    def test_only_two_candidates(self):
        (self.design / 'candidates/gamma.json').unlink()
        self.assertIn('at least three', self.cli('validate', ok=False).stderr)

    def test_same_identification_strategy(self):
        for path in (self.design / 'candidates').glob('*.json'):
            self.change(lambda m: m['empirical']['identification'].update(strategy_type=' SAME  Type '), candidate=path.stem)
        self.assertIn('same identification strategy', self.cli('validate', ok=False).stderr)

    def test_modeling_strategy_compares_benchmark_names_and_instance_design(self):
        directory = self.fixture('modeling')
        for path in (directory / 'candidates').glob('*.json'):
            self.change(lambda m: m['modeling'].update(benchmarks=[{'name':' Same Name ', 'why_strong':'Different wording does not create a strategy.'}],instance_design=' SAME  CELLS '), directory, path.stem)
        self.assertIn('same benchmark set and instance design', self.cli('validate', directory=directory, ok=False).stderr)
        self.change(lambda m: m['modeling']['benchmarks'].append(dict(m['modeling']['benchmarks'][0])), directory)
        self.assertIn('same benchmark set and instance design', self.cli('validate', directory=directory, ok=False).stderr)
        self.change(lambda m: m['modeling'].update(instance_design='Different stress cells'), directory)
        self.cli('validate', directory=directory)

    def test_empty_trivial_baselines(self):
        self.reject_change(lambda m: m['modeling'].update(trivial_baselines=[]), 'trivial_baselines', 'modeling')

    def test_missing_discrimination_check(self):
        self.reject_change(lambda m: m['modeling'].pop('discrimination_check'), 'discrimination_check', 'modeling')

    def test_missing_hybrid_bridge(self):
        self.reject_change(lambda m: m.pop('bridge'), 'mode blocks', 'hybrid')

    def test_assumption_missing_diagnostic(self):
        self.reject_change(lambda m: m['empirical']['identification']['assumptions'][0].pop('diagnostic'), 'diagnostic')

    def test_threat_missing_diagnostic(self):
        self.reject_change(lambda m: m['threats'][0].pop('diagnostic'), 'diagnostic')

    def test_empty_kill_criteria(self):
        self.reject_change(lambda m: m.update(kill_criteria=[]), 'kill_criteria')

    def test_numeric_result_in_shell(self):
        self.reject_change(lambda m: m['shell_exhibits'][0].update(shows='Routing errors fell by 12%.'), 'shell_exhibits')

    def test_numeric_result_in_claim(self):
        self.reject_change(lambda m: m.update(central_claim='The cue reduces errors by 12%.'), 'central_claim')

    def test_mismatched_mode_block(self):
        self.reject_change(lambda m: m.update(mode='modeling'), 'mode blocks')

    def test_numeric_rule_allows_only_typed_prospective_parameters(self):
        self.change(lambda m: m.update(central_claim='Plan [design sample_size=200] on [design date=2030-01-02] '
                         'with [design grid_size=4x5] and [design budget=20 hours].'))
        self.cli('validate')
        for result in ('A gain of 1e-3.', 'The cue halves errors by ten percent.', 'Gain [design effect=20].'):
            self.change(lambda m: m.update(central_claim=result))
            self.assertIn('numeric result', self.cli('validate', ok=False).stderr)

    def test_reservation_diagnostics_and_hypotheses_are_nonblank(self):
        self.reject_change(lambda m: m['confirmation_partition'].update(rule=' '), 'nonblank')

    def test_render_is_blind_and_header_is_pinned(self):
        output = self.base / 'document.txt'
        self.cli('render', '--candidate', 'alpha', '--out', output)
        data = output.read_text()
        self.assertTrue(data.startswith(stage.review_header()))
        for secret in (str(self.design), 'alpha', 'candidates/alpha.json'):
            self.assertNotIn(secret, data)
        contracts = self.base / 'design-contract'
        shutil.copytree(stage.DESIGN_CONTRACT, contracts)
        with (contracts / 'REVIEW_HEADER.md').open('a') as stream:
            stream.write('modified')
        with mock.patch.object(stage, 'DESIGN_CONTRACT', contracts):
            with self.assertRaisesRegex(ValueError, 'header manifest mismatch'):
                stage.render(self.design, 'alpha', output)
        shutil.copyfile(stage.DESIGN_CONTRACT / 'REVIEW_HEADER.md', contracts / 'REVIEW_HEADER.md')
        (contracts / 'FORECAST_NOTE.md').write_text('Modified interpretation.')
        with mock.patch.object(stage, 'DESIGN_CONTRACT', contracts):
            with self.assertRaisesRegex(ValueError, 'manifest mismatch: FORECAST_NOTE.md'):
                stage.pinned_text('FORECAST_NOTE.md')

    def test_review_mock_complete_records_and_equal_vendor_weight(self):
        self.reviewed(external=True)
        for candidate in ('alpha', 'beta', 'gamma'):
            run = self.design / 'panel' / candidate / 'run'
            self.assertTrue(stage.panel_call('validate', '--run-dir', run)['valid'])
            summary = stage.read_json(run / 'summary.json')
            self.assertTrue(summary['contains_mock'])
            # Two seats at .7 and one at .1: equal vendors give .4, not .5.
            self.assertAlmostEqual(summary['panel_probabilities']['desk_reject'], .4)
            self.assertEqual(len(summary['seats']), 3)
            self.assertTrue((run.parent / 'design-inputs.json').is_file())
        before = stage.hashes(self.design, stage.input_files(self.design))
        self.cli('review', '--plan-template', self.plan)
        self.assertEqual(before, stage.hashes(self.design, stage.input_files(self.design)))
        self.assertIn('already exists', self.cli('review', '--plan-template', self.plan,
                                               '--candidate', 'alpha', ok=False).stderr)

    def test_review_requires_version_in_template_before_writing(self):
        self.install_venue(self.design)
        before = {p.relative_to(self.design): p.read_bytes() for p in self.design.rglob('*') if p.is_file()}
        for version in (None, 'v3', ''):
            template = stage.read_json(self.plan)
            if version is None:
                del template['instructions_version']
            else:
                template['instructions_version'] = version
            path = self.base / 'unversioned-template.json'
            stage.write_json(path, template)
            output = self.base / 'panel-output'
            with self.subTest(version=version):
                error = self.cli('review', '--plan-template', path, '--out-dir', output, ok=False).stderr
                self.assertIn('plan_template_instructions_version_required', error)
                self.assertIn('state instructions_version', error)
                self.assertIn('in the plan template', error)
                self.assertFalse(output.exists())
                self.assertEqual(before, {p.relative_to(self.design): p.read_bytes()
                                          for p in self.design.rglob('*') if p.is_file()})

    def test_rank_refuses_candidates_reviewed_with_different_instructions(self):
        self.install_venue(self.design)
        self.cli('review', '--plan-template', self.plan, '--candidate', 'alpha')
        template = stage.read_json(self.plan)
        template['instructions_version'] = 'v2'
        for seat in template['seats']:
            seat['fixture'] = str(FIXTURES / seat['fixture'])
        path = self.base / 'v2-template.json'
        stage.write_json(path, template)
        self.cli('review', '--plan-template', path, '--candidate', 'beta', '--candidate', 'gamma')
        error = self.cli('rank', '--allow-mock', ok=False).stderr
        for text in ('panel_instructions_mismatch', 'alpha', 'beta'):
            self.assertIn(text, error)
        self.assertFalse((self.design / 'ranking.json').exists())

    def test_rank_refuses_candidates_reviewed_with_different_profiles(self):
        self.install_venue(self.design)
        other = next(p.stem for p in sorted((ROOT / 'contracts/venues/profiles').glob('*.md'))
                     if p.stem not in ('SOURCES', self.venue))
        path = self.design / 'brief.json'
        brief = stage.read_json(path)
        brief['target_venues'].append(other)
        stage.write_json(path, brief)
        self.change(lambda memo: memo.update(target_venue=other), candidate='beta')
        self.cli('review', '--plan-template', self.plan)
        error = self.cli('rank', '--allow-mock', ok=False).stderr
        for text in ('panel_profile_mismatch', 'alpha', 'beta'):
            self.assertIn(text, error)
        self.assertFalse((self.design / 'ranking.json').exists())

    def test_rank_refuses_tampered_summary_provenance(self):
        self.reviewed()
        path = self.design / 'panel/alpha/run/summary.json'
        saved = stage.read_json(path)
        for key, value in (('instructions_version', 'v2'), ('instruction_sha256', '0' * 64),
                           ('profile_sha256', '0' * 64)):
            changed = {**saved, key: value}
            stage.write_json(path, changed)
            with self.subTest(key=key):
                error = self.cli('rank', '--allow-mock', ok=False).stderr
                self.assertIn('alpha: stale or invalid panel summary: ' + key, error)
                self.assertFalse((self.design / 'ranking.json').exists())

    def test_panel_provenance_is_recorded_in_ranking_and_decision(self):
        self.reviewed()
        self.cli('rank', '--allow-mock')
        self.recommend()
        self.cli('decide')
        ranking = stage.read_json(self.design / 'ranking.json')
        summary = stage.read_json(self.design / 'panel/alpha/run/summary.json')
        panel_text = (self.design / 'decision.md').read_text().split('## Panel\n')[1].split('## Ranked designs')[0]
        self.assertEqual(summary['instructions_version'], 'v1')
        self.assertEqual(summary['profile_sha256'], stage.sha(
            (ROOT / 'contracts/venues/profiles' / (self.venue + '.md')).read_bytes()))
        for key in ('instructions_version', 'instruction_sha256', 'profile_sha256'):
            self.assertEqual(ranking[key], summary[key])
            self.assertIn(summary[key], panel_text)
            for row in ranking['candidates']:
                self.assertEqual(row[key], summary[key])

    def retune_mock(self, candidate, report_name, fatal=False, extra_major=False, tune=None):
        run = self.design / 'panel' / candidate / 'run'
        report = stage.read_json(FIXTURES / ('report_' + report_name + '.json'))
        if fatal:
            report['concerns'][0]['severity'] = 'fatal'
        if extra_major:
            report['concerns'][2]['severity'] = 'major'
        for seat in stage.read_json(run / 'plan.json')['seats']:
            current_report = json.loads(json.dumps(report))
            if tune:
                tune(current_report, seat)
            seat_dir = run / seat['id']
            stage.write_json(seat_dir / 'raw.json', current_report)
            stage.write_json(seat_dir / 'report.json', current_report)
            meta = stage.read_json(seat_dir / 'meta.json')
            meta['output_sha256'] = stage.sha((seat_dir / 'raw.json').read_bytes())
            meta['report_sha256'] = stage.sha((seat_dir / 'report.json').read_bytes())
            stage.write_json(seat_dir / 'meta.json', meta)
            events = [json.loads(line) for line in (run / 'invocations.jsonl').read_text().splitlines()]
            for event in events:
                if event['seat'] == seat['id'] and event['event'] == 'end':
                    event['output_sha256'] = meta['output_sha256']
            (run / 'invocations.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
        stage.panel_call('summarize', '--run-dir', run)

    def test_review_can_select_candidates_and_add_reviewed_merge(self):
        self.install_venue(self.design)
        self.cli('review', '--plan-template', self.plan, '--candidate', 'alpha', '--candidate', 'beta')
        self.assertFalse((self.design / 'panel/gamma').exists())
        self.assertIn('incomplete', self.cli('rank', '--allow-mock', ok=False).stderr)
        self.cli('review', '--plan-template', self.plan)
        before = stage.hashes(self.design, stage.input_files(self.design))
        merged = stage.read_json(self.design / 'candidates/gamma.json')
        merged['id'] = 'merged'
        stage.write_json(self.design / 'candidates/merged.json', merged)
        self.cli('review', '--plan-template', self.plan)
        self.assertEqual(before, stage.hashes(self.design, list(before)))
        self.assertTrue((self.design / 'panel/merged/run/summary.json').is_file())
        self.cli('rank', '--allow-mock')
        stage.write_json(self.design / 'recommendation.json', {
            'merge': {'name': 'Combined design', 'candidate_id': 'merged', 'source_candidates': ['alpha', 'beta']},
            'reasons': ['Complementary diagnostics.'], 'would_change_choice': ['A failed diagnostic.']})
        self.cli('decide')

    def test_review_does_not_skip_stale_or_invalid_records(self):
        self.reviewed()
        path = self.design / 'panel/beta/run/summary.json'
        original = path.read_bytes()
        path.write_text('{}')
        before = stage.hashes(self.design, stage.input_files(self.design))
        self.assertIn('panel summary', self.cli('review', '--plan-template', self.plan, ok=False).stderr)
        self.assertEqual(before, stage.hashes(self.design, list(before)))
        path.write_bytes(original)
        self.change(lambda m: m.update(title='Changed after review'))
        self.assertIn('stale panel record', self.cli('review', '--plan-template', self.plan, ok=False).stderr)

    def test_review_retry_moves_and_replaces_failed_records(self):
        for external in (False, True):
            with self.subTest(external=external):
                directory = self.fixture('empirical', '-retry-' + str(external))
                self.install_venue(directory)
                plan = stage.read_json(self.plan)
                for seat in plan['seats']:
                    seat['fixture'] = str(self.base / 'missing-report.json')
                bad_plan = self.base / 'bad-plan.json'
                stage.write_json(bad_plan, plan)
                extra = ['--out-dir', self.base / 'retry-staging'] if external else []
                self.cli('review', '--plan-template', bad_plan, '--candidate', 'alpha',
                         *extra, directory=directory, ok=False)
                failed = directory / 'panel/alpha'
                before = {p.relative_to(failed): p.read_bytes() for p in failed.rglob('*') if p.is_file()}
                for selection in ([], ['--candidate', 'alpha']):
                    self.cli('review', '--plan-template', self.plan, *selection, *extra,
                             directory=directory, ok=False)
                    self.assertEqual(before, {p.relative_to(failed): p.read_bytes()
                                              for p in failed.rglob('*') if p.is_file()})
                if external:
                    stage.write_text(directory / 'journal.md', 'Existing journal.\n')
                result = self.cli('review', '--plan-template', self.plan, '--candidate', 'alpha',
                                  '--retry-failed', *extra, directory=directory)
                archives = list(directory.glob('alpha-failed-*'))
                self.assertEqual(len(archives), 1)
                archive = archives[0]
                self.assertRegex(archive.name, r'^alpha-failed-\d{8}T\d{12}Z$')
                self.assertEqual(before, {p.relative_to(archive): p.read_bytes()
                                          for p in archive.rglob('*') if p.is_file()})
                self.assertTrue(stage.panel_call('validate', '--run-dir', failed / 'run')['valid'])
                if external:
                    journal = (directory / 'journal.md').read_text()
                    self.assertTrue(journal.startswith('Existing journal.\n'))
                    self.assertIn(str(archive), journal)
                    self.assertEqual(journal.count('moved failed panel record'), 2)
                    self.assertEqual(len(list(self.base.glob('alpha-failed-*'))), 1)
                else:
                    self.assertIn(str(archive), result.stdout)
                    self.assertFalse((directory / 'journal.md').exists())

    def test_review_retry_leaves_passing_record_untouched(self):
        self.reviewed()
        before = stage.hashes(self.design, stage.input_files(self.design))
        self.cli('review', '--plan-template', self.plan, '--candidate', 'alpha', '--retry-failed')
        self.assertEqual(before, stage.hashes(self.design, stage.input_files(self.design)))
        self.assertEqual(list(self.design.glob('*-failed-*')), [])

    def test_review_retry_never_moves_a_passing_external_copy(self):
        self.reviewed(external=True)
        (self.design / 'panel/alpha/run/summary.json').write_text('{}')
        before = stage.hashes(self.design, stage.input_files(self.design))
        external = self.base / 'panel-output/alpha'
        saved = {p.relative_to(external): p.read_bytes() for p in external.rglob('*') if p.is_file()}
        error = self.cli('review', '--plan-template', self.plan, '--candidate', 'alpha',
                         '--retry-failed', '--out-dir', external.parent, ok=False).stderr
        self.assertIn('passing external panel record is preserved', error)
        self.assertEqual(before, stage.hashes(self.design, stage.input_files(self.design)))
        self.assertEqual(saved, {p.relative_to(external): p.read_bytes() for p in external.rglob('*') if p.is_file()})
        self.assertEqual(list(self.design.glob('*-failed-*')), [])
        self.assertEqual(list(self.base.glob('*-failed-*')), [])

    def test_rank_refuses_merge_reviewed_under_one_vendor_roster(self):
        self.reviewed()
        merged = stage.read_json(self.design / 'candidates/gamma.json')
        merged['id'] = 'merged'
        stage.write_json(self.design / 'candidates/merged.json', merged)
        plan = stage.read_json(self.plan)
        plan['seats'] = [seat for seat in plan['seats'] if seat['vendor'] == 'anthropic']
        for seat in plan['seats']:
            seat['fixture'] = str(FIXTURES / seat['fixture'])
        one_vendor = self.base / 'one-vendor.json'
        stage.write_json(one_vendor, plan)
        self.cli('review', '--plan-template', one_vendor, '--candidate', 'merged')
        self.assertTrue(stage.panel_call('validate', '--run-dir', self.design / 'panel/merged/run')['valid'])
        error = self.cli('rank', '--allow-mock', ok=False).stderr
        for text in ('panel_roster_mismatch', 'alpha', 'merged', 'seats[2].id'):
            self.assertIn(text, error)
        self.assertFalse((self.design / 'ranking.json').exists())

    def test_rank_known_order_and_expected_objection(self):
        self.reviewed()
        for candidate, report in [('alpha','reject'),('beta','revision'),('gamma','strong')]:
            self.retune_mock(candidate, report)
        self.cli('rank', '--allow-mock')
        ranking = stage.read_json(self.design / 'ranking.json')
        self.assertEqual([r['candidate'] for r in ranking['candidates']], ['gamma','beta','alpha'])
        self.assertTrue(ranking['contains_mock'])
        for row in ranking['candidates']:
            self.assertEqual(len(row['top_three_concerns']), 3)
            self.assertTrue(row['expected_objection_matches'])
        self.assertIn('Heuristic', ranking['objection_overlap_heuristic'])

    def test_rank_ties_use_fatal_then_major_concerns(self):
        self.reviewed()
        self.retune_mock('alpha', 'revision', fatal=True)
        self.retune_mock('beta', 'revision', extra_major=True)
        self.retune_mock('gamma', 'revision')
        self.cli('rank', '--allow-mock')
        self.assertEqual([r['candidate'] for r in stage.read_json(self.design / 'ranking.json')['candidates']],
                         ['gamma','beta','alpha'])

    def test_rank_quantizes_equal_totals_from_different_components(self):
        self.reviewed()
        components = {'alpha': (.6, .15, .05), 'beta': (.3, .25, .25), 'gamma': (.5, .2, .1)}
        self.assertNotEqual(math.fsum(components['alpha']), math.fsum(components['beta']))
        for candidate in components:
            def tune(report, seat):
                major, minor, accept = components[candidate]
                report['decision_probabilities'].update(major_revision=major, minor_revision=minor, accept=accept)
                report['decision'] = 'major_revision'
            self.retune_mock(candidate, 'revision', fatal=(candidate == 'alpha'),
                             extra_major=(candidate == 'beta'), tune=tune)
        self.cli('rank', '--allow-mock')
        rows = stage.read_json(self.design / 'ranking.json')['candidates']
        self.assertEqual([r['candidate'] for r in rows], ['gamma', 'beta', 'alpha'])
        self.assertEqual([r['not_rejected_relative_score_bps'] for r in rows], [8000] * 3)
        for row in rows:
            self.assertTrue(all(type(value) is int for value in row['panel_relative_scores_bps'].values()))
            self.assertTrue(all(type(value) is int for scores in row['vendor_relative_scores_bps'].values()
                                for value in scores.values()))
        self.recommend()
        self.cli('decide')
        self.assertEqual((self.design / 'decision.md').read_text().count('score: 8000 bps'), 3)

    def test_rank_concerns_precede_forecast_and_use_vendor_medians(self):
        self.reviewed()
        self.retune_mock('alpha', 'strong', fatal=True)
        self.retune_mock('beta', 'revision', extra_major=True)
        self.retune_mock('gamma', 'reject', tune=lambda report, seat: report['concerns'][0].update(severity='major'))
        self.cli('rank', '--allow-mock')
        ranking = stage.read_json(self.design / 'ranking.json')
        self.assertEqual([r['candidate'] for r in ranking['candidates']], ['beta', 'gamma', 'alpha'])
        alpha = ranking['candidates'][-1]
        self.assertEqual(alpha['fatal_count'], 2)
        self.assertEqual(len(alpha['fatal_concerns']), 3)
        self.recommend()
        self.cli('decide')
        text = (self.design / 'decision.md').read_text()
        note = stage.pinned_text('FORECAST_NOTE.md').strip()
        self.assertIn(note, text)
        self.assertEqual(ranking['forecast_interpretation'], note)
        alpha_text = text.split('### Ranked design 3')[1].split('## Recommendation')[0]
        fatal_text, forecast_text = alpha_text.split('Relative first-round')
        for concern in alpha['fatal_concerns']:
            self.assertIn(concern['claim'], fatal_text)
            self.assertIn('Role:', fatal_text)
            self.assertIn(concern['role'].replace('_', '&#95;'), fatal_text)
            self.assertIn(concern['vendor'], fatal_text)
            self.assertIn(concern['what_would_resolve'], fatal_text)
        self.assertIn(str(alpha['not_rejected_relative_score_bps']), forecast_text)
        # Uneven seat counts: medians (including a half count) are summed once per vendor.
        def uneven(report, seat):
            levels = {'editor_a': ['fatal'] * 3, 'editor_b': ['major'] * 3,
                      'editor_c': ['minor'] * 3}[seat['id']]
            for concern, level in zip(report['concerns'], levels):
                concern['severity'] = level
        self.retune_mock('alpha', 'revision', tune=uneven)
        self.cli('rank', '--allow-mock')
        alpha = next(r for r in stage.read_json(self.design / 'ranking.json')['candidates'] if r['candidate'] == 'alpha')
        self.assertEqual(alpha['fatal_count'], 1.5)
        self.assertEqual(alpha['major_count'], 1.5)
        self.assertEqual(alpha['vendor_concern_counts']['anthropic'], {'fatal': 1.5, 'major': 1.5})
        self.assertEqual(alpha['not_rejected_relative_score_bps'], 8000)

    def test_rank_refuses_incomplete_run(self):
        self.reviewed()
        (self.design / 'panel/beta/run/editor_a/report.json').unlink()
        self.assertIn('validate failed', self.cli('rank', '--allow-mock', ok=False).stderr)

    def test_rank_refuses_mock_without_opt_in(self):
        self.reviewed()
        self.assertIn('--allow-mock', self.cli('rank', ok=False).stderr)

    def test_rank_refuses_changed_memo_and_invalid_summary(self):
        self.reviewed()
        path = self.design / 'panel/beta/run/summary.json'
        data = stage.read_json(path)
        data['panel_probabilities']['accept'] = .9
        stage.write_json(path, data)
        self.assertIn('panel summary', self.cli('rank', '--allow-mock', ok=False).stderr)
        stage.panel_call('summarize', '--run-dir', path.parent)
        self.change(lambda m: m.update(title='Changed after review'))
        self.assertIn('stale panel record', self.cli('rank', '--allow-mock', ok=False).stderr)

    def test_decide_requires_recommendation_and_lock_requires_fresh_decision(self):
        self.assertIn('recommendation.json', self.cli('decide', ok=False).stderr)
        self.reviewed()
        self.cli('rank', '--allow-mock')
        self.recommend()
        self.cli('decide')
        text = (self.design / 'decision.md').read_text()
        self.assertIn('Kill criteria:', text)
        self.assertIn('Owner checks before approval', text)
        self.assertIn('## Recommendation\n\n  > beta', text)
        self.assertIn('--allow-mock', self.cli('lock', '--approved-by', 'Owner', ok=False).stderr)
        self.recommend(candidate='alpha')
        self.assertIn('decision.md is stale', self.cli('lock', '--approved-by', 'Owner', '--allow-mock', ok=False).stderr)

    def test_named_merge_must_have_its_own_reviewed_memo(self):
        self.reviewed()
        self.cli('rank', '--allow-mock')
        self.recommend()
        value = stage.read_json(self.design / 'recommendation.json')
        del value['chosen_candidate']
        value['merge'] = {'name':'Combined diagnostic design','candidate_id':'gamma','source_candidates':['alpha','beta']}
        stage.write_json(self.design / 'recommendation.json', value)
        self.cli('decide')
        self.assertIn('Combined diagnostic design', (self.design / 'decision.md').read_text())
        self.cli('lock', '--approved-by', 'Owner', '--allow-mock')
        self.assertEqual(stage.read_json(self.design / 'lock.json')['chosen_candidate'], 'gamma')

    def test_single_line_fields_reject_controls_and_newlines(self):
        path = self.design / 'candidates/alpha.json'
        original = path.read_bytes()
        changes = [lambda m: m.update(title='Title\n\n## Recommendation: x'),
                   lambda m: m.update(id='alpha\n'),
                   lambda m: m.update(target_venue='profile\rname'),
                   lambda m: m.update(title='Hidden\x1b[2Jtitle'),
                   lambda m: m.update(title='Hidden\u2028title'),
                   lambda m: m.update(title='Hidden\u202etitle')]
        for change in changes:
            path.write_bytes(original)
            self.change(change)
            self.assertIn('single-line', self.cli('validate', ok=False).stderr)
        path.write_bytes(original)
        brief = stage.read_json(self.design / 'brief.json')
        brief['target_venues'] = ['profile\nname']
        stage.write_json(self.design / 'brief.json', brief)
        self.assertIn('single-line', self.cli('validate', ok=False).stderr)

    def test_decision_interpolations_cannot_inject_sections(self):
        injection = '\n\n## Recommendation: x\n| forged | table |\n---\n<script>forged</script>'
        brief = stage.read_json(self.design / 'brief.json')
        brief['question'] += injection
        stage.write_json(self.design / 'brief.json', brief)
        self.change(lambda m: m.update(title='Title # heading | ---'))
        self.change(lambda m: m['kill_criteria'][0].update(condition='Condition' + injection, action='Action' + injection))
        self.reviewed()
        def tune(report, seat):
            report['concerns'][0]['severity'] = 'fatal'
            report['concerns'][0]['claim'] += injection
        self.retune_mock('alpha', 'revision', tune=tune)
        self.cli('rank', '--allow-mock')
        self.recommend()
        rec = stage.read_json(self.design / 'recommendation.json')
        rec['reasons'] = ["The owner's reason" + injection]
        rec['would_change_choice'] = ['Evidence' + injection]
        stage.write_json(self.design / 'recommendation.json', rec)
        self.cli('decide')
        text = (self.design / 'decision.md').read_text()
        self.assertEqual(re.findall(r'^## Recommendation.*$', text, re.M), ['## Recommendation'])
        self.assertIn('  > &#35;&#35; Recommendation: x', text)
        self.assertIn('&#124; forged &#124; table &#124;', text)
        self.assertIn('&#45;&#45;&#45;', text)
        self.assertIn('&lt;script&gt;', text)
        self.assertIn("The owner's reason", text)
        for line in text.splitlines():
            if 'Recommendation: x' in line or 'forged' in line:
                self.assertTrue(line.startswith('  > '), line)

    def test_lock_check_and_tamper_every_locked_file(self):
        self.offline_live_locked()
        self.cli('check')
        locked = stage.read_json(self.design / 'lock.json')
        self.assertFalse(locked['contains_mock'])
        for name in locked['sha256']:
            with self.subTest(file=name):
                path = self.design / name
                original = path.read_bytes()
                path.write_bytes(original + b'X')
                with self.assertRaises(ValueError) as caught:
                    stage.verify_lock(self.design)
                self.assertIn(name, str(caught.exception))
                path.write_bytes(original)
        self.cli('check')
        stage.write_text(self.design / 'panel/alpha/unrecorded.txt', 'new evidence')
        self.assertIn('inventory', self.cli('check', ok=False).stderr)

    def test_mock_lock_never_passes_check(self):
        self.mock_locked()
        self.assertIn('mock design lock', self.cli('check', ok=False).stderr)
        self.cli('rank', '--allow-mock', ok=False)

    def test_derive_expected_drafts_each_mode_and_exact_body_equality(self):
        with mock.patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
            from swarm_taskfile import load_prereg_lock
        before = {p.name: p.read_bytes() for p in (ROOT / 'docs/prereg').iterdir() if p.is_file()}
        for mode in ('empirical','modeling','hybrid'):
            directory = self.design if mode == 'empirical' else self.fixture(mode)
            with self.subTest(mode=mode):
                self.mock_locked(directory)
                self.cli('derive-prereg', directory=directory)
                value = stage.read_json(directory / 'lock.json')
                expected = {'2a','2b'} if mode == 'empirical' else {'lock_a'} if mode == 'modeling' else {'2a','2b','lock_a'}
                self.assertEqual(set(value['derived']), expected)
                for phase, record in value['derived'].items():
                    text = (directory / record['path']).read_text()
                    self.assertIn('phase: ' + phase, text)
                    self.assertIn('status: draft', text)
                    body = stage.prereg_body(text)
                    parsed, error = load_prereg_lock(directory / record['path'], expected_phase=phase)
                    self.assertIsNone(error)
                    self.assertEqual(parsed['body'], body)
                    self.assertEqual(parsed['body_sha256'], record['body_sha256'])
                    self.assertFalse(parsed['active'])
                    self.assertEqual(stage.prereg_body_matches(directory, body, phase), phase != 'lock_a')
                    self.assertFalse(stage.prereg_body_matches(directory, body + ' ', phase))
                    edited = body.replace('preregistration', 'preregistratioN', 1)
                    self.assertFalse(stage.prereg_body_matches(directory, edited, phase))
                    self.assertIn(phase, stage.prereg_body_difference(directory, edited, phase))
                    self.assertFalse(stage.prereg_body_matches(directory, body.replace('\n', '\r\n'), phase))
                    self.assertIn('Seal a disjoint confirmation partition before any probe', body)
                    if phase == '2a':
                        self.assertIn('### data_sources', body)
                    if phase == '2b':
                        self.assertIn('- H1: Cue assignment changes mean routing consistency.', body)
                        self.assertIn('## Estimand', body)
                        self.assertIn('Identification', body)
                    if phase == 'lock_a':
                        for required in ('Trivial baselines','Discrimination check','Budget parity','seeds 101 through 120'):
                            self.assertIn(required, body)
                    if mode == 'hybrid':
                        self.assertIn('Empirical-to-model bridge', body)
                        self.assertIn('Carry the joint estimate draws through every counterfactual', body)
                self.cli('derive-prereg', directory=directory)  # deterministic/idempotent
                record = next(iter(value['derived'].values()))
                path = directory / record['path']
                path.write_bytes(path.read_bytes() + b'edited')
                self.assertFalse(stage.prereg_body_matches(directory, stage.prereg_body(path.read_text())))
        self.assertEqual(before, {p.name:p.read_bytes() for p in (ROOT / 'docs/prereg').iterdir() if p.is_file()})

    def test_completed_prereg_bodies_match_slots_and_existing_kernel_parsers(self):
        # Import is guarded by main; call the actual kernel parsing functions/regexes.
        with mock.patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
            import quality_gates as gates
            from swarm_taskfile import parse_prereg_lock_text
        for mode in ('empirical', 'modeling', 'hybrid'):
            directory = self.design if mode == 'empirical' else self.fixture(mode)
            self.mock_locked(directory)
            self.cli('derive-prereg', directory=directory)
            for phase, record in stage.read_json(directory / 'lock.json')['derived'].items():
                with self.subTest(mode=mode, phase=phase):
                    text = (directory / record['path']).read_text()
                    body = stage.prereg_body(text)
                    if phase == '2b':
                        matches = list(gates._STATISTICAL_JSON_FENCE_RE.finditer(body))
                        self.assertEqual(len(matches), 1)
                        payload = json.loads(matches[0].group(1))
                        config = payload['statistical_reporting']
                        self.assertIsNone(config['vce'])
                        config['vce'] = 'newey_west'
                        regime = config['regime_breaks']
                        self.assertIsNone(regime['series'])
                        self.assertIsNone(regime['max_breaks'])
                        self.assertIsNone(regime['min_segment'])
                        regime.update(series=gates._configured_regime_series()[0], max_breaks=2, min_segment=10)
                        curve = config['specification_curve']
                        self.assertEqual(curve['construction_variants'], {'keying': [], 'missingness': []})
                        self.assertEqual(curve['analysis_variants'], [])
                        self.assertIsNone(curve['survival_threshold'])
                        curve.update(construction_variants={'keying': ['base', 'alternate'],
                                                             'missingness': ['complete', 'bounded']},
                                     analysis_variants=['primary'], survival_threshold=1)
                        body = body.replace(matches[0].group(1), json.dumps(payload, indent=2))
                    elif phase == 'lock_a':
                        bindings = gates._lock_bindings({'body': body})
                        self.assertEqual(bindings, [
                            {'path': 'contracts/model_spec.md', 'sha256': 'pending'},
                            {'path': 'contracts/experiments/pending.json', 'sha256': 'pending'}])
                        body = body.replace('contracts/experiments/pending.json', 'contracts/experiments/completed.json')
                        for name in ('contracts/model_spec.md', 'contracts/experiments/completed.json'):
                            target = directory / name
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_text('Completed specification.\n')
                            body = body.replace(f'- path: {name}\n  sha256: pending',
                                                f'- path: {name}\n  sha256: {stage.sha(target.read_bytes())}')
                    completed = text[:len(text) - len(stage.prereg_body(text))] + body
                    completed = (completed.replace('status: draft', 'status: locked')
                                 .replace('locked_at_utc: null', 'locked_at_utc: 2030-01-02T00:00:00+00:00')
                                 .replace('locked_by: null', 'locked_by: Fixture owner')
                                 .replace('locked_sha256: null', 'locked_sha256: ' + stage.sha(body.encode()))
                                 .replace('lock_version: 0', 'lock_version: 1'))
                    parsed, error = parse_prereg_lock_text(completed, expected_phase=phase)
                    self.assertIsNone(error)
                    self.assertTrue(parsed['active'])
                    if phase == '2b':
                        with mock.patch.object(gates, 'load_prereg_lock', return_value=(parsed, None)):
                            parsed_config, _, failures = gates._active_statistical_config()
                        self.assertEqual(failures, [])
                        self.assertEqual(parsed_config, config)
                    elif phase == 'lock_a':
                        bindings, failures = gates._verify_lock_bindings(parsed, phase=phase, repo=directory)
                        self.assertEqual(failures, [])
                        self.assertEqual(set(bindings), {'contracts/model_spec.md', 'contracts/experiments/completed.json'})
                    self.assertTrue(stage.prereg_body_matches(directory, body, phase))
                    self.assertFalse(stage.prereg_body_matches(directory, 'Operator context\n' + body + '\nOperator notes', phase))
                    edited = body.replace('preregistration', 'preregistratioN', 1)
                    self.assertFalse(stage.prereg_body_matches(directory, edited, phase))
                    self.assertIn(phase + ': body differs outside slots at byte',
                                  stage.prereg_body_difference(directory, edited, phase))
                    self.assertFalse(stage.prereg_body_matches(directory, body.replace(stage.REGION_END, ''), phase))
                    self.assertFalse(stage.prereg_body_matches(directory, body + stage.REGION_BEGIN, phase))

    def test_prereg_rejects_appended_hypothesis_in_every_phase(self):
        directory, bodies = self.derived_hybrid_bodies()
        for phase, body in bodies.items():
            with self.subTest(phase=phase):
                self.assertTrue(stage.prereg_body_matches(directory, body, phase))
                appended = body + '- H99: An additional unapproved hypothesis.\n'
                self.assertFalse(stage.prereg_body_matches(directory, appended, phase))
                difference = stage.prereg_body_difference(directory, appended, phase)
                self.assertIn(f'outside slots at byte {len(body.encode())}', difference)
                self.assertIn('H99', difference)

    def test_prereg_rejects_appended_clause_in_every_phase(self):
        directory, bodies = self.derived_hybrid_bodies()
        for phase, body in bodies.items():
            with self.subTest(phase=phase):
                appended = body + '\n### extra_clause\nAn unapproved construction rule.\n'
                self.assertFalse(stage.prereg_body_matches(directory, appended, phase))
                self.assertIn('outside slots at byte', stage.prereg_body_difference(directory, appended, phase))

    def test_prereg_statistical_slot_requires_exact_nested_keys(self):
        directory, bodies = self.derived_hybrid_bodies()
        body = bodies['2b']
        match = re.search(r'```json\n(.*?)\n```', body, re.S)
        for path in ((), ('statistical_reporting',), ('statistical_reporting', 'regime_breaks'),
                     ('statistical_reporting', 'specification_curve'),
                     ('statistical_reporting', 'specification_curve', 'construction_variants')):
            for operation in ('add', 'remove', 'replace'):
                with self.subTest(path=path, operation=operation):
                    payload = json.loads(match.group(1))
                    target = payload
                    for key in path:
                        target = target[key]
                    if operation == 'add':
                        target['extra'] = 'unapproved'
                    elif operation == 'remove':
                        del target[next(iter(target))]
                    elif not path:
                        payload = []
                    else:
                        parent = payload
                        for key in path[:-1]:
                            parent = parent[key]
                        parent[path[-1]] = []
                    edited = body[:match.start(1)] + json.dumps(payload) + body[match.end(1):]
                    difference = stage.prereg_body_difference(directory, edited, '2b')
                    self.assertIn('slot statistical_reporting', difference)
                    self.assertIn('keys must match', difference)
        for invalid in ('{bad json}', match.group(1).replace('"vce": null', '"vce": null, "vce": null')):
            edited = body[:match.start(1)] + invalid + body[match.end(1):]
            self.assertIn('slot statistical_reporting', stage.prereg_body_difference(directory, edited, '2b'))
        reformatted = body[:match.start(1)] + json.dumps(json.loads(match.group(1))) + body[match.end(1):]
        self.assertTrue(stage.prereg_body_matches(directory, reformatted, '2b'))

    def test_prereg_artifact_slots_require_safe_path_and_lowercase_hashes(self):
        directory, bodies = self.derived_hybrid_bodies()
        body = bodies['lock_a']
        path = 'contracts/experiments/pending.json'
        for invalid in ('/absolute.json', '../escape.json', 'contracts/../escape.json', '',
                        *(f'contracts/line{separator}break.json'
                          for separator in '\r\v\f\x1c\x1d\x1e\u0085\u2028\u2029')):
            with self.subTest(path=invalid):
                difference = stage.prereg_body_difference(directory, body.replace(path, invalid), 'lock_a')
                self.assertIn('slot experiment_specification_path', difference)
        self.assertFalse(stage.prereg_body_matches(directory, body.replace(path, 'contracts/new\nclause.json'), 'lock_a'))
        for occurrence, slot in ((0, 'model_spec_sha256'), (1, 'experiment_spec_sha256')):
            for invalid in ('pending', 'A' * 64, 'a' * 63, 'a' * 65, 'g' * 64):
                with self.subTest(slot=slot, hash=invalid):
                    positions = [m.start() for m in re.finditer('a' * 64, body)]
                    start = positions[occurrence]
                    edited = body[:start] + invalid + body[start + 64:]
                    self.assertIn('slot ' + slot, stage.prereg_body_difference(directory, edited, 'lock_a'))
        completed = body.replace(path, 'contracts/experiments/round..json')
        self.assertTrue(stage.prereg_body_matches(directory, completed, 'lock_a'))
        self.assertFalse(stage.prereg_body_matches(directory, body.replace('contracts/model_spec.md', 'contracts/other.md'), 'lock_a'))

    def test_output_in_checkout_is_refused_without_writing(self):
        self.assertIn('outside a checkout', self.cli('render', '--candidate','alpha','--out',ROOT / 'forbidden.txt',ok=False).stderr)
        self.assertFalse((ROOT / 'forbidden.txt').exists())

    def test_schema_rejects_extra_fields_duplicate_keys_and_nonfinite_json(self):
        self.change(lambda m: m.update(uncontracted='extra'))
        self.assertIn('forbidden property', self.cli('validate', ok=False).stderr)
        for bad in ('{"mode":"empirical","mode":"modeling"}', '{"mode":NaN}'):
            (self.design / 'brief.json').write_text(bad)
            self.cli('validate', ok=False)


if __name__ == '__main__':
    unittest.main()
