from __future__ import annotations

import ast
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from runtime_test_utils import disable_git_background_maintenance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import process_control
import swarm_claims
import swarm_events
import workstream_session as sessions_module
from workstream_session import Session, SessionError, export_redacted, run_to_completion, validate_profile

FIXTURES = ROOT / 'tests/fixtures/m10_sessions'
MODES = ('empirical', 'modeling', 'hybrid')
DEADLINE = 35
# macOS may inject this name into a new process even when the launcher omits it.
OS_INJECTED_ENVIRONMENT_NAMES = {'__CF_USER_TEXT_ENCODING'} if sys.platform == 'darwin' else set()


def git(repo, *args):
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def wait_for(condition, *, tick=None, seconds=DEADLINE):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if tick:
            tick()
        value = condition()
        if value:
            return value
        threading.Event().wait(0.02)
    raise AssertionError('condition not reached before deadline')


def alive(pid):
    return process_control.identity(pid) is not None


class SessionFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.state = self.root / 'state'
        self.sessions = []
        self.processes = []
        self.pids = set()
        self.addCleanup(self.cleanup)

    def cleanup(self):
        errors = []
        groups = {a['pgid'] for session in self.sessions for a in session.record['attempts'] if a.get('pgid')}
        groups.update(proc.pid for proc in self.processes)
        for session in self.sessions:
            self.pids.update(a['pid'] for a in session.record['attempts'] if a.get('pid'))
            try:
                if session.record['state'] == 'running':
                    session.terminate('test_cleanup')
                session.release()
            except Exception as exc:
                errors.append(exc)
        for proc in self.processes:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=DEADLINE)
        for path in self.root.rglob('child.pid'):
            self.pids.add(int(path.read_text()))
        # Always perform the final cleanup, even if a supervisor cleanup failed.
        for path in self.state.glob('sessions/*/session.json'):
            data = json.loads(path.read_text())
            self.pids.update(a['pid'] for a in data['attempts'] if a.get('pid'))
        for pid in self.pids:
            if alive(pid):
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        wait_for(lambda: not any(alive(p) for p in self.pids))
        self.assertFalse(any(alive(p) for p in self.pids), 'stub process survived cleanup')
        wait_for(lambda: all(process_control.group_gone(group) for group in groups))
        self.assertTrue(all(process_control.group_gone(group) for group in groups), 'stub group survived cleanup')
        self.temp.cleanup()
        if errors:
            raise errors[0]

    def spec(self, mode='empirical', **changes):
        workspace = self.root / ('workspace-' + str(len(list(self.root.glob('workspace-*')))))
        workspace.mkdir()
        git(workspace, 'init', '-b', 'main')
        disable_git_background_maintenance(workspace)
        git(workspace, 'config', 'user.name', 'fixture')
        git(workspace, 'config', 'user.email', 'fixture@example.invalid')
        (workspace / '.gitignore').write_text('.swarm/\n')
        git(workspace, 'add', '.gitignore')
        git(workspace, 'commit', '-m', 'fixture')
        (workspace / 'agent.py').write_bytes((FIXTURES / 'agents/agent.py').read_bytes())
        (workspace / 'scenario.json').write_bytes((FIXTURES / mode / 'scenario.json').read_bytes())
        scenario = json.loads((workspace / 'scenario.json').read_text())
        brief = (FIXTURES / mode / 'brief.md').read_text()
        spec = {'program_id': 'fixture-program', 'node_id': 'workstream', 'supervisor_id': 'fixture-supervisor',
                'binding': {'role': 'worker', 'family': 'codex', 'effort': 'high', 'backend': 'stub'},
                'brief_text': brief, 'brief_sha256': hashlib.sha256(brief.encode()).hexdigest(),
                'workspace': str(workspace), 'inputs': [],
                'obligations': [{'artifact_id': a['artifact_id'], 'path': a['path']} for s in scenario['steps'] for a in s['artifacts']],
                'envelope': {'max_tokens': None, 'max_spend_usd': None},
                'limits': {'stall_after_seconds': 30, 'checkpoint_due_seconds': None, 'max_attempts': 3, 'term_grace_seconds': 0.15},
                'lease': {'repo': str(workspace), 'remote': None, 'ttl_seconds': 60}, 'strict': True,
                'isolation': 'none', 'confinement_evidence': None,
                'profile': json.loads((FIXTURES / mode / 'profile.json').read_text())}
        spec.update(changes)
        return spec

    def scenario(self, spec, **changes):
        path = Path(spec['workspace']) / 'scenario.json'
        scenario = json.loads(path.read_text())
        scenario.update(changes)
        path.write_text(json.dumps(scenario))
        return scenario

    def create(self, spec=None, **kwargs):
        session = Session.create(spec or self.spec(), self.state, **kwargs)
        self.sessions.append(session)
        return session

    def finish(self, session):
        result = run_to_completion(session)
        self.pids.update(a['pid'] for a in result['attempts'] if a.get('pid'))
        return result

    def assert_code(self, code, fn):
        with self.assertRaises(SessionError) as caught:
            fn()
        self.assertEqual(caught.exception.code, code)

    def first_checkpoint(self, session):
        wait_for(lambda: any(e['kind'] == 'checkpoint' for e in session.ledger()), tick=session.poll)

    def kill(self, session):
        os.killpg(session.record['attempts'][-1]['pgid'], signal.SIGKILL)
        wait_for(lambda: session.record['state'] != 'running', tick=session.poll)
        self.assertEqual(session.record['state'], 'interrupted')


class SessionsTest(SessionFixture):
    def test_native_process_records_and_legacy_recovery(self):
        spec = self.spec(obligations=[])
        self.scenario(spec, steps=[], hang=True, note=True)
        session = self.create(spec)
        session.start()
        attempt = session.record['attempts'][-1]
        self.assertEqual(attempt['process_started'], process_control.identity(attempt['pid']))
        self.assertEqual(session.record['supervisor']['process_started'], process_control.identity(os.getpid()))
        gone = subprocess.Popen([sys.executable, '-B', '-c', 'pass'])
        gone.wait(timeout=DEADLINE)
        legacy = Session.load(self.state, session.session_id)
        self.sessions.append(legacy)
        legacy.record['supervisor']['pid'] = gone.pid
        legacy.record['supervisor']['process_started'] = 'legacy ps start'
        legacy.record['attempts'][-1]['process_started'] = 'legacy ps start'
        legacy.record['attempts'][-1].pop('group_identities', None)
        with mock.patch.object(process_control.os, 'killpg', wraps=os.killpg) as send:
            self.assertEqual(legacy.recover()['state'], 'interrupted')
        send.assert_not_called()
        self.assertTrue(alive(attempt['pid']))
        self.assert_code('process_group_not_gone', legacy.release)
        events = [json.loads(line) for line in (legacy.session_dir / 'events.jsonl').read_text().splitlines()]
        self.assertTrue(any(event['event'] == 'orphan_process_unconfirmed' for event in events))
        session.terminate('legacy fixture cleanup')
        # Both objects observed the same claim; only the current holder releases it.
        session.record['lease']['held'] = False
        legacy.release()

    def test_supervisor_inspects_without_process_tools(self):
        tree = ast.parse(Path(sessions_module.__file__).read_text())
        self.assertFalse(any(isinstance(node, ast.Constant) and node.value == 'ps' for node in ast.walk(tree)))
        self.assertFalse({'_started', '_matches', '_group_alive'} &
                         {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)})
        for function in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
            for call in (node for node in ast.walk(function) if isinstance(node, ast.Call)):
                if isinstance(call.func, ast.Attribute) and ast.unparse(call.func) == 'subprocess.run':
                    self.assertEqual(function.name, '_git')
                    self.assertEqual(ast.literal_eval(call.args[0].elts[0]), 'git')
                if isinstance(call.func, ast.Attribute) and ast.unparse(call.func) == 'subprocess.Popen':
                    self.assertEqual(function.name, '_launch')

    def test_modes_complete(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                stored = []
                session = self.create(self.spec(mode), checkpoint_sink=lambda p, a, h: stored.append((a, h)))
                result = self.finish(session)
                self.assertEqual(result['state'], 'complete')
                checkpoints = [e for e in session.ledger() if e['kind'] == 'checkpoint']
                self.assertEqual(len(checkpoints), 2)
                self.assertEqual(len({e['step'] for e in checkpoints}), 2)
                for entry in checkpoints:
                    for artifact in entry['artifacts']:
                        file = Path(result['workspace']) / artifact['path']
                        self.assertEqual(artifact['sha256'], hashlib.sha256(file.read_bytes()).hexdigest())
                        self.assertEqual(artifact['size_bytes'], file.stat().st_size)
                        self.assertTrue(artifact['stored'])
                self.assertTrue(all(o['met'] for o in result['obligations']))
                self.assertEqual(len(stored), len(result['obligations']))
                self.assertEqual(result['binding']['family_requested'], 'codex')
                self.assertEqual(result['binding']['effort_requested'], 'high')
                self.assertEqual(result['binding']['role'], 'worker')
                self.assertIsNone(result['binding']['resolved_model'])
                self.assertIsNone(result['binding']['resolved_effort'])
                self.assertTrue((session.session_dir / 'attempts/1/progress.jsonl').is_file())
                self.assertNotIn('fixture-program/workstream', swarm_claims.read_claims(Path(result['workspace']), 'absent'))

    def test_modes_kill_and_resume(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                spec = self.spec(mode)
                self.scenario(spec, pause_after_first=15)
                session = self.create(spec)
                session.start()
                self.first_checkpoint(session)
                self.kill(session)
                session = Session.load(self.state, session.session_id)
                self.sessions.append(session)
                session.resume()
                self.assertEqual(self.finish(session)['state'], 'complete')
                counts = [json.loads(l)['step'] for l in (session.workspace / 'executions.jsonl').read_text().splitlines()]
                self.assertEqual(len(counts), 2)
                self.assertEqual(len(set(counts)), 2)
                self.assertEqual(len([e for e in session.ledger() if e['kind'] == 'checkpoint']), 2)
                resume = json.loads((session.exchange_dir / 'resume.json').read_text())
                self.assertEqual(len(resume['steps_done']), 1)
                self.assertEqual(resume['attempt'], 2)

    def test_changed_and_missing_checkpoints_are_lost(self):
        for missing in (False, True):
            with self.subTest(missing=missing):
                spec = self.spec()
                self.scenario(spec, pause_after_first=15)
                session = self.create(spec)
                session.start()
                self.first_checkpoint(session)
                self.kill(session)
                artifact = session.ledger()[0]['artifacts'][0]
                path = session.workspace / artifact['path']
                if missing:
                    path.unlink()
                else:
                    path.write_text('tampered')
                session.resume()
                self.assertEqual(self.finish(session)['state'], 'complete')
                resume = json.loads((session.exchange_dir / 'resume.json').read_text())
                self.assertEqual(resume['lost'][0]['status'], 'lost')
                self.assertEqual(resume['steps_done'], [])
                executed = [json.loads(l)['step'] for l in (session.workspace / 'executions.jsonl').read_text().splitlines()]
                self.assertEqual(executed.count('derive'), 2)

    def test_stall_activity_reaps_child_and_requires_note(self):
        spec = self.spec()
        spec['limits']['stall_after_seconds'] = 1
        self.scenario(spec, steps=[], note=True, hang=True, child=True)
        session = self.create(spec)
        self.assertEqual(self.finish(session)['state'], 'stalled')
        self.assertFalse(alive(int((session.workspace / 'child.pid').read_text())))
        self.assertTrue(session.record['attempts'][0]['group_gone'])
        escalation = json.loads((session.session_dir / 'escalations.jsonl').read_text().splitlines()[0])
        self.assertTrue(escalation['escalation'])
        self.assertEqual(escalation['clock'], 'activity')
        self.assertFalse(session.record['lease']['held'])
        self.assertEqual(swarm_claims.read_claims(session.workspace, 'absent'), {})
        self.assert_code('operator_note_required', session.resume)
        self.scenario(spec, hang=False, child=False)
        session.resume(operator_note='fixture repaired')
        self.assertEqual(self.finish(session)['state'], 'incomplete')
        self.assertIn('fixture repaired', (session.session_dir / 'events.jsonl').read_text())

    def test_stall_ignoring_term_uses_kill(self):
        spec = self.spec()
        spec['limits']['stall_after_seconds'] = 1
        self.scenario(spec, steps=[], hang=True, note=True, child=True, ignore_term=True)
        session = self.create(spec)
        self.assertEqual(self.finish(session)['state'], 'stalled')
        self.assertEqual(session.record['attempts'][0]['supervisor_signal'], signal.SIGKILL)
        self.assertFalse(alive(int((session.workspace / 'child.pid').read_text())))

    def test_checkpoint_clock_reaps_printing_process(self):
        spec = self.spec()
        spec['limits'].update(stall_after_seconds=3, checkpoint_due_seconds=1)
        self.scenario(spec, steps=[], hang=True, print_forever=True)
        session = self.create(spec)
        self.assertEqual(self.finish(session)['state'], 'stalled')
        self.assertGreater((session.session_dir / 'attempts/1/stdout.log').stat().st_size, 0)
        self.assertEqual(json.loads((session.session_dir / 'escalations.jsonl').read_text().splitlines()[0])['clock'], 'checkpoint')

    def test_token_and_spend_envelopes(self):
        for limit, usage, budget in [('max_tokens', 'total_tokens', 10), ('max_spend_usd', 'cost_usd', 0.1)]:
            with self.subTest(limit=limit):
                spec = self.spec()
                spec['envelope'][limit] = budget
                self.scenario(spec, steps=[], hang=True, usage={usage: budget * 2})
                session = self.create(spec)
                self.assertEqual(self.finish(session)['state'], 'envelope_breached')
                event = json.loads((session.session_dir / 'escalations.jsonl').read_text().splitlines()[0])
                self.assertEqual(event['escalation_class'], 'budget_breach')
                self.assert_code('envelope_exhausted', session.resume)
                self.assert_code('envelope_exhausted', lambda: session.resume(envelope={limit: budget}))
                self.scenario(spec, hang=False)
                session.resume(envelope={limit: budget * 10})
                self.assertEqual(self.finish(session)['state'], 'incomplete')
                self.assertEqual(session.record['usage'][usage], budget * 4)

    def test_zero_exit_incomplete_and_blocked(self):
        spec = self.spec()
        self.scenario(spec, steps=[])
        session = self.create(spec)
        self.assertEqual(self.finish(session)['state'], 'incomplete')
        spec = self.spec()
        self.scenario(spec, blocked='Which input is authoritative?')
        session = self.create(spec)
        self.assertEqual(self.finish(session)['state'], 'blocked')
        event = json.loads((session.session_dir / 'escalations.jsonl').read_text().splitlines()[0])
        self.assertEqual(event['question'], 'Which input is authoritative?')
        self.assertEqual(event['escalation_class'], 'blocked_with_human')
        self.assert_code('operator_note_required', session.resume)

    def test_crash_self_signal_orderly_stop_and_attempt_limit(self):
        for failure in ('crash_attempt', 'self_kill_attempt', 'owner_stop'):
            with self.subTest(failure=failure):
                spec = self.spec()
                self.scenario(spec, **({failure: 1} if failure != 'owner_stop' else {'pause_after_first': 15}))
                session = self.create(spec)
                if failure == 'owner_stop':
                    session.start()
                    self.first_checkpoint(session)
                    session.terminate('owner requested pause')
                else:
                    self.finish(session)
                self.assertEqual(session.record['state'], 'failed' if failure == 'crash_attempt' else 'interrupted')
                session.resume()
                self.assertEqual(self.finish(session)['state'], 'complete')
        spec = self.spec()
        spec['limits']['max_attempts'] = 1
        self.scenario(spec, exitcode=9)
        session = self.create(spec)
        self.assertEqual(self.finish(session)['state'], 'failed')
        self.assert_code('attempts_exhausted', session.resume)

    def test_progress_is_untrusted_and_partial_line_waits(self):
        spec = self.spec()
        self.scenario(spec, steps=[], hang=True)
        session = self.create(spec)
        session.start()
        outside = self.root / 'outside'
        outside.write_text('outside')
        (session.workspace / 'link').symlink_to(outside)
        good = session.workspace / 'good'
        good.write_text('evidence')
        path = session.exchange_dir / 'progress.jsonl'
        base = {'seq': 1, 'kind': 'checkpoint', 'step': 'one', 'summary': 'evidence'}
        entries = [dict(base, seq=2), dict(base, kind='alien'), 'invalid json', 'x' * 65537]
        for value in ('../outside', str(outside), 'link', 'missing'):
            entries.append(dict(base, artifacts=[{'artifact_id': 'bad', 'path': value}]))
        path.write_text(''.join((v if isinstance(v, str) else json.dumps(v)) + '\n' for v in entries))
        session.poll()
        self.assertEqual(session.record['rejected_entries'], 8)
        self.assertEqual(session.ledger(), [])
        good_entry = dict(base, artifacts=[{'artifact_id': 'good', 'path': 'good', 'sha256': 'forged'}])
        line = json.dumps(good_entry)
        with path.open('a') as f:
            f.write(line[:20])
        session.poll()
        self.assertEqual(session.ledger(), [])
        with path.open('a') as f:
            f.write(line[20:] + '\n')
        session.poll()
        self.assertEqual(len(session.ledger()), 1)
        self.assertEqual(session.ledger()[0]['artifacts'][0]['sha256'], hashlib.sha256(b'evidence').hexdigest())
        rejected = [json.loads(l) for l in (session.session_dir / 'events.jsonl').read_text().splitlines() if json.loads(l)['event'] == 'progress_rejected']
        self.assertEqual(len(rejected), 8)
        self.assertEqual({e['reason'] for e in rejected}, {'invalid_seq', 'unknown_kind', 'invalid_json', 'line_too_large', 'artifact_path_forbidden', 'artifact_missing'})

    def test_checkpoint_mutation_before_exit_is_incomplete(self):
        spec = self.spec()
        self.scenario(spec, pause_after_first=1)
        session = self.create(spec)
        session.start()
        self.first_checkpoint(session)
        (session.workspace / session.ledger()[0]['artifacts'][0]['path']).write_text('changed')
        self.assertEqual(self.finish(session)['state'], 'incomplete')
        self.assertEqual(session.record['attempts'][0]['returncode'], 0)

    def test_lease_exclusion_renewal_and_loss(self):
        spec = self.spec()
        session = self.create(spec)
        other = copy.deepcopy(spec)
        self.assert_code('lease_held', lambda: self.create(other))
        session.start()
        self.assertEqual(self.finish(session)['state'], 'complete')
        # Isolate short-TTL renewal from the unrelated second-claim setup.
        spec = self.spec()
        spec['lease']['ttl_seconds'] = 2
        self.scenario(spec, hang=True)
        session = self.create(spec)
        session.start()
        launch_lease_id = session.record['lease']['lease_id']
        started = time.monotonic()
        wait_for(lambda: time.monotonic() - started >= spec['lease']['ttl_seconds'] and
                 session.record['lease']['lease_id'] > launch_lease_id, tick=session.poll)
        session.terminate('renewal observed past TTL')
        self.assertFalse(session.record['lease']['held'])
        spec = self.spec()
        self.scenario(spec, steps=[], hang=True)
        session = self.create(spec)
        session.start()
        git(session.workspace, 'update-ref', '-d', session.record['lease']['ref'])
        wait_for(lambda: session.record['state'] != 'running', tick=session.poll)
        self.assertEqual(session.record['state'], 'lease_lost')
        self.assertFalse(alive(session.record['attempts'][0]['pid']))

    def test_namespaced_claim_primitives_local_and_named_remote(self):
        for remote_enabled in (False, True):
            with self.subTest(remote=remote_enabled):
                spec = self.spec()
                repo = Path(spec['workspace'])
                bare = self.root / ('remote-' + str(remote_enabled))
                subprocess.run(['git', 'init', '--bare', str(bare)], check=True, capture_output=True)
                disable_git_background_maintenance(bare)
                git(repo, 'remote', 'add', 'named', str(bare))
                remote = 'named' if remote_enabled else 'not-configured'
                key = 'program/node'
                now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
                claim = swarm_claims.claim_task(repo, remote, key, session_id='holder', branch='fixture', ttl_seconds=2, now=now)
                self.assertTrue(claim.ok)
                self.assertEqual(claim.transport, 'remote' if remote_enabled else 'local')
                self.assertEqual(swarm_claims.claim_task(repo, remote, key, session_id='other', branch='fixture').reason, 'claim_exists')
                task = swarm_claims.claim_task(repo, remote, 'T001', session_id='task', branch='fixture', ttl_seconds=2, now=now)
                self.assertTrue(task.ok)
                self.assertEqual(set(swarm_claims.read_claims(repo, remote)), {key, 'T001'})
                renewed = swarm_claims.renew_lease(repo, remote, key, expected_sha=claim.sha, session_id='holder', now=now)
                self.assertTrue(renewed.ok)
                self.assertEqual(renewed.lease_id, 2)
                expired = swarm_claims.reap_expired(repo, remote, now=now + dt.timedelta(seconds=3))
                self.assertEqual({e.task_id for e in expired}, {key, 'T001'})
                refs = git(bare, 'for-each-ref', '--format=%(refname)', 'refs/swarm/claims/')
                self.assertEqual(bool(refs), remote_enabled)
                self.assertTrue(swarm_claims.release_claim(repo, remote, key, expected_sha=renewed.sha, reason='test').ok)
                self.assertTrue(swarm_claims.release_claim(repo, remote, 'T001', expected_sha=task.sha, reason='test').ok)
                self.assertEqual(swarm_claims.read_claims(repo, remote), {})

    def test_expired_creation_takeover_and_superseded_lease(self):
        spec = self.spec()
        repo = Path(spec['workspace'])
        key = spec['program_id'] + '/' + spec['node_id']
        old = swarm_claims.claim_task(repo, 'absent', key, session_id='old', branch='fixture', ttl_seconds=2,
                                      now=dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=4))
        self.assertTrue(old.ok)
        self.scenario(spec, steps=[], hang=True)
        session = self.create(spec)
        self.assertTrue(session.record['lease']['takeover'])
        session.start()
        stolen = swarm_claims.renew_lease(repo, 'absent', key, expected_sha=session.record['lease']['sha'], session_id='replacement')
        self.assertTrue(stolen.ok)
        wait_for(lambda: session.record['state'] != 'running', tick=session.poll)
        self.assertEqual(session.record['state'], 'lease_lost')
        self.assertFalse(alive(session.record['attempts'][0]['pid']))
        self.assertTrue(swarm_claims.release_claim(repo, 'absent', key, expected_sha=stolen.sha, reason='test_cleanup').ok)

    def test_injected_launcher_attempt_cap_and_termination_hook(self):
        spec = self.spec()
        spec['profile']['max_attempt_seconds'] = 1
        spec['profile']['terminate_argv'] = ['{python}', '-c', "from pathlib import Path; Path('terminated.txt').write_text('terminated')"]
        self.scenario(spec, steps=[], hang=True)
        launches = []
        def launcher(**args):
            launches.append({k: v for k, v in args.items() if k != 'env'})
            with args['stdout_path'].open('ab') as out, args['stderr_path'].open('ab') as err:
                return subprocess.Popen(args['argv'], cwd=args['cwd'], env=args['env'], stdin=args['stdin'], stdout=out, stderr=err, start_new_session=True)
        session = self.create(spec, launcher=launcher)
        self.assertEqual(self.finish(session)['state'], 'interrupted')
        self.assertEqual(session.record['attempts'][0]['end_reason'], 'max_attempt_seconds')
        self.assertEqual((session.workspace / 'terminated.txt').read_text(), 'terminated')
        self.assertEqual(len(launches), 1)
        self.assertEqual(launches[0]['stdin'], subprocess.DEVNULL)

    def test_session_named_remote_and_no_implicit_push(self):
        for enabled in (False, True):
            spec = self.spec()
            bare = self.root / ('session-remote-' + str(enabled))
            subprocess.run(['git', 'init', '--bare', str(bare)], check=True, capture_output=True)
            disable_git_background_maintenance(bare)
            git(Path(spec['workspace']), 'remote', 'add', 'origin', str(bare))
            if enabled:
                spec['lease']['remote'] = 'origin'
            session = self.create(spec)
            refs = git(bare, 'for-each-ref', '--format=%(refname)', 'refs/swarm/claims/')
            self.assertEqual(bool(refs), enabled)
            self.assertEqual(session.record['lease']['transport'], 'remote' if enabled else 'local')
            self.assertEqual(self.finish(session)['state'], 'complete')
            self.assertEqual(git(bare, 'for-each-ref', '--format=%(refname)', 'refs/swarm/claims/'), '')

    def cli(self, *args):
        return subprocess.run([sys.executable, str(ROOT / 'scripts/workstream_session.py'), *args],
                              capture_output=True, text=True, timeout=DEADLINE,
                              env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})

    def test_supervisor_kill_recover_and_resume_in_new_process(self):
        spec = self.spec()
        self.scenario(spec, pause_after_first=15)
        spec_path = self.root / 'spec.json'
        spec_path.write_text(json.dumps(spec))
        log = (self.root / 'cli.log').open('w')
        self.addCleanup(log.close)
        proc = subprocess.Popen([sys.executable, str(ROOT / 'scripts/workstream_session.py'), 'run', '--spec', str(spec_path), '--state-dir', str(self.state)],
                                stdout=log, stderr=log, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}, start_new_session=True)
        self.processes.append(proc)
        def checkpointed():
            if proc.poll() is not None:
                raise AssertionError('supervisor exited before checkpoint: ' + (self.root / 'cli.log').read_text())
            for path in self.state.glob('sessions/*/ledger.jsonl'):
                if 'checkpoint' in path.read_text():
                    record = json.loads((path.parent / 'session.json').read_text())
                    if record['attempts'][0]['process_started']:
                        return record['session_id']
            return None
        sid = wait_for(checkpointed)
        proc.kill()
        proc.wait(timeout=DEADLINE)
        recovered = self.cli('recover', '--state-dir', str(self.state), '--session-id', sid)
        self.assertEqual(recovered.returncode, 0, recovered.stderr)
        result = json.loads(recovered.stdout)
        self.assertEqual(result['state'], 'interrupted')
        self.assertTrue(result['lease']['takeover'])
        self.assertFalse(alive(result['attempts'][0]['pid']))
        resumed = self.cli('resume', '--state-dir', str(self.state), '--session-id', sid)
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        result = json.loads(resumed.stdout)
        self.assertEqual(result['state'], 'complete')
        executions = (Path(spec['workspace']) / 'executions.jsonl').read_text().splitlines()
        self.assertEqual(len(executions), 2)
        self.assertEqual(self.cli('status', '--state-dir', str(self.state), '--session-id', sid).returncode, 0)
        self.assertEqual(len(json.loads(self.cli('ledger', '--state-dir', str(self.state), '--session-id', sid).stdout)), 3)
        exported = self.cli('export', '--redacted', '--state-dir', str(self.state), '--session-id', sid)
        self.assertNotIn(str(self.state), exported.stdout)

    def test_recovery_refuses_live_or_unprovable_holder(self):
        spec = self.spec()
        self.scenario(spec, steps=[], hang=True)
        session = self.create(spec)
        session.start()
        before = (session.session_dir / 'session.json').read_bytes()
        self.assert_code('lease_held', lambda: Session.load(self.state, session.session_id).recover())
        self.assertEqual((session.session_dir / 'session.json').read_bytes(), before)
        other = Session.load(self.state, session.session_id)
        other.record['supervisor']['host'] = 'unreachable-host'
        self.assert_code('lease_held', other.recover)
        self.assertEqual((session.session_dir / 'session.json').read_bytes(), before)
        self.assertIsNone(session._process.poll())

    def test_resolved_binding_only_from_tool(self):
        spec = self.spec()
        self.scenario(spec, usage={'input_tokens': 2, 'output_tokens': 3, 'resolved_model': 'stub-model-a', 'resolved_effort': 'stub-effort'})
        session = self.create(spec)
        result = self.finish(session)
        self.assertEqual(result['binding']['resolved_model'], 'stub-model-a')
        self.assertEqual(result['binding']['resolved_effort'], 'stub-effort')
        self.assertEqual(result['binding']['resolved_source'], 'tool_reported')
        self.assertEqual(result['usage']['total_tokens'], 5)

    def test_launch_stdin_environment_and_no_secret_values(self):
        for delivery in ('file', 'stdin', 'argv'):
            with self.subTest(delivery=delivery):
                spec = self.spec()
                spec['profile']['prompt_delivery'] = delivery
                spec['profile']['env_passthrough'] = ['M10_ALLOWED_CANARY']
                self.scenario(spec, stdin=True, environment=True)
                with mock.patch.dict(os.environ, {'M10_ALLOWED_CANARY': 'secret-canary-allowed-728', 'M10_FORBIDDEN_CANARY': 'secret-canary-forbidden-934'}):
                    session = self.create(spec)
                    with mock.patch('workstream_session.subprocess.Popen', wraps=subprocess.Popen) as popen:
                        self.assertEqual(self.finish(session)['state'], 'complete')
                content = (session.workspace / 'stdin.txt').read_text()
                self.assertEqual(content, session.record['rendered_brief'] if delivery == 'stdin' else '')
                names = set(json.loads((session.workspace / 'environment.json').read_text()))
                expected = set(spec['profile']['env_set']) | {'M10_ALLOWED_CANARY'} | {'SWARM_SESSION_' + n for n in ('ID', 'ATTEMPT', 'WORKSPACE', 'BRIEF', 'INPUTS', 'RESUME', 'PROGRESS', 'USAGE')}
                self.assertLessEqual(expected, names)
                self.assertNotIn('M10_FORBIDDEN_CANARY', names)
                self.assertLessEqual(names - expected, OS_INJECTED_ENVIRONMENT_NAMES)
                for file in session.session_dir.rglob('*'):
                    if file.is_file():
                        content = file.read_text()
                        self.assertNotIn('secret-canary-allowed-728', content)
                        self.assertNotIn('secret-canary-forbidden-934', content)
                launch = json.loads((session.session_dir / 'attempts/1/launch.json').read_text())
                self.assertEqual(set(launch), {'argv', 'cwd', 'environment_names'})
                self.assertEqual(set(launch['environment_names']), expected)
                launch_calls = [call for call in popen.call_args_list if call.args and call.args[0] == launch['argv']]
                self.assertEqual(len(launch_calls), 1)
                self.assertEqual(set(launch_calls[0].kwargs['env']), expected)

    def test_creation_refusals(self):
        mutations = [
            ('invalid_profile', lambda s: s['profile']['argv'].append('{unknown}')),
            ('invalid_profile', lambda s: s['profile'].update(argv=[])),
            ('invalid_profile', lambda s: s['profile'].update(backend='codex', argv=['tool', '--model', 'codex'])),
            ('exchange_dir_not_ignored', lambda s: (Path(s['workspace']) / '.gitignore').write_text('')),
            ('confinement_required', lambda s: s.update(isolation='confined')),
            ('confinement_required', lambda s: s.update(isolation='confined', confinement_evidence=str(self.root / 'false.json'))),
            ('envelope_unenforceable', lambda s: (s['envelope'].update(max_tokens=3), s['profile'].update(usage_source='none'))),
            ('lease_required', lambda s: s.update(lease=None)),
        ]
        (self.root / 'false.json').write_text('{"enforced":false}')
        for code, mutate in mutations:
            with self.subTest(code=code):
                spec = self.spec()
                mutate(spec)
                self.assert_code(code, lambda: self.create(spec))
        spec = self.spec()
        self.assert_code('state_dir_in_worktree', lambda: Session.create(spec, Path(spec['workspace']) / '.swarm/state'))

    def test_profile_codex_overrides_and_unknown_placeholders(self):
        profile = self.spec()['profile']
        for arg in ('{family}', '{effort}', '-m', '--model', '--model=codex', '--effort', '--reasoning-effort=high', 'model_reasoning_effort=high'):
            with self.subTest(arg=arg):
                bad = dict(profile, backend='codex', argv=['tool', arg])
                self.assertIn('codex_model_override', [e['code'] for e in validate_profile(bad)])
        for arg in ('{unknown}', '{python.__class__}', '{workspace[0]}', '{python!r}', '{python:>9}'):
            self.assertIn('unknown_placeholder', [e['code'] for e in validate_profile(dict(profile, argv=[arg]))])
        self.assertEqual(validate_profile(profile), [])

    def test_codex_config_model_overrides(self):
        profile = self.spec()['profile']
        for args in (['-c', 'model=stub-model-a'], ['--config', 'model=stub-model-a'],
                     ['--config=model=stub-model-a'], ['-cmodel=stub-model-a'],
                     ['-c', 'model_reasoning_effort=high']):
            with self.subTest(args=args):
                self.assertIn('codex_model_override', [e['code'] for e in validate_profile(
                    dict(profile, backend='codex', argv=['tool', *args]))])

    def test_unexpected_exchange_error_stops_agent(self):
        for operation in ('poll', '_finish', 'resume', 'recover'):
            with self.subTest(operation=operation):
                spec = self.spec()
                self.scenario(spec, steps=[], note=True, hang=True, child=True)
                session = self.create(spec)
                session.start()
                wait_for(lambda: (session.workspace / 'child.pid').exists())
                pid = session.record['attempts'][-1]['pid']
                if operation == 'resume':
                    session.terminate('prepare resume')
                    with mock.patch.object(session, '_surviving', side_effect=RuntimeError('injected')):
                        self.assert_code('supervisor_input_error', session.resume)
                elif operation == 'recover':
                    # A gone supervisor, retaining the real agent identity.
                    gone = subprocess.Popen([sys.executable, '-c', 'pass'])
                    gone.wait()
                    session.record['supervisor']['pid'] = gone.pid
                    with mock.patch.object(session, '_drain', side_effect=RuntimeError('injected')):
                        with self.assertRaisesRegex(RuntimeError, 'injected'):
                            session.recover()
                elif operation == '_finish':
                    with mock.patch.object(session, '_snapshot', side_effect=RuntimeError('injected')):
                        with self.assertRaisesRegex(RuntimeError, 'injected'):
                            session._finish('incomplete', 'incomplete', None)
                else:
                    with mock.patch.object(session, '_ingest', side_effect=RuntimeError('injected')):
                        with self.assertRaisesRegex(RuntimeError, 'injected'):
                            session.poll()
                self.assertEqual(session.record['state'], 'interrupted' if operation == 'resume' else 'failed')
                self.assertFalse(alive(pid))
                self.assertFalse(alive(int((session.workspace / 'child.pid').read_text())))
                rejected = [json.loads(line) for line in (session.session_dir / 'events.jsonl').read_text().splitlines()
                            if json.loads(line).get('reason') == 'supervisor_input_error'
                            and json.loads(line).get('event') == 'progress_rejected']
                self.assertEqual(rejected[-1]['exception_class'], 'RuntimeError')
                self.assertFalse(session.record['lease']['held'])
                self.scenario(spec, hang=False, child=False)
                session.resume()
                self.assertEqual(self.finish(session)['state'], 'incomplete')

    def test_confinement_evidence_and_no_lease_attended(self):
        evidence = self.root / 'confinement.json'
        evidence.write_text('{"enforced":true}')
        spec = self.spec(isolation='confined', confinement_evidence=str(evidence), lease=None, strict=False)
        session = self.create(spec)
        self.assertEqual(self.finish(session)['state'], 'complete')
        self.assertTrue(session.record['confinement']['enforced'])
        self.assertEqual(session.record['confinement']['evidence_sha256'], hashlib.sha256(evidence.read_bytes()).hexdigest())
        self.assertEqual(session.record['lease']['mode'], 'none')

    def test_exit_callback_wakes_far_future_timers(self):
        spec = self.spec()
        spec['limits']['stall_after_seconds'] = 3600
        spec['limits']['checkpoint_due_seconds'] = 3600
        spec['lease']['ttl_seconds'] = 3600
        called = []
        session = self.create(spec, on_exit=lambda sid, rc: called.append((sid, rc)))
        session.start()
        started = time.monotonic()
        # Suppress filesystem scan deadlines too, so this can only wake on process exit.
        watchdog = threading.Timer(DEADLINE, session._wake.set)
        watchdog.daemon = True
        watchdog.start()
        try:
            with mock.patch.object(session, 'next_deadline', side_effect=lambda: time.time() + 3600 if session.record['state'] == 'running' else None):
                self.assertEqual(self.finish(session)['state'], 'complete')
        finally:
            watchdog.cancel()
            watchdog.join(timeout=DEADLINE)
        self.assertLess(time.monotonic() - started, DEADLINE)
        wait_for(lambda: called)
        self.assertEqual(called, [(session.session_id, 0)])

    def test_redaction_and_external_event_journal(self):
        session = self.create()
        value = swarm_events.append_event(session.session_dir, {'event': 'external_probe'}, actor_session='fixture', journal_path=Path('events.jsonl'))
        self.assertEqual(value['event'], 'external_probe')
        self.assertFalse((session.workspace / 'reports').exists())
        exported = export_redacted(session.record, {str(self.root): '<temporary>'})
        content = json.dumps(exported)
        self.assertNotIn(str(self.root), content)
        self.assertNotIn(str(Path.home()), content)
        self.assertNotEqual(exported['workspace'], session.record['workspace'])


class ExchangeInputTest(SessionFixture):
    """Data-boundary tests use an already-exited launcher, never fake live PIDs.

    Process termination and identity are exercised separately by SessionsTest.
    """

    def input_session(self, **changes):
        spec = self.spec(lease=None, strict=False, **changes)
        exited = mock.Mock(pid=None)
        exited.poll.return_value = 0
        exited.returncode = 0
        exited.wait.return_value = 0
        with mock.patch('workstream_session.process_control.identity', return_value=None):
            session = self.create(spec, launcher=mock.Mock(return_value=exited))
            session.start()
        return session

    def rejections(self, session):
        return [entry for line in (session.session_dir / 'events.jsonl').read_text().splitlines()
                if (entry := json.loads(line))['event'] == 'progress_rejected']

    def assert_resumable(self, session):
        session._finish('incomplete', 'fixture_exit', 0)
        self.assertEqual(session.record['state'], 'incomplete')
        with mock.patch.object(session, '_start', return_value=session) as launch:
            session.resume()
        launch.assert_called_once()
        return launch.call_args.args[0]

    def checkpoint(self, session, path='evidence', step='one', artifact_id='output'):
        (session.workspace / path).write_text('evidence')
        entry = {'seq': session.record['attempts'][-1]['expected_seq'], 'kind': 'checkpoint',
                 'step': step, 'summary': 'checkpoint', 'artifacts': [{'artifact_id': artifact_id, 'path': path}]}
        with (session.exchange_dir / 'progress.jsonl').open('a') as stream:
            stream.write(json.dumps(entry) + '\n')
        session._ingest(time.time())

    def test_artifact_self_link_rejected(self):
        session = self.input_session()
        (session.workspace / 'loop').symlink_to('loop')
        (session.exchange_dir / 'progress.jsonl').write_text(json.dumps({
            'seq': 1, 'kind': 'checkpoint', 'step': 'one', 'summary': 'loop',
            'artifacts': [{'artifact_id': 'output', 'path': 'loop'}]}) + '\n')
        session.poll()
        self.assertIn('artifact_path_forbidden', [e['reason'] for e in self.rejections(session)])
        self.assertEqual(session.ledger(), [])
        self.assert_resumable(session)

    def test_checkpoint_replaced_with_link_loop(self):
        session = self.input_session()
        self.checkpoint(session)
        path = session.workspace / 'evidence'
        path.unlink()
        path.symlink_to('evidence')
        payload = self.assert_resumable(session)
        self.assertIn('artifact_path_forbidden', [e['reason'] for e in self.rejections(session)])
        self.assertEqual(payload['steps_done'], [])
        self.assertEqual(payload['lost'][0]['path'], 'evidence')

    def test_hundreds_digit_usage_rejected(self):
        session = self.input_session(envelope={'max_tokens': 10, 'max_spend_usd': None})
        (session.exchange_dir / 'usage.json').write_text('{"total_tokens":' + '9' * 400 + '}')
        session.poll()
        rejected = self.rejections(session)
        self.assertIn('usage_number_out_of_range', [e['reason'] for e in rejected])
        self.assertIsNone(session.record['usage']['total_tokens'])
        self.assertEqual(session.record['envelope']['enforcement'], 'unverifiable')
        self.assert_resumable(session)

    def test_progress_directory_rejected(self):
        session = self.input_session()
        (session.exchange_dir / 'progress.jsonl').mkdir()
        session.poll()
        self.assertIn('progress_not_regular', [e['reason'] for e in self.rejections(session)])
        self.assert_resumable(session)

    def test_unreadable_progress_rejected(self):
        session = self.input_session()
        (session.exchange_dir / 'progress.jsonl').write_text('{}\n')
        real_open = os.open
        def denied(path, *args, **kwargs):
            if path == 'progress.jsonl':
                raise PermissionError('fixture unreadable')
            return real_open(path, *args, **kwargs)
        with mock.patch('workstream_session.os.open', side_effect=denied):
            session.poll()
        self.assertIn('progress_io_error', [e['reason'] for e in self.rejections(session)])
        self.assert_resumable(session)

    def test_recover_handles_same_hostile_inputs(self):
        session = self.input_session()
        self.checkpoint(session)
        path = session.workspace / 'evidence'
        path.unlink()
        path.symlink_to('evidence')
        progress = session.exchange_dir / 'progress.jsonl'
        progress.unlink()
        progress.mkdir()
        (session.exchange_dir / 'usage.json').write_text('{"total_tokens":' + '9' * 400 + '}')
        session._save()
        recovered = Session.load(self.state, session.session_id)
        self.sessions.append(recovered)
        with mock.patch('workstream_session.process_control.identity', return_value=None):
            self.assertEqual(recovered.recover()['state'], 'interrupted')
        reasons = {e['reason'] for e in self.rejections(recovered)}
        self.assertLessEqual({'artifact_path_forbidden', 'progress_not_regular', 'usage_number_out_of_range'}, reasons)
        with mock.patch.object(recovered, '_start', return_value=recovered) as launch:
            recovered.resume()
        launch.assert_called_once()
        self.assertEqual(launch.call_args.args[0]['steps_done'], [])

    def test_unexpected_input_errors_have_terminal_fallback(self):
        for operation, dependency in (('poll', '_ingest'), ('_finish', '_surviving'),
                                      ('resume', '_surviving'), ('recover', '_usage')):
            with self.subTest(operation=operation):
                session = self.input_session()
                if operation == 'resume':
                    session._finish('incomplete', 'fixture_exit', 0)
                with mock.patch.object(session, dependency, side_effect=RuntimeError('unexpected input')), \
                     mock.patch('workstream_session.process_control.identity', return_value=None):
                    if operation == 'resume':
                        self.assert_code('supervisor_input_error', session.resume)
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'unexpected input'):
                            if operation == '_finish':
                                session._finish('incomplete', 'fixture_exit', 0)
                            else:
                                getattr(session, operation)()
                self.assertEqual(session.record['state'], 'incomplete' if operation == 'resume' else 'failed')
                self.assertEqual(self.rejections(session)[-1]['reason'], 'supervisor_input_error')
                self.assertEqual(self.rejections(session)[-1]['exception_class'], 'RuntimeError')
                with mock.patch.object(session, '_start', return_value=session) as launch:
                    session.resume()
                launch.assert_called_once()

    def test_artifact_resolution_errors_and_usage_ranges(self):
        session = self.input_session()
        for exception in (RuntimeError, OSError):
            with self.subTest(exception=exception.__name__):
                with mock.patch('workstream_session.Path.resolve', side_effect=exception('resolution failure')):
                    with self.assertRaises(sessions_module._RejectedInput):
                        session._hash_artifact('artifact')
                self.assertEqual(self.rejections(session)[-1]['reason'], 'artifact_path_forbidden')
        for value in (-1, float('inf'), float('nan'), 2**63, 1.5, 'tokens', [], True):
            with self.subTest(value=value):
                (session.exchange_dir / 'usage.json').write_text(json.dumps({'total_tokens': value}))
                before = session.record['rejected_entries']
                session._usage()
                self.assertEqual(session.record['rejected_entries'], before + 1)
                self.assertIn(self.rejections(session)[-1]['reason'], {'usage_invalid_number', 'usage_number_out_of_range'})
        self.assertIsNone(session.record['usage']['total_tokens'])

    def test_confinement_exchange_input_uses_reader(self):
        spec = self.spec(isolation='confined', lease=None, strict=False)
        path = Path(spec['workspace']) / '.swarm/session/usage.json'
        path.parent.mkdir(parents=True)
        os.mkfifo(path)
        spec['confinement_evidence'] = str(path)
        with mock.patch('workstream_session.process_control.identity', return_value=None):
            self.assert_code('confinement_required', lambda: self.create(spec))
        events = [json.loads(line) for file in self.state.glob('sessions/*/events.jsonl')
                  for line in file.read_text().splitlines()]
        self.assertIn('confinement_not_regular', [e.get('reason') for e in events])
        path.unlink()
        path.write_text('{"enforced":true}')
        with mock.patch('workstream_session.process_control.identity', return_value=None):
            session = self.create(spec)
        self.assertTrue(session.record['confinement']['enforced'])
        self.assertEqual(session.record['confinement']['evidence_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_state_directory_cannot_be_agent_writable(self):
        spec = self.spec(lease=None, strict=False)
        workspace = self.root / 'nongit-workspace'
        workspace.mkdir()
        spec['workspace'] = str(workspace)
        self.assert_code('invalid_spec', lambda: Session.create(spec, workspace / 'state'))
        self.assertFalse((workspace / 'state').exists())
        session = self.input_session()
        session.record['workspace'] = str(self.root)
        session._save()
        self.assert_code('invalid_spec', lambda: Session.load(self.state, session.session_id))

    def test_every_exchange_file_rejects_hostile_objects(self):
        session = self.input_session()
        # Resume is normally absent on attempt one; make it a supervisor-written
        # immutable input for this read-boundary matrix.
        session._write_exchange('resume.json', b'{}\n')
        session.record['attempts'][-1]['exchange_hashes']['resume.json'] = hashlib.sha256(b'{}\n').hexdigest()
        outside = self.root / 'outside'
        outside.write_text('outside')
        objects = ('link', 'link_loop', 'fifo', 'directory', 'oversize', 'not_utf8', 'deep_json', 'huge_number')
        old_handler = signal.getsignal(signal.SIGALRM)
        expired = []
        def alarm(*_):
            expired.append(True)
            raise TimeoutError('hostile-input deadline')
        signal.signal(signal.SIGALRM, alarm)
        try:
            for name in sessions_module.EXCHANGE_NAMES:
                path = session.exchange_dir / name
                original = path.read_bytes() if path.exists() else None
                for hostile in objects:
                    with self.subTest(name=name, hostile=hostile):
                        if path.exists() or path.is_symlink():
                            path.unlink()
                        if hostile == 'link':
                            path.symlink_to(outside)
                        elif hostile == 'link_loop':
                            path.symlink_to(name)
                        elif hostile == 'fifo':
                            os.mkfifo(path)
                        elif hostile == 'directory':
                            path.mkdir()
                        elif hostile == 'oversize':
                            with path.open('wb') as stream:
                                stream.truncate(sessions_module.MAX_EXCHANGE_BYTES + 1)
                        elif hostile == 'not_utf8':
                            path.write_bytes(b'\xff\n')
                        elif hostile == 'deep_json':
                            path.write_bytes(b'[' * 2000 + b'0' + b']' * 2000 + b'\n')
                        else:
                            path.write_text(('{"total_tokens":' + '9' * 400 + '}\n') if name == 'usage.json' else '9' * 400 + '\n')
                        before = session.record['rejected_entries']
                        started = time.monotonic()
                        signal.setitimer(signal.ITIMER_REAL, DEADLINE)
                        try:
                            session._ingest(time.time())
                            session._usage()
                            session._snapshot()
                        finally:
                            signal.setitimer(signal.ITIMER_REAL, 0)
                            if path.is_dir() and not path.is_symlink():
                                path.rmdir()
                            else:
                                path.unlink()
                        self.assertFalse(expired, 'a hostile read hit its alarm')
                        self.assertLess(time.monotonic() - started, DEADLINE)
                        self.assertGreater(session.record['rejected_entries'], before)
                        self.assertTrue(all(e['reason'] for e in self.rejections(session)))
                        if original is not None:
                            path.write_bytes(original)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
        self.assertEqual(outside.read_text(), 'outside')

    def test_workspace_reads_are_centralized(self):
        import ast
        import re
        source = (ROOT / 'scripts/workstream_session.py').read_text()
        # Grep source for direct opens/reads of named exchange paths. AST checks
        # below also catch the earlier alias pattern: source = exchange/path;
        # source.open(...).
        self.assertEqual(re.findall(r'(?:exchange_dir|brief_path|resume_path)[^\n]*\.(?:open|read_bytes|read_text)\(', source), [])
        tree = ast.parse(source)
        session = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Session')
        for method in session.body:
            if not isinstance(method, ast.FunctionDef):
                continue
            tainted = {'self.exchange_dir', 'self.workspace'}
            assignments = [n for n in ast.walk(method) if isinstance(n, ast.Assign)]
            for _ in assignments:
                for assignment in assignments:
                    if any(name in ast.unparse(assignment.value) for name in tainted):
                        tainted.update(ast.unparse(target) for target in assignment.targets)
            for call in (n for n in ast.walk(method) if isinstance(n, ast.Call)):
                if isinstance(call.func, ast.Attribute) and call.func.attr in {'open', 'read_bytes', 'read_text'}:
                    receiver = ast.unparse(call.func.value)
                    if method.name != '_read_workspace':
                        self.assertFalse(any(name in receiver for name in tainted), (method.name, receiver))
                if isinstance(call.func, ast.Attribute) and ast.unparse(call.func) == 'os.open' and method.name != '_read_workspace':
                    if method.name not in {'_workspace_parent', '_remove_exchange_tree'}:
                        self.assertNotIn('O_RDONLY', ast.unparse(call), method.name)
        reader = ast.get_source_segment(source, next(n for n in session.body if isinstance(n, ast.FunctionDef) and n.name == '_read_workspace'))
        for required in ('O_NOFOLLOW', 'O_NONBLOCK', 'fstat', 'S_ISREG', 'limit'):
            self.assertIn(required, reader)

    def test_planted_temporary_links_do_not_write_target(self):
        session = self.input_session()
        self.assert_resumable(session)
        target = self.root / 'target'
        target.write_text('unchanged')
        for name in ('inputs.json.tmp', 'resume.json.tmp', 'inputs.json', 'resume.json', 'brief.md'):
            path = session.exchange_dir / name
            path.unlink(missing_ok=True)
            path.symlink_to(target)
        with mock.patch('workstream_session.process_control.identity', return_value=None):
            session.resume()
        self.assertEqual(target.read_text(), 'unchanged')
        self.assertFalse((session.exchange_dir / 'inputs.json').is_symlink())
        self.assertFalse((session.exchange_dir / 'resume.json').is_symlink())

    def test_enforcement_recomputed_without_new_usage(self):
        session = self.input_session(envelope={'max_tokens': 10, 'max_spend_usd': None})
        (session.exchange_dir / 'usage.json').write_text('{"total_tokens":1}')
        session._usage()
        self.assertEqual(session.record['envelope']['enforcement'], 'enforced')
        session._finish('incomplete', 'fixture_exit', 0)
        with mock.patch('workstream_session.process_control.identity', return_value=None):
            session.resume()
        self.assertEqual(session.record['envelope']['enforcement'], 'unverifiable')
        session._usage()
        session._finish('incomplete', 'fixture_exit', 0)
        self.assertEqual(session.record['envelope']['enforcement'], 'unverifiable')
        other = self.input_session()
        (other.exchange_dir / 'usage.json').write_text('{"total_tokens":1}')
        other._usage()
        self.assertEqual(other.record['envelope']['enforcement'], 'not_enforced')
        other._finish('incomplete', 'fixture_exit', 0)
        with mock.patch('workstream_session.process_control.identity', return_value=None):
            other.resume(envelope={'max_tokens': 10})
        self.assertEqual(other.record['envelope']['enforcement'], 'unverifiable')
        (other.exchange_dir / 'usage.json').write_text('{"total_tokens":1}')
        other._usage()
        self.assertEqual(other.record['envelope']['enforcement'], 'enforced')

    def test_held_lease_is_cas_checked_before_launch(self):
        for resume in (False, True):
            with self.subTest(resume=resume):
                spec = self.spec()
                spec['lease']['ttl_seconds'] = 2
                with mock.patch('workstream_session.process_control.identity', return_value=None):
                    session = self.create(spec)
                if resume:
                    session.record['state'] = 'incomplete'
                old = session.record['lease']['sha']
                key = 'fixture-program/workstream'
                expired = swarm_claims.renew_lease(session.workspace, 'absent', key, expected_sha=old,
                    session_id=session.session_id, now=dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=4))
                self.assertTrue(expired.ok)
                session.record['lease'].update(sha=expired.sha, lease_id=expired.lease_id)
                with mock.patch('workstream_session.process_control.identity', return_value=None):
                    replacement = self.create(session.spec)
                self.assertTrue(replacement.record['lease']['takeover'])
                session.exchange_dir.mkdir(parents=True)
                marker = session.exchange_dir / 'progress.jsonl'
                marker.write_text('do not delete')
                with mock.patch.object(session, 'launcher') as launch:
                    self.assert_code('lease_lost', session.resume if resume else session.start)
                launch.assert_not_called()
                self.assertEqual(session.record['state'], 'lease_lost')
                self.assertEqual(marker.read_text(), 'do not delete')
                self.assertEqual(swarm_claims.read_claims(session.workspace, 'absent')[key].sha, replacement.record['lease']['sha'])
                replacement.release()
                self.assertNotIn(key, swarm_claims.read_claims(session.workspace, 'absent'))

    def test_progress_truncation_recorded_once(self):
        session = self.input_session()
        path = session.exchange_dir / 'progress.jsonl'
        line = json.dumps({'seq': 1, 'kind': 'note', 'step': 'one', 'summary': 'one'}) + '\n'
        path.write_text(line)
        session._ingest(time.time())
        path.write_text('')
        for _ in range(3):
            session._ingest(time.time())
        self.assertEqual([e['reason'] for e in self.rejections(session)], ['progress_truncated'])
        path.write_text(line + line.replace('"seq": 1', '"seq": 2'))
        session._ingest(time.time())
        path.write_text('')
        session._ingest(time.time())
        session._ingest(time.time())
        self.assertEqual([e['reason'] for e in self.rejections(session)], ['progress_truncated', 'progress_truncated'])

    def test_checkpoint_identity_includes_path(self):
        session = self.input_session()
        self.checkpoint(session, path='first', step='first_step')
        self.checkpoint(session, path='second', step='second_step')
        (session.workspace / 'first').unlink()
        payload = self.assert_resumable(session)
        self.assertEqual([c['path'] for c in payload['checkpoints']], ['second'])
        self.assertEqual([c['path'] for c in payload['lost']], ['first'])
        self.assertEqual(payload['steps_done'], ['second_step'])
        self.assertEqual(len(session._checkpoints()), 2)

    def test_export_redacts_unresolved_roots_everywhere(self):
        session = self.input_session()
        alias = self.root / 'workspace-alias'
        alias.symlink_to(session.workspace, target_is_directory=True)
        state_alias = self.root / 'state-alias'
        state_alias.symlink_to(session.state_dir, target_is_directory=True)
        record = copy.deepcopy(session.record)
        record['spec']['lease'] = {'repo': str(alias)}
        record['spec']['confinement_evidence'] = str(alias / 'evidence.json')
        record['spec']['inputs'] = [{'path': str(alias / 'input')}]
        record['unresolved_roots']['state_dir'] = str(state_alias)
        record['other_path'] = str(state_alias / 'session.json')
        exported = json.dumps(export_redacted(record, {}))
        for root in (alias, state_alias, session.workspace, session.state_dir):
            self.assertNotIn(str(root), exported)
        self.assertIn('<workspace>/input', exported)
        self.assertIn('<state_dir>/session.json', exported)


class SessionRoundTwoTest(SessionFixture):
    def rejected(self, session):
        return [e for line in (session.session_dir / 'events.jsonl').read_text().splitlines()
                if (e := json.loads(line))['event'] == 'progress_rejected']

    def boundary_session(self, **changes):
        # Data-only tests do not need process inspection; the function under test
        # always runs. Launch/resume and cleanup tests below use real processes.
        spec = self.spec(lease=None, strict=False, **changes)
        exited = mock.Mock(pid=None)
        exited.poll.return_value = 0
        exited.returncode = 0
        exited.wait.return_value = 0
        with mock.patch('workstream_session.process_control.identity', return_value=None):
            session = self.create(spec, launcher=mock.Mock(return_value=exited))
            session.start()
        return session

    def test_round2_resume_clears_every_exchange_object(self):
        for name in (*sessions_module.EXCHANGE_NAMES, 'session-file'):
            with self.subTest(name=name):
                spec = self.spec()
                self.scenario(spec, crash_attempt=1)
                session = self.create(spec)
                self.assertEqual(self.finish(session)['state'], 'failed')
                prior = copy.deepcopy(session.record['attempts'][0])
                exit_bytes = (session.session_dir / 'attempts/1/exit.json').read_bytes()
                outside = self.root / 'untouched'
                outside.write_text('untouched')
                if name == 'session-file':
                    session.exchange_dir.rename(session.workspace / 'old-exchange')
                    session.exchange_dir.write_text('planted')
                else:
                    path = session.exchange_dir / name
                    path.unlink(missing_ok=True)
                    path.mkdir()
                    (path / 'nested').mkdir()
                    (path / 'nested/link').symlink_to(outside)
                session.resume()
                self.assertEqual(self.finish(session)['state'], 'complete')
                self.assertEqual(len(session.record['attempts']), 2)
                # Resume may ingest final bytes, but must not rewrite exit facts.
                for key in ('returncode', 'signal', 'end_reason', 'ended_at_utc'):
                    self.assertEqual(session.record['attempts'][0][key], prior[key])
                self.assertEqual((session.session_dir / 'attempts/1/exit.json').read_bytes(), exit_bytes)
                self.assertEqual(outside.read_text(), 'untouched')

    def test_round2_preparation_failure_raises_without_settling(self):
        session = self.boundary_session()
        session._finish('incomplete', 'fixture_exit', 0)
        prior = copy.deepcopy(session.record['attempts'][-1])
        exit_bytes = (session._attempt_dir() / 'exit.json').read_bytes()
        with mock.patch('workstream_session.process_control.identity', return_value=None), \
             mock.patch('workstream_session.os.rename', side_effect=OSError('cannot prepare')):
            self.assert_code('exchange_prepare_failed', session.resume)
        self.assertEqual(session.record['attempts'][-1], prior)
        self.assertEqual(session.record['state'], 'incomplete')
        self.assertEqual((session._attempt_dir() / 'exit.json').read_bytes(), exit_bytes)

    def test_round2_start_clears_session_file(self):
        spec = self.spec()
        session = self.create(spec)
        session.exchange_dir.parent.mkdir()
        session.exchange_dir.write_text('planted')
        self.assertEqual(self.finish(session)['state'], 'complete')

    def test_round2_handler_kills_before_failed_state_writes(self):
        spec = self.spec()
        self.scenario(spec, steps=[], note=True, hang=True, child=True)
        session = self.create(spec)
        session.start()
        wait_for(lambda: (session.workspace / 'child.pid').exists())
        pid = session._process.pid
        session.spec['profile']['terminate_argv'] = ['{workspace}/missing-hook']
        journal_while_alive = []
        def denied_event(*args, **kwargs):
            if alive(pid):
                journal_while_alive.append(args)
            raise OSError('disk full')
        with mock.patch.object(session, '_ingest', side_effect=RuntimeError('input')), \
             mock.patch.object(session, '_event', side_effect=denied_event), \
             mock.patch.object(session, '_save', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(RuntimeError, 'input'):
                session.poll()
        self.assertFalse(alive(pid))
        self.assertFalse(alive(int((session.workspace / 'child.pid').read_text())))
        self.assertEqual(journal_while_alive, [])
        self.assertTrue(session.record['attempts'][-1]['group_gone'])

    def test_round2_release_failure_preserves_complete(self):
        session = self.create()
        with mock.patch('workstream_session.release_claim', side_effect=OSError('release failed')):
            with self.assertRaises(OSError):
                self.finish(session)
        self.assertEqual(session.record['state'], 'complete')
        self.assertTrue(all(o['met'] for o in session.record['obligations']))
        saved = json.loads((session.session_dir / 'session.json').read_text())
        self.assertEqual(saved['state'], 'complete')
        exit_bytes = (session._attempt_dir() / 'exit.json').read_bytes()
        session._input_error(RuntimeError('late error'))
        self.assertEqual(session.record['state'], 'complete')
        self.assertTrue(all(o['met'] for o in session.record['obligations']))
        self.assertEqual((session._attempt_dir() / 'exit.json').read_bytes(), exit_bytes)

    def test_round2_fallback_preserves_stricter_states_and_resume_gates(self):
        for state in ('stalled', 'blocked', 'envelope_breached', 'lease_lost'):
            for dependency in ('_surviving', '_snapshot'):
                with self.subTest(state=state, dependency=dependency):
                    session = self.boundary_session()
                    with mock.patch.object(session, dependency, side_effect=RuntimeError('input')):
                        with self.assertRaisesRegex(RuntimeError, 'input'):
                            session._finish(state, state, 0)
                    self.assertEqual(session.record['state'], state)
                    self.assertEqual(session.record['attempts'][-1]['input_error'], 'RuntimeError')
                    if state in ('stalled', 'blocked'):
                        self.assert_code('operator_note_required', session.resume)
                    elif state == 'envelope_breached':
                        self.assert_code('envelope_exhausted', session.resume)
                    else:
                        self.assert_code('invalid_state', session.resume)

    def test_round2_export_never_resolves_agent_strings(self):
        for value in ('/\x00', '/\ud800'):
            with self.subTest(value=repr(value)):
                session = self.boundary_session()
                (session.exchange_dir / 'usage.json').write_text(json.dumps({
                    'resolved_model': value, 'resolved_effort': value}))
                session._usage()
                record = copy.deepcopy(session.record)
                record['attempts'][-1]['question'] = value
                real_resolve = Path.resolve
                def checked(path, *args, **kwargs):
                    self.assertNotIn(value, str(path), 'agent path was probed')
                    return real_resolve(path, *args, **kwargs)
                with mock.patch('workstream_session.Path.resolve', autospec=True, side_effect=checked):
                    result = export_redacted(record, {})
                self.assertEqual(result['binding']['resolved_model'], value)
                self.assertEqual(result['attempts'][-1]['question'], value)

    def test_round2_reported_strings_are_bounded_and_marked(self):
        session = self.boundary_session()
        huge = 'x' * (4096 + 100)
        (session.exchange_dir / 'usage.json').write_text(json.dumps({
            'resolved_model': huge, 'resolved_effort': huge}))
        session._usage()
        for key in ('resolved_model', 'resolved_effort'):
            self.assertLessEqual(len(session.record['binding'][key]), 4096)
            self.assertTrue(session.record['binding'][key].endswith('[truncated]'))
            self.assertTrue(session.record['binding'][key + '_truncated'])
        (session.exchange_dir / 'progress.jsonl').write_text(json.dumps({
            'seq': 1, 'kind': 'blocked', 'step': 'one', 'summary': huge, 'question': huge}) + '\n')
        session._ingest(time.time())
        entry = session.ledger()[-1]
        self.assertEqual(entry['truncated_fields'], ['summary', 'question'])
        self.assertLessEqual(len(session.record['attempts'][-1]['question']), 4096)

    def test_round2_progress_past_old_cap_accepts_later_done(self):
        session = self.boundary_session(obligations=[])
        path = session.exchange_dir / 'progress.jsonl'
        # One oversized line spans multiple windows and is rejected only once.
        with path.open('wb') as stream:
            stream.write(b'x' * (4 * 1024 * 1024 + 200))
        session._ingest(time.time())
        with path.open('ab') as stream:
            stream.write(b'\n' + json.dumps({'seq': 1, 'kind': 'note', 'step': 'later',
                'summary': 'after old cap'}).encode() + b'\n')
        session._ingest(time.time())
        with path.open('ab') as stream:
            stream.write(json.dumps({'seq': 2, 'kind': 'done', 'step': 'finish', 'summary': 'done'}).encode() + b'\n')
        observed = []
        real_read = os.read
        def bounded(fd, count):
            observed.append(count)
            return real_read(fd, count)
        with mock.patch('workstream_session.os.read', side_effect=bounded):
            session._ingest(time.time())
        self.assertEqual([e['kind'] for e in session.ledger()], ['note', 'done'])
        self.assertLess(max(observed), 1024)
        self.assertEqual([e['reason'] for e in self.rejected(session)], ['line_too_large'])
        self.assertTrue(session.record['attempts'][-1]['done'])
        session.handle_exit(0)
        self.assertEqual(session.record['state'], 'complete')

    def test_round2_sparse_artifact_past_old_cap_and_configured_limit(self):
        session = self.boundary_session(obligations=[{'artifact_id': 'large', 'path': 'large'}])
        size = 64 * 1024 * 1024 + 1
        path = session.workspace / 'large'
        with path.open('wb') as stream:
            stream.truncate(size)
        entry = {'seq': 1, 'kind': 'checkpoint', 'step': 'large', 'summary': 'sparse',
                 'artifacts': [{'artifact_id': 'large', 'path': 'large'}]}
        (session.exchange_dir / 'progress.jsonl').write_text(json.dumps(entry) + '\n' + json.dumps({
            'seq': 2, 'kind': 'done', 'step': 'finish', 'summary': 'done'}) + '\n')
        reads = []
        real_read = os.read
        def bounded(fd, count):
            reads.append(count)
            return real_read(fd, count)
        with mock.patch('workstream_session.os.read', side_effect=bounded):
            session._ingest(time.time())
            session.handle_exit(0)
        self.assertEqual(session.record['state'], 'complete')
        self.assertTrue(session.record['obligations'][0]['met'])
        self.assertEqual(session.ledger()[0]['artifacts'][0]['size_bytes'], size)
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        self.assertEqual(session.ledger()[0]['artifacts'][0]['sha256'], digest.hexdigest())
        self.assertLessEqual(max(reads), 1024 * 1024)
        session.spec['limits']['max_artifact_bytes'] = size - 1
        with self.assertRaises(sessions_module._RejectedInput):
            session._hash_artifact('large')
        self.assertEqual(self.rejected(session)[-1]['reason'], 'artifact_max_artifact_bytes_exceeded')
        session.spec['limits']['max_artifact_bytes'] = size
        self.assertEqual(session._hash_artifact('large')[1], digest.hexdigest())

    def test_round2_reader_rejections_are_deduplicated_by_object(self):
        session = self.boundary_session()
        for name, kind in (('progress.jsonl', 'progress'), ('usage.json', 'usage')):
            for hostile in ('fifo', 'directory', 'link', 'oversize'):
                with self.subTest(name=name, hostile=hostile):
                    path = session.exchange_dir / name
                    path.unlink(missing_ok=True)
                    if hostile == 'fifo':
                        os.mkfifo(path)
                    elif hostile == 'directory':
                        path.mkdir()
                    elif hostile == 'link':
                        path.symlink_to(self.root / 'missing')
                    else:
                        with path.open('wb') as stream:
                            stream.truncate(4 * 1024 * 1024 + 1)
                    before = len(self.rejected(session))
                    for _ in range(4):
                        session._ingest(time.time()) if kind == 'progress' else session._usage()
                    # Large progress is legal: a single long line is skipped once.
                    self.assertEqual(len(self.rejected(session)), before + 1)
                    if hostile == 'fifo':
                        real_open = os.open
                        def denied(raw, *args, **kwargs):
                            if raw == name:
                                raise PermissionError('fixture unreadable')
                            return real_open(raw, *args, **kwargs)
                        with mock.patch('workstream_session.os.open', side_effect=denied):
                            session._ingest(time.time()) if kind == 'progress' else session._usage()
                        session._ingest(time.time()) if kind == 'progress' else session._usage()
                        self.assertEqual(len(self.rejected(session)), before + 2)
                        before += 1
                    old = session.exchange_dir / (name + '.old')
                    path.rename(old)
                    if hostile == 'directory':
                        path.mkdir()
                    elif hostile == 'fifo':
                        os.mkfifo(path)
                    elif hostile == 'link':
                        path.symlink_to(self.root / 'other-missing')
                    else:
                        with path.open('wb') as stream:
                            stream.truncate(4 * 1024 * 1024 + 1)
                    session._ingest(time.time()) if kind == 'progress' else session._usage()
                    if hostile != 'oversize' or kind != 'progress':
                        self.assertEqual(len(self.rejected(session)), before + 2)
                    if path.is_dir():
                        path.rmdir()
                        old.rmdir()
                    else:
                        path.unlink()
                        old.unlink()

    def test_round2_confinement_resolves_caller_links_before_reading(self):
        for internal in (False, True):
            with self.subTest(internal=internal):
                spec = self.spec(isolation='confined', lease=None, strict=False)
                parent = Path(spec['workspace']) if internal else self.root
                target = parent / 'evidence.json'
                target.write_text('{"enforced":true}')
                alias = self.root / ('alias-' + str(internal))
                alias.symlink_to(parent, target_is_directory=True)
                link = alias / 'evidence-link.json'
                link.symlink_to(target)
                spec['confinement_evidence'] = str(link)
                with mock.patch('workstream_session.process_control.identity', return_value=None):
                    session = self.create(spec)
                self.assertTrue(session.record['confinement']['enforced'])
                self.assertEqual(session.record['confinement']['evidence_sha256'], hashlib.sha256(target.read_bytes()).hexdigest())

    def test_round2_reader_preserves_process_control_exceptions(self):
        session = self.boundary_session()
        for exception in (KeyboardInterrupt, SystemExit):
            with self.subTest(exception=exception.__name__):
                before = session.record['rejected_entries']
                with mock.patch('workstream_session.os.open', side_effect=exception):
                    with self.assertRaises(exception):
                        session._read_workspace('.swarm/session/progress.jsonl', kind='progress')
                self.assertEqual(session.record['rejected_entries'], before)

    def test_round2_launcher_group_error_reaches_caller(self):
        def launcher(**kwargs):
            with open(kwargs['stdout_path'], 'ab') as out, open(kwargs['stderr_path'], 'ab') as err:
                proc = subprocess.Popen(kwargs['argv'], cwd=kwargs['cwd'], env=kwargs['env'],
                    stdin=kwargs['stdin'], stdout=out, stderr=err)
            return proc
        spec = self.spec()
        self.scenario(spec, steps=[], hang=True)
        session = self.create(spec, launcher=launcher)
        self.assert_code('launcher_process_group_required', session.start)
        self.assertIsNotNone(session._process.poll())
        self.assertFalse(session.record['lease']['held'])

    def test_round2_inspection_and_group_errors_propagate_and_keep_lease(self):
        for operation, code in (('start', 'process_inspection_unavailable'),
                                ('poll', 'process_inspection_unavailable'),
                                ('terminate', 'process_group_not_gone')):
            with self.subTest(operation=operation, code=code):
                spec = self.spec()
                self.scenario(spec, steps=[], hang=True)
                session = self.create(spec)
                if operation == 'start':
                    real_started = process_control.identity
                    def started(pid):
                        if pid == os.getpid():
                            return real_started(pid)
                        raise SessionError(code)
                    with mock.patch('workstream_session.process_control.identity', side_effect=started), \
                         mock.patch('workstream_session.process_control.terminate_group', side_effect=SessionError(code)):
                        self.assert_code(code, session.start)
                else:
                    session.start()
                    session._exits.put(0)
                    with mock.patch('workstream_session.process_control.terminate_group', side_effect=SessionError(code)):
                        self.assert_code(code, session.poll if operation == 'poll' else lambda: session.terminate('stop'))
                wait_for(lambda: not alive(session._process.pid))
                self.assertIsNotNone(session._process.poll())
                self.assertTrue(session.record['lease']['held'])
                with mock.patch('workstream_session.process_control.group_gone', return_value=False):
                    self.assert_code('process_group_not_gone', session.release)
                # Restore actual inspection before test cleanup gives the lease back.
                session._kill_group()
                session.release()


class SessionRoundThreeTest(SessionFixture):
    boundary_session = SessionRoundTwoTest.boundary_session
    rejected = SessionRoundTwoTest.rejected

    def bounded_call(self, callback):
        expired = []
        previous = signal.getsignal(signal.SIGALRM)
        def alarm(*_):
            expired.append(True)
            raise TimeoutError('drain regression deadline')
        signal.signal(signal.SIGALRM, alarm)
        signal.setitimer(signal.ITIMER_REAL, DEADLINE)
        try:
            result = callback()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
        self.assertFalse(expired, 'unbounded drain reached the test alarm')
        return result

    def test_round3_sparse_drain_is_bounded_at_every_exit(self):
        for operation in ('handle_exit', 'terminate', 'recover'):
            with self.subTest(operation=operation):
                session = self.boundary_session()
                session.spec['limits'].update(max_drain_bytes=128 * 1024, max_drain_seconds=DEADLINE)
                size = 1024**4
                with (session.exchange_dir / 'progress.jsonl').open('wb') as stream:
                    stream.truncate(size)
                started = time.monotonic()
                with mock.patch('workstream_session.process_control.identity', return_value=None):
                    if operation == 'handle_exit':
                        self.bounded_call(lambda: session.handle_exit(0))
                    elif operation == 'terminate':
                        self.bounded_call(lambda: session.terminate('fixture_stop'))
                    else:
                        self.bounded_call(session.recover)
                self.assertLess(time.monotonic() - started, DEADLINE)
                rejected = [e for e in self.rejected(session) if e['reason'] == 'progress_drain_budget_exhausted']
                self.assertEqual(len(rejected), 1)
                self.assertGreaterEqual(rejected[0]['bytes_left_unread'], size - 128 * 1024)
                self.assertLessEqual(session.record['attempts'][-1]['progress_offset'], 128 * 1024)

    def test_round3_drain_time_budget_and_reader_deadlines(self):
        session = self.boundary_session()
        path = session.exchange_dir / 'progress.jsonl'
        with path.open('wb') as stream:
            stream.truncate(1024**4)
        session.spec['limits'].update(max_drain_bytes=1024**3, max_drain_seconds=0.1)
        clock = iter(i * 0.01 for i in range(10000))
        with mock.patch('workstream_session.time.monotonic', side_effect=lambda: next(clock)):
            self.bounded_call(lambda: session.handle_exit(0))
        exhausted = [e for e in self.rejected(session) if e['reason'] == 'progress_drain_budget_exhausted']
        self.assertEqual(len(exhausted), 1)
        self.assertGreater(exhausted[0]['bytes_left_unread'], 1024**4 - 1024**3)
        artifact = session.workspace / 'artifact'
        artifact.write_bytes(b'x' * (2 * 1024 * 1024))
        ticks = [0.0]
        real_read = os.read
        def slow_read(*args):
            data = real_read(*args)
            ticks[0] += 1
            return data
        with mock.patch('workstream_session.time.monotonic', side_effect=lambda: ticks[0]), \
             mock.patch('workstream_session.os.read', side_effect=slow_read):
            with self.assertRaises(sessions_module._RejectedInput):
                session._hash_artifact('artifact')
        self.assertEqual(self.rejected(session)[-1]['reason'], 'artifact_read_timeout')
        nested = session.workspace / 'nested/deep'
        nested.mkdir(parents=True)
        (nested / 'evidence').write_text('evidence')
        ticks[0] = 0
        real_open = os.open
        def slow_open(*args, **kwargs):
            fd = real_open(*args, **kwargs)
            ticks[0] += 1
            return fd
        with mock.patch('workstream_session.time.monotonic', side_effect=lambda: ticks[0]), \
             mock.patch('workstream_session.os.open', side_effect=slow_open):
            with self.assertRaises(sessions_module._RejectedInput):
                session._hash_artifact('nested/deep/evidence')
        self.assertEqual(self.rejected(session)[-1]['reason'], 'artifact_read_timeout')

    def test_round3_honest_multiwindow_drain_renews_and_keeps_done(self):
        session = self.boundary_session()
        session.spec['limits']['max_drain_seconds'] = DEADLINE
        with (session.exchange_dir / 'progress.jsonl').open('w') as stream:
            for seq in range(1, 75):
                stream.write(json.dumps({'seq': seq, 'kind': 'note', 'step': 'work', 'summary': 'x' * 60000}) + '\n')
            stream.write(json.dumps({'seq': 75, 'kind': 'done', 'step': 'finish', 'summary': 'done'}) + '\n')
        # No obligations: this checks that done beyond the first window determines completion.
        session.record['obligations'] = []
        with mock.patch.object(session, '_renew', wraps=session._renew) as renew:
            session.handle_exit(0)
        self.assertGreaterEqual(renew.call_count, 2)
        self.assertEqual(session.record['state'], 'complete')
        self.assertEqual(len(session.ledger()), 75)
        self.assertEqual(session.ledger()[-1]['kind'], 'done')
        self.assertNotIn('progress_drain_budget_exhausted', [e['reason'] for e in self.rejected(session)])

    def test_round3_exit_kills_extending_descendant_before_drain(self):
        spec = self.spec(obligations=[])
        workspace = Path(spec['workspace'])
        # Parent exits, leaving a child that extends the progress file until killed.
        (workspace / 'agent.py').write_text('''import os, pathlib, signal, sys
signal.alarm(120)
path = pathlib.Path(os.environ['SWARM_SESSION_PROGRESS'])
child = os.fork()
if child:
    pathlib.Path('child.tmp').write_text(str(child))
    os.replace('child.tmp', 'child.pid')
    sys.exit(0)
signal.alarm(120)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
with path.open('ab', buffering=0) as stream:
    stream.write(b'{"seq":1,"kind":"done","step":"finish","summary":"done"}\\n')
    while True:
        stream.truncate(1024**4)
''')
        session = self.create(spec)
        session.start()
        progress = session.exchange_dir / 'progress.jsonl'
        wait_for(lambda: (workspace / 'child.pid').exists() and not session._exits.empty()
                 and progress.exists() and progress.stat().st_size == 1024**4)
        child = int((workspace / 'child.pid').read_text())
        real_read = session._read_workspace
        def checked_read(*args, **kwargs):
            self.assertFalse(alive(child), 'exit drain began with a surviving descendant')
            return real_read(*args, **kwargs)
        session.spec['limits'].update(max_drain_bytes=128 * 1024, max_drain_seconds=DEADLINE)
        with mock.patch.object(session, '_read_workspace', side_effect=checked_read):
            session.handle_exit(0)
        self.assertTrue(session.record['attempts'][-1]['group_gone'])
        self.assertEqual(session.record['state'], 'complete')
        self.assertEqual(len([e for e in self.rejected(session) if e['reason'] == 'progress_drain_budget_exhausted']), 1)

    def test_round3_recover_exited_agent_resume_releases_lease(self):
        session = self.create()
        session.start()
        wait_for(lambda: session._process.poll() is not None)
        gone = subprocess.Popen([sys.executable, '-c', 'pass'])
        gone.wait(timeout=DEADLINE)
        session.record['supervisor']['pid'] = gone.pid
        session._save()
        recovered = Session.load(self.state, session.session_id)
        self.sessions.append(recovered)
        with mock.patch('workstream_session.os.killpg', wraps=os.killpg) as send:
            self.assertEqual(recovered.recover()['state'], 'interrupted')
        send.assert_not_called()
        self.assertTrue(recovered.record['attempts'][0]['group_gone'])
        # Exercise release's retrospective check independently of recover's flag.
        recovered.record['attempts'][0].pop('group_gone')
        recovered.resume()
        self.assertEqual(self.finish(recovered)['state'], 'complete')
        self.assertTrue(recovered.record['attempts'][0]['group_gone'])
        self.assertFalse(recovered.record['lease']['held'])
        self.assertEqual(swarm_claims.read_claims(recovered.workspace, 'absent'), {})
        session.record.update(recovered.record)

    def test_round3_outer_guards_kill_before_journaling_and_reraise(self):
        for operation, dependency in (('poll', '_save'), ('poll', '_renew'),
                                      ('handle_exit', '_save'), ('terminate', '_save'),
                                      ('poll', '_escalate'), ('recover', '_acquire')):
            with self.subTest(operation=operation, dependency=dependency):
                spec = self.spec()
                self.scenario(spec, steps=[], hang=True, child=True)
                session = self.create(spec)
                session.start()
                wait_for(lambda: (session.workspace / 'child.pid').exists())
                session.record['lease']['renew_at'] = time.time() + 1000
                pgid = session._process.pid
                child = int((session.workspace / 'child.pid').read_text())
                if dependency == '_escalate':
                    session.record['attempts'][-1]['question'] = 'fixture question'
                if operation == 'recover':
                    gone = subprocess.Popen([sys.executable, '-c', 'pass'])
                    gone.wait(timeout=DEADLINE)
                    session.record['supervisor']['pid'] = gone.pid
                emergency = dependency in {'_renew', '_acquire'} or (operation == 'poll' and dependency == '_save')
                if emergency:
                    session.spec['profile']['terminate_argv'] = ['{python}', '-c', 'pass']
                fault = OSError('outside-ingest fault')
                failed = []
                real_dependency = getattr(session, dependency)
                real_event = session._event
                def fail_once(*args, **kwargs):
                    if not failed:
                        failed.append(True)
                        raise fault
                    return real_dependency(*args, **kwargs)
                def checked_event(*args, **kwargs):
                    self.assertFalse(alive(pgid), 'journal before kill')
                    self.assertFalse(alive(child), 'journal before descendant kill')
                    return real_event(*args, **kwargs)
                with mock.patch.object(session, dependency, side_effect=fail_once), \
                     mock.patch.object(session, '_event', side_effect=checked_event):
                    with self.assertRaises(OSError) as caught:
                        if operation == 'handle_exit':
                            session.handle_exit(0)
                        elif operation == 'terminate':
                            session.terminate('fixture stop')
                        else:
                            getattr(session, operation)()
                self.assertIs(caught.exception, fault)
                self.assertFalse(not process_control.group_gone(pgid))
                if emergency:
                    self.assertFalse((session._attempt_dir() / 'terminate.stdout.log').exists())

    def test_round3_exchange_retirement_removed_without_following_links(self):
        spec = self.spec()
        workspace = Path(spec['workspace'])
        (workspace / '.gitignore').write_text('.swarm/session/\n')
        self.scenario(spec, crash_attempt=1)
        session = self.create(spec)
        self.assertEqual(self.finish(session)['state'], 'failed')
        outside = self.root / 'keep'
        outside.mkdir()
        (outside / 'secret').write_text('unchanged')
        (session.exchange_dir / 'nested').mkdir()
        (session.exchange_dir / 'nested/link').symlink_to(outside, target_is_directory=True)
        session.resume()
        self.assertEqual(self.finish(session)['state'], 'complete')
        self.assertEqual(list((workspace / '.swarm').glob('.session-retired-*')), [])
        self.assertNotIn('.session-retired-', git(workspace, 'ls-files', '--others', '--exclude-standard'))
        self.assertEqual((outside / 'secret').read_text(), 'unchanged')

    def test_round3_exchange_removal_refusal_retains_lease(self):
        with mock.patch('workstream_session.process_control.identity', return_value=None):
            session = self.create()
        session.exchange_dir.mkdir(parents=True)
        (session.exchange_dir / 'old').write_text('old brief')
        with mock.patch('workstream_session.process_control.identity', return_value=None), \
             mock.patch('workstream_session.os.unlink', side_effect=OSError('cannot remove')):
            self.assert_code('exchange_prepare_failed', session.start)
        self.assertEqual(session.record['attempts'], [])
        self.assertTrue(session.record['lease']['held'])
        self.assertTrue(session.exchange_dir.is_dir())
        session.release()
        self.assertFalse(session.record['lease']['held'])

    def test_round3_artifact_rejections_count_each_progress_line(self):
        for path in ('missing', '../forbidden', '/forbidden'):
            with self.subTest(path=path):
                session = self.boundary_session()
                entry = {'seq': 1, 'kind': 'checkpoint', 'step': 'work', 'summary': 'bad',
                         'artifacts': [{'artifact_id': 'output', 'path': path}]}
                (session.exchange_dir / 'progress.jsonl').write_text((json.dumps(entry) + '\n') * 2)
                session._ingest(time.time())
                self.assertEqual(len(self.rejected(session)), 2)
                self.assertEqual(session.record['rejected_entries'], 2)
                self.assertEqual(session.ledger(), [])

    def test_round3_pending_stricter_stop_survives_kill_error(self):
        for state, reason in (('stalled', 'activity_clock'), ('lease_lost', 'lease_lost')):
            with self.subTest(state=state):
                session = self.create()
                self.scenario(session.spec, steps=[], hang=True)
                session.start()
                if state == 'stalled':
                    session.record['attempts'][-1]['last_activity'] = time.time() - session.spec['limits']['stall_after_seconds'] - 1
                    session.record['lease']['renew_at'] = time.time() + 1000
                else:
                    git(session.workspace, 'update-ref', '-d', session.record['lease']['ref'])
                    session.record['lease']['renew_at'] = 0
                fault = OSError('kill failed')
                # Only the kill boundary fails. The stop and exit handlers run unchanged.
                with mock.patch.object(session, '_kill_group', side_effect=fault):
                    with self.assertRaises(OSError) as caught:
                        session.poll()
                    self.assertIs(caught.exception, fault)
                expected = {'state': state, 'reason': reason}
                if state == 'stalled':
                    expected['escalation'] = {'reason': 'stalled', 'clock': 'activity'}
                self.assertEqual(session.record['attempts'][-1]['pending_stop'], expected)
                saved = json.loads((session.session_dir / 'session.json').read_text())
                self.assertEqual(saved['attempts'][-1]['pending_stop'], expected)
                session.handle_exit(-signal.SIGKILL)
                self.assertEqual(session.record['state'], state)
                self.assertEqual(session.record['attempts'][-1]['end_reason'], reason)
                if state == 'stalled':
                    self.assert_code('operator_note_required', session.resume)
                else:
                    self.assert_code('invalid_state', session.resume)

    def test_round3_resume_input_failure_raises_stable_code_without_attempt(self):
        session = self.boundary_session()
        session.handle_exit(0)
        prior = copy.deepcopy(session.record['attempts'])
        fault = RuntimeError('rehash failure')
        with mock.patch.object(session, '_surviving', side_effect=fault):
            self.assert_code('supervisor_input_error', session.resume)
        self.assertEqual(session.record['attempts'], prior)
        self.assertEqual(session.record['state'], 'incomplete')

    def test_round3_ledger_errors_escape_input_validation(self):
        session = self.boundary_session()
        (session.exchange_dir / 'progress.jsonl').write_text(json.dumps({
            'seq': 1, 'kind': 'note', 'step': 'work', 'summary': 'valid'}) + '\n')
        fault = ValueError('ledger failure')
        with mock.patch('workstream_session._append', side_effect=fault):
            with self.assertRaises(ValueError) as caught:
                session.poll()
        self.assertIs(caught.exception, fault)
        self.assertEqual(session.record['state'], 'failed')
        self.assertEqual(self.rejected(session)[-1]['reason'], 'supervisor_input_error')

    def test_round3_decision_rules_and_wiring_limits_documented(self):
        text = (ROOT / 'docs/workstream_session.md').read_text()
        decision = text.split('## Decision record', 1)[1]
        self.assertIn("No loop's length is set by the agent.", decision)
        self.assertIn('A failing supervisor step kills first.', decision)
        row = next(line for line in text.splitlines() if line.startswith('| `exchange_prepare_failed`'))
        self.assertIn('lease stays held', row)
        self.assertIn('expires', row)
        self.assertIn("hashing a very large artifact runs on the caller's thread", text)
        self.assertIn('time-to-live must exceed', text)


if __name__ == '__main__':
    unittest.main()


class ProcessControlRoundOneTest(SessionFixture):
    def hanging(self, *, child=False):
        spec = self.spec(obligations=[])
        self.scenario(spec, steps=[], hang=True, child=child)
        session = self.create(spec)
        session.start()
        if child:
            wait_for(lambda: (session.workspace / 'child.pid').exists())
        return session

    def expired_record(self, session):
        record = Session.load(self.state, session.session_id)
        # The identity belongs to another generation, rather than a real supervisor.
        record.record['supervisor']['process_started']['start'] = {'foreign': True}
        return record

    def test_round1_permission_member_poll_terminate_poll_releases(self):
        import errno
        session = self.hanging(child=True)
        child = int((session.workspace / 'child.pid').read_text())
        backend = process_control._native()
        name = '_info' if sys.platform == 'darwin' else 'identity'
        real_detail = getattr(backend, name)
        def denied(pid):
            value = real_detail(pid)
            if pid == child and value is not None:
                raise PermissionError(errno.EPERM, 'fixture unreadable child')
            return value
        with mock.patch.object(backend, name, side_effect=denied):
            session.poll()
            session.terminate('permission fixture')
            session.poll()
        self.assertEqual(session.record['state'], 'interrupted')
        self.assertFalse(session.record['lease']['held'])
        wait_for(lambda: process_control.group_gone(session._process.pid))

    @unittest.skipUnless(sys.platform == 'darwin', 'macOS setuid regression')
    def test_round1_real_setuid_member_poll_terminate_poll(self):
        spec = self.spec(obligations=[])
        workspace = Path(spec['workspace'])
        (workspace / 'agent.py').write_text('''import os, pathlib, signal, subprocess
signal.alarm(120)
try:
    top = subprocess.Popen(['/usr/bin/top', '-l', '0'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
except PermissionError as exc:
    pathlib.Path('top-error.tmp').write_text(str(exc))
    os.replace('top-error.tmp', 'top-error')
else:
    pathlib.Path('child.tmp').write_text(str(top.pid))
    os.replace('child.tmp', 'child.pid')
signal.pause()
''')
        session = self.create(spec)
        session.start()
        wait_for(lambda: (workspace / 'child.pid').exists() or (workspace / 'top-error').exists())
        if (workspace / 'top-error').exists():
            reason = (workspace / 'top-error').read_text()
            if os.environ.get('CODEX_SANDBOX'):
                print('SKIP real setuid session member: sandbox refused execution:', reason, flush=True)
                self.skipTest('CODEX_SANDBOX refuses /usr/bin/top in agent group')
            self.fail('setuid top could not start: ' + reason)
        child = int((workspace / 'child.pid').read_text())
        members = process_control.group_members(session._process.pid)
        unreadable = next(m for m in members if m['pid'] == child)
        self.assertFalse(unreadable['inspectable'])
        session.poll()
        session.terminate('setuid fixture')
        session.poll()
        self.assertFalse(session.record['lease']['held'])
        wait_for(lambda: process_control.group_gone(session._process.pid))

    def test_round1_recover_unreadable_recycled_pid_checks_expiry(self):
        session = self.hanging()
        observer = Session.load(self.state, session.session_id)
        original = process_control.identity
        def denied(pid):
            if pid == observer.record['supervisor']['pid']:
                raise PermissionError('foreign supervisor details')
            return original(pid)
        with mock.patch.object(process_control, 'identity', side_effect=denied), \
             mock.patch('workstream_session.read_claims', wraps=sessions_module.read_claims) as claims:
            self.assert_code('lease_held', observer.recover)
        claims.assert_called()
        self.assertEqual(session.record['state'], 'running')
        session._renew(time.time(), force=True)

    def test_round1_refused_takeover_before_pid_save_preserves_holder(self):
        session = self.create()
        save = session._save
        observations = []
        def inspect_window():
            save()
            if observations or session.record['state'] != 'running' or session.record['attempts'][-1]['pgid'] is not None:
                return
            observer = Session.load(self.state, session.session_id)
            before = (session.session_dir / 'session.json').read_bytes()
            claim = session.record['lease']['sha']
            self.assert_code('lease_held', observer.recover)
            self.assertEqual((session.session_dir / 'session.json').read_bytes(), before)
            self.assertEqual(swarm_claims.read_claims(session.workspace, 'absent')[
                'fixture-program/workstream'].sha, claim)
            observations.append(True)
            session._renew(time.time(), force=True)
        with mock.patch.object(session, '_save', side_effect=inspect_window):
            session.start()
        self.assertEqual(observations, [True])
        self.finish(session)

    def test_round1_pending_stop_retries_escalation_before_finish(self):
        session = self.hanging()
        attempt = session.record['attempts'][-1]
        attempt['last_activity'] = time.time() - 100
        session.record['lease']['renew_at'] = time.time() + 1000
        # Both the initial call and outer emergency cleanup fail in this call.
        with mock.patch.object(session, '_kill_group', side_effect=SessionError('process_group_not_gone')):
            self.assert_code('process_group_not_gone', session.poll)
        session.poll()
        self.assertEqual(session.record['state'], 'stalled')
        escalations = [json.loads(x) for x in (session.session_dir / 'escalations.jsonl').read_text().splitlines()]
        events = [json.loads(x) for x in (session.session_dir / 'events.jsonl').read_text().splitlines()]
        self.assertEqual([(e['reason'], e['clock']) for e in escalations], [('stalled', 'activity')])
        raised = next(i for i, e in enumerate(events) if e['event'] == 'session_escalated')
        ended = next(i for i, e in enumerate(events) if e['event'] == 'attempt_ended')
        self.assertLess(raised, ended)
        self.assertFalse(session.record['lease']['held'])

    def test_round1_artifact_failure_keys_are_constant(self):
        session = self.create()
        for n in range(100):
            with self.assertRaises(sessions_module._RejectedInput):
                session._hash_artifact(f'missing-{n}')
        self.assertEqual(session.record['rejected_entries'], 100)
        self.assertEqual(session._reader_failures, {})

    def test_round1_leader_stays_waitable_until_descendant_killed(self):
        spec = self.spec(obligations=[])
        workspace = Path(spec['workspace'])
        (workspace / 'agent.py').write_text('''import os, pathlib, signal
signal.alarm(120)
child = os.fork()
if child == 0:
    signal.alarm(120)
    pathlib.Path('child.tmp').write_text(str(os.getpid()))
    os.replace('child.tmp', 'child.pid')
    signal.pause()
else:
    os._exit(7)
''')
        session = self.create(spec)
        session.start()
        wait_for(lambda: (workspace / 'child.pid').exists() and not session._exits.empty())
        pgid = session._process.pid
        waitable = []
        real_killpg = os.killpg
        def checked_signal(group, sig):
            if group == pgid:
                self.assertIsNone(session._process.returncode, 'leader was reaped before group termination')
                self.assertEqual(process_control.child_exit(session._process, nohang=True), 7)
                waitable.append(True)
            return real_killpg(group, sig)
        with mock.patch.object(process_control.os, 'killpg', side_effect=checked_signal):
            session.poll()
        self.assertTrue(waitable)
        self.assertEqual(session._process.returncode, 7)
        self.assertTrue(process_control.group_gone(pgid))

    def test_round1_reaped_leader_never_adopts_unrecognised_members(self):
        session = self.hanging()
        pgid = session._process.pid
        os.killpg(pgid, signal.SIGKILL)
        session._process.wait(timeout=DEADLINE)
        fake = {**session.record['attempts'][-1]['process_started'], 'start': {'foreign': True}}
        with mock.patch.object(process_control, 'group_members', return_value=[fake]), \
             mock.patch.object(process_control.os, 'killpg') as send:
            self.assert_code('process_group_refused', session._kill_group)
        send.assert_not_called()
        session.poll()

    def test_round1_resume_refuses_live_legacy_group(self):
        session = self.hanging()
        observer = self.expired_record(session)
        observer.record['attempts'][-1]['process_started'] = 'legacy ps start'
        observer.record['attempts'][-1].pop('group_identities', None)
        observer.recover()
        before = (observer.session_dir / 'session.json').read_bytes()
        self.assert_code('process_group_not_gone', observer.resume)
        self.assertEqual(len(observer.record['attempts']), 1)
        self.assertEqual((observer.session_dir / 'session.json').read_bytes(), before)
        session.terminate('owned cleanup')
        session.record['lease']['held'] = False
        observer.release()

    def test_round1_recover_recognises_recorded_descendant(self):
        session = self.hanging(child=True)
        pgid = session._process.pid
        session.poll()  # Retain the descendant's native identity.
        observer = self.expired_record(session)
        os.kill(pgid, signal.SIGKILL)
        session._process.wait(timeout=DEADLINE)
        child = int((session.workspace / 'child.pid').read_text())
        self.assertTrue(alive(child))
        observer.recover()
        wait_for(lambda: process_control.group_gone(pgid))
        self.assertFalse(observer.record['lease']['held'])
        session.record.update(observer.record)

    def test_round1_supervisor_group_change_is_not_death(self):
        session = self.hanging()
        observer = Session.load(self.state, session.session_id)
        observer.record['supervisor']['process_started']['pgid'] += 1
        before = (session.session_dir / 'session.json').read_bytes()
        self.assert_code('lease_held', observer.recover)
        self.assertEqual((session.session_dir / 'session.json').read_bytes(), before)
        session._renew(time.time(), force=True)

    def test_round1_cli_permission_error_is_stable_json(self):
        import contextlib
        import io
        session = self.create()
        spec_path = self.root / 'spec.json'
        spec_path.write_text(json.dumps(self.spec()))
        error = io.StringIO()
        with mock.patch.object(process_control, 'identity', side_effect=PermissionError('denied')), \
             contextlib.redirect_stderr(error):
            rc = sessions_module.main(['run', '--spec', str(spec_path), '--state-dir', str(self.state)])
        self.assertNotEqual(rc, 0)
        self.assertEqual(json.loads(error.getvalue())['code'], 'process_inspection_unavailable')

    def test_round2_loaded_resume_input_error_releases_lease_and_journals(self):
        session = self.hanging()
        session.terminate('operator_stop')
        self.assertEqual(session.record['state'], 'interrupted')
        self.assertFalse(session.record['lease']['held'])
        # A later supervisor resumes the settled session without recover().
        recovered = Session.load(self.state, session.session_id)
        self.sessions.append(recovered)
        with mock.patch.object(recovered, '_ingest', side_effect=SessionError('artifact_read_timeout')):
            self.assert_code('artifact_read_timeout', recovered.resume)
        self.assertFalse(recovered.record['lease']['held'])
        self.assertEqual(swarm_claims.read_claims(recovered.workspace, 'absent'), {})
        events = [json.loads(line) for line in (recovered.session_dir / 'events.jsonl').read_text().splitlines()]
        self.assertTrue(any(e.get('reason') == 'supervisor_input_error' for e in events))
        session.record.update(recovered.record)
