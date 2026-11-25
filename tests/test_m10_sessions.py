from __future__ import annotations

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
    cp = subprocess.run(['ps', '-p', str(pid), '-o', 'stat='], capture_output=True, text=True)
    return bool(cp.stdout.strip()) and not cp.stdout.strip().startswith('Z')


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
        for session in self.sessions:
            for attempt in session.record['attempts']:
                if attempt.get('pid'):
                    self.pids.add(attempt['pid'])
            if session.record['state'] == 'running':
                session.terminate('test_cleanup')
            session.release()
        for proc in self.processes:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
        for path in self.root.rglob('child.pid'):
            self.pids.add(int(path.read_text()))
        # Cleanup remains effective even if an assertion failed before a Session could be loaded.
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
        self.temp.cleanup()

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
                'limits': {'stall_after_seconds': 3, 'checkpoint_due_seconds': None, 'max_attempts': 3, 'term_grace_seconds': 0.15},
                'lease': {'repo': str(workspace), 'remote': None, 'ttl_seconds': 2}, 'strict': True,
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
        self.scenario(spec, pause=2.4)
        session = self.create(spec)
        other = copy.deepcopy(spec)
        self.assert_code('lease_held', lambda: self.create(other))
        session.start()
        launch_lease_id = session.record['lease']['lease_id']
        self.assertEqual(self.finish(session)['state'], 'complete')
        self.assertGreater(session.record['lease']['lease_id'], launch_lease_id)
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
        proc.wait(timeout=10)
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
        self.assert_code('lease_held', lambda: Session.load(self.state, session.session_id).recover())
        other = Session.load(self.state, session.session_id)
        other.record['supervisor']['host'] = 'unreachable-host'
        self.assert_code('lease_held', other.recover)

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
                wait_for(lambda: (session.workspace / 'child.pid').exists(), tick=session.poll)
                pid = session.record['attempts'][-1]['pid']
                if operation == 'resume':
                    session.terminate('prepare resume')
                    with mock.patch.object(session, '_surviving', side_effect=RuntimeError('injected')):
                        session.resume()
                elif operation == 'recover':
                    # A gone supervisor, retaining the real agent identity. The pid must be one
                    # the host's ps accepts: an exited child's, not an impossible number.
                    gone = subprocess.Popen([sys.executable, '-c', 'pass'])
                    gone.wait()
                    session.record['supervisor']['pid'] = gone.pid
                    with mock.patch.object(session, '_ingest', side_effect=RuntimeError('injected')):
                        session.recover()
                elif operation == '_finish':
                    with mock.patch.object(session, '_snapshot', side_effect=RuntimeError('injected')):
                        session._finish('incomplete', 'incomplete', None)
                else:
                    with mock.patch.object(session, '_ingest', side_effect=RuntimeError('injected')):
                        session.poll()
                self.assertEqual(session.record['state'], 'failed')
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
            watchdog.join(timeout=5)
        self.assertLess(time.monotonic() - started, 5)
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

    This lets the hostile-input matrix run even where ps is denied. Process
    termination and identity are exercised separately by SessionsTest.
    """

    def input_session(self, **changes):
        spec = self.spec(lease=None, strict=False, **changes)
        exited = mock.Mock(pid=None)
        exited.poll.return_value = 0
        exited.wait.return_value = 0
        with mock.patch('workstream_session._started', return_value=None):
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
        with mock.patch('workstream_session._started', return_value=None):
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
                     mock.patch('workstream_session._started', return_value=None):
                    if operation == '_finish':
                        session._finish('incomplete', 'fixture_exit', 0)
                    else:
                        getattr(session, operation)()
                self.assertEqual(session.record['state'], 'failed')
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
        with mock.patch('workstream_session._started', return_value=None):
            self.assert_code('confinement_required', lambda: self.create(spec))
        events = [json.loads(line) for file in self.state.glob('sessions/*/events.jsonl')
                  for line in file.read_text().splitlines()]
        self.assertIn('confinement_not_regular', [e.get('reason') for e in events])
        path.unlink()
        path.write_text('{"enforced":true}')
        with mock.patch('workstream_session._started', return_value=None):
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
                        signal.setitimer(signal.ITIMER_REAL, 1)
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
                        self.assertLess(time.monotonic() - started, 1)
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
                    if method.name != '_workspace_parent':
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
        with mock.patch('workstream_session._started', return_value=None):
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
        with mock.patch('workstream_session._started', return_value=None):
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
        with mock.patch('workstream_session._started', return_value=None):
            other.resume(envelope={'max_tokens': 10})
        self.assertEqual(other.record['envelope']['enforcement'], 'unverifiable')
        (other.exchange_dir / 'usage.json').write_text('{"total_tokens":1}')
        other._usage()
        self.assertEqual(other.record['envelope']['enforcement'], 'enforced')

    def test_held_lease_is_cas_checked_before_launch(self):
        for resume in (False, True):
            with self.subTest(resume=resume):
                with mock.patch('workstream_session._started', return_value=None):
                    session = self.create()
                if resume:
                    session.record['state'] = 'incomplete'
                old = session.record['lease']['sha']
                key = 'fixture-program/workstream'
                expired = swarm_claims.renew_lease(session.workspace, 'absent', key, expected_sha=old,
                    session_id=session.session_id, now=dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=4))
                self.assertTrue(expired.ok)
                session.record['lease'].update(sha=expired.sha, lease_id=expired.lease_id)
                with mock.patch('workstream_session._started', return_value=None):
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
        record['other_path'] = str(state_alias / 'session.json')
        exported = json.dumps(export_redacted(record, {}))
        for root in (alias, state_alias, session.workspace, session.state_dir):
            self.assertNotIn(str(root), exported)
        self.assertIn('<workspace>/input', exported)
        self.assertIn('<state_dir>/session.json', exported)


if __name__ == '__main__':
    unittest.main()
